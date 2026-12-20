/* Qwen4 mixed execution. The native engine owns both address spaces and
 * fences every projection wave before CPU consumers or bank reuse. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "runtime.h"
#include "salt/manifest.h"
#include <stddef.h>
#include <unistd.h>

/* Eight adjacent lanes reproduce the eight NEON float4 recurrences. The
 * reduction is NOT simd_sum: it must visit those vectors in index order. */
static NSString *const source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void project(device const uchar *w [[buffer(0)]],\n"
" device float *work [[buffer(1)]], device const uint *jobs [[buffer(2)]],\n"
" uint2 g [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\n"
" device const uint *d=jobs+g.y*8; uint r=g.x/8, i=g.x%8, C=d[6];\n"
" if (r>=d[5]) return;\n"
" device const ushort *v=(device const ushort *)(w+d[0])+r*(C/4);\n"
" device const ushort *s=(device const ushort *)(w+d[1])+r*(C/64);\n"
" device const ushort *b=(device const ushort *)(w+d[2])+r*(C/64);\n"
" device const float *x=work+d[3]+i*4; float4 a=0.0f;\n"
" for(uint c=0;c<C;c+=32){\n"
"   uint u=v[c/4+i]; float4 q=float4((uint4(u)>>uint4(0,4,8,12))&15u);\n"
"   float4 wt=q*as_type<float>(uint(s[c/64])<<16);\n"
"   wt+=as_type<float>(uint(b[c/64])<<16);\n"
"   float4 p=wt*float4(x[c],x[c+1],x[c+2],x[c+3]); a+=p;\n"
" }\n"
" float4 sum=0.0f;\n"
" for(ushort j=0;j<8;j++) sum+=simd_shuffle(a,ushort((lane/8)*8+j));\n"
" float2 t=sum.xy+sum.zw; if(i==0) work[d[4]+r]=t.x+t.y;\n"
"}\n";

int q4_metal_init(Q4Engine *e) {
    @autoreleasepool {
        size_t page = (size_t)sysconf(_SC_PAGESIZE);
        size_t bytes = (e->rotation.weight_bytes + page - 1) & ~(page - 1);
        size_t work = (sizeof *e + page - 1) & ~(page - 1);
        size_t extra = bytes - e->rotation.weight_bytes + (work - sizeof *e);
        if (bytes > UINT32_MAX || extra >= Q4_PROCESS_LIMIT_BYTES - e->planned_bytes ||
            posix_memalign((void **)&e->arena, page, bytes)) return -1;
        e->planned_bytes += extra;
        id<MTLDevice> device = [MTLCreateSystemDefaultDevice() autorelease];
        if (!device || !device.hasUnifiedMemory || bytes > device.maxBufferLength) return -1;
        MTLCompileOptions *opt = [[[MTLCompileOptions alloc] init] autorelease];
        [opt setValue:@NO forKey:@"fastMathEnabled"];
        if (@available(macOS 15.0, *)) opt.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        id<MTLLibrary> lib = [[device newLibraryWithSource:source options:opt error:&error] autorelease];
        id<MTLFunction> fn = [[lib newFunctionWithName:@"project"] autorelease];
        if (!fn) return -1;
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        e->metal_pipeline = pipeline;
        if (pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 128) return -1;
        e->metal_queue = [device newCommandQueue];
        e->metal_weights = [device newBufferWithBytesNoCopy:e->arena length:bytes
            options:MTLResourceStorageModeShared deallocator:nil];
        e->metal_work = [device newBufferWithBytesNoCopy:e length:work
            options:MTLResourceStorageModeShared deallocator:nil];
        return e->metal_queue && e->metal_weights && e->metal_work ? 0 : -1;
    }
}

void q4_metal_close(Q4Engine *e) {
    @autoreleasepool {
        [(id)e->metal_work release];
        [(id)e->metal_weights release];
        [(id)e->metal_pipeline release];
        [(id)e->metal_queue release];
    }
}

static int offset(const void *base, size_t capacity, const void *ptr, size_t size,
                  uint32_t *result) {
    uintptr_t at = (uintptr_t)ptr - (uintptr_t)base;
    if (at > capacity || size > capacity - at || at > UINT32_MAX || at % 4) return -1;
    *result = (uint32_t)at;
    return 0;
}

static int append(Q4Engine *e, const Q4Projection *p, unsigned *count) {
    if (p->batch <= 0 || p->batch > Q4_BATCH || p->columns < 64 || p->columns % 64 ||
        p->columns > Q4_W || p->rows <= 0 || p->rows > Q4_VOCAB ||
        *count + p->batch > 2 * Q4_JOBS) return -1;
    size_t n = (size_t)p->rows * p->columns, cap = e->rotation.weight_bytes;
    uint32_t v, s, b, x, y;
    if (offset(e->arena, cap, p->values, n / 2, &v) ||
        offset(e->arena, cap, p->scales, n / 32, &s) ||
        offset(e->arena, cap, p->biases, n / 32, &b) ||
        offset(e, sizeof *e, p->x, sizeof(float) * p->columns * p->batch, &x) ||
        offset(e, sizeof *e, p->y, sizeof(float) * p->rows * p->batch, &y)) return -1;
    for (int t = 0; t < p->batch; t++) {
        uint32_t *d = e->metal_args[(*count)++];
        d[0] = v; d[1] = s; d[2] = b;
        d[3] = x / sizeof(float) + t * p->columns;
        d[4] = y / sizeof(float) + t * p->rows;
        d[5] = p->rows; d[6] = p->columns; d[7] = 0;
    }
    return 0;
}

static void stage(const Q4Engine *e, int kind, unsigned rows, uint64_t a, uint64_t b,
                  unsigned op) {
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, salt_manifest_current_execution(),
        salt_manifest_current_phase(), e->cursor, rows, e->layer, kind, 0,
        a, b, e->generation, op);
}

static int dispatch(Q4Engine *e, unsigned count, unsigned op, uint64_t start) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = e->metal_queue;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc || !count) return -1;
        [enc setComputePipelineState:(id)e->metal_pipeline];
        [enc setBuffer:(id)e->metal_weights offset:0 atIndex:0];
        [enc setBuffer:(id)e->metal_work offset:0 atIndex:1];
        for (unsigned i = 0, j; i < count; i = j) {
            unsigned rows = e->metal_args[i][5];
            for (j = i + 1; j < count && e->metal_args[j][5] == rows; j++) {}
            [enc setBuffer:(id)e->metal_work offset:offsetof(Q4Engine, metal_args) +
                i * sizeof e->metal_args[0] atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((rows + 15) / 16, j - i, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
        [enc endEncoding];
        uint64_t submit = salt_manifest_now_ns();
        [cmd commit];
        uint64_t wait = salt_manifest_now_ns();
        [cmd waitUntilCompleted];
        uint64_t end = salt_manifest_now_ns();
        if (cmd.status != MTLCommandBufferStatusCompleted) return -1;
        stage(e, SALT_MANIFEST_STAGE_METAL_Q4_TOTAL, count, start, end, op);
        stage(e, SALT_MANIFEST_STAGE_METAL_Q4_COMMIT, count, submit, wait, op);
        stage(e, SALT_MANIFEST_STAGE_METAL_Q4_WAIT, count, wait, end, op);
        /* Device-domain spans only. Never subtract a CPU clock from these. */
        if (cmd.GPUStartTime > 0 && cmd.GPUEndTime >= cmd.GPUStartTime)
            stage(e, SALT_MANIFEST_STAGE_METAL_Q4_GPU, count,
                  cmd.GPUStartTime * 1e9, cmd.GPUEndTime * 1e9, op);
        if (cmd.kernelStartTime > 0 && cmd.kernelEndTime >= cmd.kernelStartTime)
            stage(e, SALT_MANIFEST_STAGE_METAL_MOE_KERNEL_SCHEDULE, count,
                  cmd.kernelStartTime * 1e9, cmd.kernelEndTime * 1e9, op);
        return 0;
    }
}

int q4_metal_project(Q4Engine *e, const Q4Projection *p, int count) {
    uint64_t start = salt_manifest_now_ns();
    unsigned n = 0;
    for (int i = 0; i < count; i++) if (append(e, p + i, &n)) return -1;
    return dispatch(e, n, 0, start);
}

int q4_metal_experts(Q4Engine *e, SaltTextTokenCellKind op) {
    uint64_t start = salt_manifest_now_ns();
    Q4MoeWork *m = &e->work.moe;
    unsigned n = 0;
    int down = op == SALT_TEXT_TOKEN_EXPERT_DOWN;
    if (!down && op != SALT_TEXT_TOKEN_EXPERT_GATE_UP) return -1;
    for (unsigned j = 0; j < m->count; j++) {
        unsigned id = m->active[j], at = m->start[id];
        int batch = (int)(m->start[id + 1] - at);
        const float *input = e->batch == 1 ? e->mixed : m->input + at * Q4_H;
        for (int i = down ? 2 : 0; i < (down ? 3 : 2); i++) {
            Q4Projection p = q4_expert_projection(e, id, i, batch,
                down ? m->gate + at * Q4_F : input,
                down ? m->output + at * Q4_H : (i ? m->up : m->gate) + at * Q4_F);
            if (append(e, &p, &n)) return -1;
        }
    }
    return dispatch(e, n, op, start);
}
