/* Mixed, Apple unified memory only. Each SIMD group covers four output
 * rows with the eight float4 recurrences and ordered native Q4 fold. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "projection.h"

static id<MTLComputePipelineState> metal_pipeline(id<MTLDevice> device,
        id<MTLFunction> fn, NSError **error) {
#ifdef GL_METAL_CAPTURE
    MTLComputePipelineDescriptor *p = [[[MTLComputePipelineDescriptor alloc] init] autorelease];
    p.computeFunction = fn;
    p.supportIndirectCommandBuffers = YES;
    return [[device newComputePipelineStateWithDescriptor:p options:MTLPipelineOptionNone
                                              reflection:NULL error:error] autorelease];
#else
    return [[device newComputePipelineStateWithFunction:fn error:error] autorelease];
#endif
}
#ifdef GL_METAL_GRAPH
#include "glimmer.h"
#include "salt/manifest.h"
#include "glimmer_metal.h"
#include "execution_metal.inc"
#endif

#ifdef GL_INT4
static NSString *const source = @
#include "fractional_metal.inc"
;
#if defined(GL_METAL_PANEL) && !defined(GL_METAL_GRAPH)
#define SALT_METAL_GROUPED_SOURCE
static NSString *const grouped_source = @
#include "fractional_metal.inc"
;
#undef SALT_METAL_GROUPED_SOURCE
#endif
static NSString *const packed_source = @
#include "packed_a16_metal.inc"
;
#else
static NSString *const source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void project(device const uchar *w [[buffer(0)]],\n"
" device float *work [[buffer(1)]], constant uint *d [[buffer(2)]],\n"
" uint2 grid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {\n"
" uint r=grid.x/8, i=grid.x%8, C=d[6], first=grid.y*4;\n"
" if (r>=d[5]) return;\n"
" device const ushort *v=(device const ushort *)(w+d[0])+r*(C/4);\n"
" device const ushort *s=(device const ushort *)(w+d[1])+r*(C/64);\n"
" device const ushort *b=(device const ushort *)(w+d[2])+r*(C/64);\n"
" device const float *x=work+d[3]/4+first*C+i*4;\n"
" float4 a[4]={float4(0),float4(0),float4(0),float4(0)};\n"
" uint n=min(4u,d[7]-first);\n"
" for(uint c=0;c<C;c+=32){\n"
"   uint u=v[c/4+i]; float4 q=float4((uint4(u)>>uint4(0,4,8,12))&15u);\n"
"   float4 wt=q*as_type<float>(uint(s[c/64])<<16);\n"
"   wt+=as_type<float>(uint(b[c/64])<<16);\n"
"   for(uint t=0;t<n;t++){uint k=t*C+c;\n"
"     float4 p=wt*float4(x[k],x[k+1],x[k+2],x[k+3]); a[t]+=p;\n"
"   }\n"
" }\n"
" for(uint t=0;t<n;t++){\n"
"   float4 sum=0.0f;\n"
"   for(ushort j=0;j<8;j++) sum+=simd_shuffle(a[t],ushort((lane/8)*8+j));\n"
"   float2 z=sum.xy+sum.zw; if(i==0) work[d[4]/4+(first+t)*d[5]+r]=z.x+z.y;\n"
" }\n"
"}\n"
/* One 256-thread group shares an 8-token x 512-column input panel across
 * 32 outputs. Alternate the two 16 KiB halves: the barrier publishing the
 * next panel also retires the previous one before it is reused. Even tail
 * lanes must participate, so clamp weight reads and predicate stores. */
"kernel void project_panel(device const uchar *w [[buffer(0)]],\n"
" device float *work [[buffer(1)]], constant uint *d [[buffer(2)]],\n"
" uint2 grid [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],\n"
" uint tid [[thread_index_in_threadgroup]]) {\n"
" uint r=grid.x/8, i=grid.x%8, C=d[6], first=grid.y*8;\n"
" uint row0=min(r,d[5]-1);\n"
" device const ushort *v=(device const ushort *)(w+d[0]);\n"
" device const ushort *s=(device const ushort *)(w+d[1]);\n"
" device const ushort *b=(device const ushort *)(w+d[2]);\n"
" device const packed_float4 *x=(device const packed_float4 *)(work+d[3]/4);\n"
" float4 a[8]={};\n"
" threadgroup float4 panel[2][1024];\n"
" for(uint base=0;base<C;base+=512){\n"
"   uint bank=(base/512)&1;\n"
"   #pragma unroll\n"
"   for(uint j=tid;j<1024;j+=256){\n"
"     uint token=first+j/128, k=base/4+j%128;\n"
"     panel[bank][j]=(token<d[7] && k<C/4) ? float4(x[token*(C/4)+k]) : float4(0.0f);\n"
"   }\n"
"   threadgroup_barrier(mem_flags::mem_threadgroup);\n"
"   #pragma unroll\n"
"   for(uint off=0;off<512;off+=32){\n"
"     uint c=base+off;\n"
"     if(c>=C) break;\n"
"     uint k0=row0*C+c;\n"
"     uint u=v[k0/4+i];\n"
"     float4 q=float4((uint4(u)>>uint4(0,4,8,12))&15u);\n"
"     float4 wt=q*as_type<float>(uint(s[k0/64])<<16);\n"
"     wt+=as_type<float>(uint(b[k0/64])<<16);\n"
"     #pragma unroll\n"
"     for(uint t=0;t<8;t++){\n"
"       float4 in=panel[bank][t*128+(c-base)/4+i];\n"
"       float4 p=wt*in; a[t]+=p;\n"
"     }\n"
"   }\n"
" }\n"
" #pragma unroll\n"
" for(uint t=0;t<8;t++){\n"
"   float4 sum=0.0f;\n"
"   for(ushort j=0;j<8;j++){\n"
"     ushort src=ushort((lane/8)*8+j);\n"
"     sum+=simd_shuffle(a[t],src);\n"
"   }\n"
"   float2 h=sum.xy+sum.zw;\n"
"   if(i==0 && r<d[5] && first+t<d[7]){\n"
"     uint out=d[4]/4+(first+t)*d[5]+r;\n"
"     work[out]=h.x+h.y;\n"
"   }\n"
" }\n"
"}\n";

#endif

int gl_device_open(GlDevice *d, void *bank, size_t bytes, void *work, size_t size) {
    @autoreleasepool {
        id<MTLDevice> device = [MTLCreateSystemDefaultDevice() autorelease];
        if (!device || !device.hasUnifiedMemory || bytes > device.maxBufferLength ||
            size > device.maxBufferLength) return -1;
        MTLCompileOptions *options = [[[MTLCompileOptions alloc] init] autorelease];
        [options setValue:@NO forKey:@"fastMathEnabled"];
        if (@available(macOS 15.0, *)) options.mathMode = MTLMathModeSafe;
        NSError *error = nil;
        NSString *program = source;
#ifdef GL_INT4
        program = [source stringByAppendingString:packed_source];
#ifdef GL_METAL_GRAPH
        if (@available(macOS 26.0, *)) options.languageVersion = (MTLLanguageVersion)(4 << 16);
        else return -1;
#ifdef GL_METAL_TREE
        program = [program stringByAppendingString:@"\n#define GL_METAL_TREE 1\n"];
#endif
        program = [program stringByAppendingString:[NSString stringWithUTF8String:(const char *)graph_source]];
#elif defined(GL_METAL_PANEL)
        program = [program stringByAppendingString:grouped_source];
#endif
#endif
        id<MTLLibrary> lib = [[device newLibraryWithSource:program options:options error:&error] autorelease];
#ifdef GL_METAL_GRAPH
        if (!lib) { NSLog(@"Glimmer Metal compilation: %@", error); return -1; }
#endif
        id<MTLFunction> fn = [[lib newFunctionWithName:@"project"] autorelease];
        id<MTLFunction> wide = [[lib newFunctionWithName:@"project_panel"] autorelease];
        if (!fn || !wide) return -1;
        id<MTLComputePipelineState> narrow = metal_pipeline(device, fn, &error);
        id<MTLComputePipelineState> panel = metal_pipeline(device, wide, &error);
        if (narrow.threadExecutionWidth != 32 || narrow.maxTotalThreadsPerThreadgroup < 128 ||
            panel.threadExecutionWidth != 32 || panel.maxTotalThreadsPerThreadgroup < 256) return -1;
#ifdef GL_INT4
        id<MTLFunction> a16 = [[lib newFunctionWithName:@"packed_a16"] autorelease];
        if (!a16) return -1;
        id<MTLComputePipelineState> packed = metal_pipeline(device, a16, &error);
        if (packed.threadExecutionWidth != 32 || packed.maxTotalThreadsPerThreadgroup < 128) return -1;
#ifdef GL_METAL_PANEL
#ifdef GL_METAL_GRAPH
#ifdef GL_METAL_REGISTER
        id<MTLFunction> group = [[lib newFunctionWithName:@"project_register8"] autorelease];
#else
        id<MTLFunction> group = [[lib newFunctionWithName:@"project_integer"] autorelease];
#endif
#else
        id<MTLFunction> group = [[lib newFunctionWithName:@"project_grouped"] autorelease];
#endif
        id<MTLFunction> draft = [[lib newFunctionWithName:@"draft_panel"] autorelease];
        if (!group || !draft) return -1;
        id<MTLComputePipelineState> target = metal_pipeline(device, group, &error);
        id<MTLComputePipelineState> assistant = metal_pipeline(device, draft, &error);
        if (target.threadExecutionWidth != 32 || target.maxTotalThreadsPerThreadgroup < 128 ||
            assistant.threadExecutionWidth != 32 || assistant.maxTotalThreadsPerThreadgroup < 256) return -1;
        d->pipeline = [[NSArray alloc] initWithObjects:narrow, panel, packed, target, assistant, nil];
#else
        d->pipeline = [[NSArray alloc] initWithObjects:narrow, panel, packed, nil];
#endif
#else
        d->pipeline = [[NSArray alloc] initWithObjects:narrow, panel, nil];
#endif
#ifdef GL_METAL_GRAPH
        if (mg_pipelines(d, device, lib)) return -1;
#endif
        d->queue = [device newCommandQueue];
        d->weights = [device newBufferWithBytesNoCopy:bank length:bytes
            options:MTLResourceStorageModeShared deallocator:nil];
        d->work = [device newBufferWithBytesNoCopy:work length:size
            options:MTLResourceStorageModeShared deallocator:nil];
        return d->pipeline && d->queue && d->weights && d->work ? 0 : -1;
    }
}

void gl_device_close(GlDevice *d) {
    @autoreleasepool {
        [(id)d->work release];
        [(id)d->weights release];
        [(id)d->pipeline release];
        [(id)d->queue release];
    }
}

int gl_device_run(GlDevice *d, int count) {
    @autoreleasepool {
        id<MTLCommandQueue> queue = d->queue;
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return -1;
        /* Jobs in a wave share the same input and token count. */
        int wide = d->job[0].batch >= 8;
        int pipeline = wide;
        id<MTLBuffer> weights = (id)d->weights;
#ifdef GL_INT4
        if (d->job[0].a16) { pipeline = 2; wide = 0; }
        if (d->job[0].bias) weights = (id)d->work;
#ifdef GL_METAL_PANEL
#ifdef GL_METAL_GRAPH
        if (!d->job[0].a16) pipeline = mg_target_kernel(d->job[0].batch);
#else
        if (!d->job[0].a16 && d->job[0].batch >= 3) pipeline = 3;
#endif
        if (d->job[0].a16 == 8 && !d->job[0].bias) pipeline = 4;
#endif
#endif
        [enc setComputePipelineState:[(NSArray *)d->pipeline objectAtIndex:pipeline]];
        [enc setBuffer:weights offset:0 atIndex:0];
        [enc setBuffer:(id)d->work offset:0 atIndex:1];
        for (int i = 0; i < count; i++) {
            const GlProjection *p = d->job + i;
            [enc setBytes:p length:sizeof *p atIndex:2];
#ifdef GL_INT4
            unsigned rows = p->a16 ? 16 : wide ? 8 : 4;
            unsigned tokens = p->a16 || wide ? 8 : 1;
#ifdef GL_METAL_PANEL
#ifdef GL_METAL_GRAPH
            if (pipeline != MG_IMAGE) {
                mg_shape(pipeline,&rows,&tokens);
                wide = pipeline == MG_A16;
            }
#else
            if (pipeline >= 3) { rows = 32; tokens = 8; wide = pipeline == 4; }
#endif
#endif
#else
            unsigned rows = wide ? 32 : 16, tokens = wide ? 8 : 4;
#endif
            [enc dispatchThreadgroups:MTLSizeMake((p->rows + rows - 1) / rows,
                (p->batch + tokens - 1) / tokens, 1)
                threadsPerThreadgroup:MTLSizeMake(wide ? 256 : 128, 1, 1)];
        }
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted ? 0 : -1;
    }
}
