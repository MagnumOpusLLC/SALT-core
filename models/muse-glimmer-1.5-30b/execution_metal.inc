/* Metal lowering of the immutable C program. One serial command encoder
 * between resource events. The two existing allocations are the only
 * payload buffers; all device arguments refer to their canonical seats. */
#include <string.h>

enum { MG_B1, MG_SHORT, MG_IMAGE, MG_INTEGER, MG_A16,
       MG_NORM, MG_ADD, MG_PACK, MG_HEADS, MG_CACHE, MG_ATTN, MG_ACT, MG_TAP,
       MG_CAP, MG_PICK, MG_DKV, MG_COEF, MG_CONV, MG_CHOOSE,
       MG_GROUP_QK, MG_GROUP_PROB, MG_GROUP_AV,
#ifdef GL_METAL_REGISTER
       MG_WIDE,
#endif
#ifdef GL_BF_SPLIT
       MG_MERGE,
#ifdef GL_METAL_PACKED_DECODE
       MG_STORE, MG_COMPACT,
       #ifdef GL_METAL_KV_TILE
       MG_TILED,
       #endif
#endif
#endif
#ifdef GL_METAL_FILE_KEEP
       MG_FILE_B1, MG_FILE_SHORT, MG_FILE_8, MG_FILE_16,
#endif
#ifdef GL_METAL_TOP16
       MG_SHORTLIST,
#endif
#ifdef GL_METAL_FFN_SG2
       MG_FFN_SG2,
#endif
#ifdef GL_METAL_GLOBAL_LINEAR
       MG_GLOBAL_LINEAR,
#endif
#ifdef GL_METAL_LOCAL_DIRECT
       MG_LOCAL_DIRECT,
#endif
       MG_COUNT };

/* Keep the component and captured launch shapes identical. */
static int mg_target_kernel(int n) {
#ifdef GL_METAL_REGISTER
    if (n>=16) return MG_WIDE;
#endif
    return n>=3 ? MG_INTEGER : n==1 ? MG_B1 : MG_SHORT;
}

static void mg_shape(int k, unsigned *rows, unsigned *tokens) {
    *tokens=8;
#ifdef GL_METAL_REGISTER
    if (k==MG_WIDE || k==MG_INTEGER) {
        *rows=64;
        if (k==MG_WIDE) *tokens=16;
        return;
    }
#endif
    *rows=k==MG_INTEGER || k==MG_A16 ? 32 : 4;
}

#ifdef GL_METAL_CAPTURE
/* Compute encoders can reference a captured command many times, but an
 * ICB cannot retain setBytes. Keep constants at their original work-base
 * offsets instead of allocating temporary buffers per replay. */
static int mg_capture(Glimmer *g);
static int mg_replay(Glimmer *g);
#else
typedef struct { uint32_t x,y,z,w,u,v,m,n; float scale; } MgArgs;
typedef struct { uint64_t x,y,z; uint32_t rows,width,aux; float eps,scalar; } MgNorm;
#endif

static int mg_pipelines(GlDevice *d, id<MTLDevice> device, id<MTLLibrary> lib) {
    NSArray *names = @[@"text_rmsnorm_ledger_rows", @"text_residual_ledger_rows",
        @"gl_pack", @"gl_heads", @"gl_cache", @"gl_attention", @"gl_activate", @"gl_tap",
        @"gl_softcap", @"gl_pick", @"gl_draft_cache", @"gl_coef", @"gl_conv", @"gl_choose",
        @"gl_group_qk", @"gl_group_prob", @"gl_group_av"];
#ifdef GL_METAL_REGISTER
    names = [names arrayByAddingObject:@"project_register16"];
#endif
#ifdef GL_BF_SPLIT
    names = [names arrayByAddingObject:@"gl_merge"];
#ifdef GL_METAL_PACKED_DECODE
    names = [names arrayByAddingObjectsFromArray:@[@"gl_store", @"gl_compact_attention"]];
#ifdef GL_METAL_KV_TILE
    names = [names arrayByAddingObject:@"gl_tiled_attention"];
#endif
#endif
#endif
#ifdef GL_METAL_FILE_KEEP
    names = [names arrayByAddingObjectsFromArray:@[@"file_project", @"file_project_panel",
                                                 @"file_project_register8", @"file_project_register16"]];
#endif
#ifdef GL_METAL_TOP16
    names = [names arrayByAddingObject:@"gl_shortlist"];
#endif
#ifdef GL_METAL_FFN_SG2
    names = [names arrayByAddingObject:@"gl_ffn_sg2"];
#endif
#ifdef GL_METAL_GLOBAL_LINEAR
    names = [names arrayByAddingObject:@"gl_global_linear"];
#endif
#ifdef GL_METAL_LOCAL_DIRECT
#ifdef GL_METAL_RING_PREFILL
    names = [names arrayByAddingObject:@"gl_ring_prefill"];
#else
    names = [names arrayByAddingObject:@"gl_local_direct"];
#endif
#endif
    NSMutableArray *all = [NSMutableArray arrayWithArray:(NSArray *)d->pipeline];
    for (NSString *name in names) {
        NSError *error = nil;
        id<MTLFunction> fn = [[lib newFunctionWithName:name] autorelease];
        if (!fn) return -1;
        id<MTLComputePipelineState> p = metal_pipeline(device, fn, &error);
        if (!p || p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 256) {
            NSLog(@"Glimmer Metal pipeline %@: %@", name, error);
            return -1;
        }
#ifdef GL_METAL_KV_TILE
        if (all.count==MG_TILED && p.maxTotalThreadsPerThreadgroup<64*GL_METAL_KV_TILE) return -1;
#endif
        [all addObject:p];
    }
    if (all.count != MG_COUNT) return -1;
    [(NSArray *)d->pipeline release];
    d->pipeline = [all copy];
    return 0;
}

#ifdef GL_METAL_FILE_KEEP
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int gl_file_view(Glimmer *g, GlFileRun *run, Source src, size_t bytes) {
    struct stat st;
    size_t delta = src.offset % GL_FILE_PAGE;
    if (!bytes || bytes > LAYER_BYTES || run->address || sysconf(_SC_PAGESIZE) != GL_FILE_PAGE ||
        fstat(src.fd, &st) || st.st_size < 0 || src.offset > (uint64_t)st.st_size ||
        bytes > (uint64_t)st.st_size - src.offset) return -1;
    size_t span = (delta + bytes + GL_FILE_PAGE - 1) / GL_FILE_PAGE * GL_FILE_PAGE;
    id<MTLDevice> dev = [(id<MTLCommandQueue>)g->device.queue device];
    if (span > dev.maxBufferLength || g->rotation.file_bytes > GL_FILE_CHARGE(GL_FILE_PAGE) - span)
        return -1;
    void *address = mmap(NULL, span, PROT_READ, MAP_SHARED, src.fd, (off_t)(src.offset-delta));
    if (address == MAP_FAILED) return -1;
    id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:address length:span
        options:MTLResourceStorageModeShared deallocator:nil];
    if (!buffer || buffer.contents != address || buffer.length != span) {
        [buffer release];
        munmap(address, span);
        return -1;
    }
    *run = (GlFileRun){address, buffer, span};
    return 0;
}

void gl_file_close(GlRotation *r) {
    for (int i=GL_TARGET_STREAM; i<LAYERS; i++) {
        GlReadPlan *p = &r->plan[i];
        while (p->file_count) {
            GlFileRun *run = p->file + --p->file_count;
            [(id)run->buffer release];
            munmap(run->address,run->length);
            *run = (GlFileRun){0};
        }
    }
}
#endif

int gl_metal_prepare(Glimmer *g) {
    if (!g->program.ready || g->program.cell_count != CELL_CAP || !g->retained_head ||
        g->work_bytes > UINT32_MAX || !g->device.queue ||
        [(id<MTLBuffer>)g->device.work contents] != g ||
        [(id<MTLBuffer>)g->device.weights contents] != g->bank) return -1;
#ifdef GL_RESIDENT
    if (g->resident.loaded != g->bank_bytes || g->rotation.initialized) return -1;
#else
    if (!g->rotation.initialized ||
        (g->assisted && !!g->rotation.draft_plan != (GL_DRAFT_STREAM != 0))) return -1;
    id<MTLDevice> dev = [(id<MTLCommandQueue>)g->device.queue device];
#ifdef GL_METAL_FILE_RESIDENT
    /* One immutable set only for the fixed ranges. Neither streaming banks
     * nor other pages of the language shards participate in this set. */
    if (@available(macOS 15.0, *)) {
        uint64_t start=salt_manifest_now_ns();
        MTLResidencySetDescriptor *desc=[[MTLResidencySetDescriptor alloc] init];
        if (!desc) return -1;
        desc.initialCapacity=g->rotation.file_count;
        NSError *error=nil;
        id<MTLResidencySet> set=[dev newResidencySetWithDescriptor:desc error:&error];
        [desc release];
        if (!set) return -1;
        for (int i=GL_TARGET_STREAM;i<LAYERS;i++) {
            GlReadPlan *plan=g->rotation.plan+i;
            for (int j=0;j<plan->file_count;j++)
                [set addAllocation:(id)plan->file[j].buffer];
        }
        [set commit];
        if (!set.allocationCount || set.allocationCount!=g->rotation.file_count) {
            [set release];
            return -1;
        }
        [(id<MTLCommandQueue>)g->device.queue addResidencySet:set];
        [set requestResidency];
        g->metal.file_set=set;
        g->metal.file_requested=(unsigned)set.allocationCount;
        g->rotation.fixed_load_ns+=salt_manifest_now_ns()-start;
    } else return -1;
#endif
    g->metal.ready_event = [dev newSharedEvent];
    g->metal.done_event = [dev newSharedEvent];
    if (!g->metal.ready_event || !g->metal.done_event) return -1;
#endif
#ifdef GL_METAL_CAPTURE
    @autoreleasepool { if (mg_capture(g)) return -1; }
#endif
#ifdef GL_METAL_READER_READY
    g->rotation.metal_owner = g;
#endif
    g->metal.ready = 1;
    return 0;
}

static void mg_end(Glimmer *g) {
    [(id<MTLComputeCommandEncoder>)g->metal.encoder endEncoding];
    g->metal.encoder = NULL;
}

static void mg_drop(Glimmer *g) {
    mg_end(g);
    NSAutoreleasePool *pool = g->metal.scope;
    g->metal.scope = g->metal.command = NULL;
    [pool drain];
}

int gl_metal_request(void *context) {
    Glimmer *g=context;
    int n=gl_generate(context);
    /* Unsubmitted failure: the autorelease scope belongs to this worker. */
    if (g->metal.scope) { mg_drop(g); return -1; }
#ifdef GL_METAL_DECODE_IO
    if (n>0 && gl_metal_stream(g,0)) return -1;
#endif
    return n;
}

void gl_metal_close(Glimmer *g) {
#ifdef GL_METAL_CAPTURE
    for (int i=0;i<DF_RECORDINGS;i++) {
        [(id)g->metal.width[i].icb release];
        g->metal.width[i].icb=NULL;
    }
#endif
#ifdef GL_METAL_FILE_KEEP
#ifdef GL_METAL_FILE_RESIDENT
    if (@available(macOS 15.0, *)) {
        id<MTLResidencySet> set=g->metal.file_set;
        if (set) {
            [(id<MTLCommandQueue>)g->device.queue removeResidencySet:set];
            [set endResidency];
            [set release];
            g->metal.file_set=NULL;
        }
    }
#endif
    gl_file_close(&g->rotation);
#endif
    [(id)g->metal.ready_event release];
    [(id)g->metal.done_event release];
    g->metal.ready_event = g->metal.done_event = NULL;
    g->metal.ready = 0;
}

#ifdef GL_METAL_PROJECTION_READY
/* READY uses odd values for attention and even values for the whole bank.
 * DONE and the controller epoch still count completed banks, not stages. */
#define MG_READY_SCALE 2u
static void mg_wait_ffn(Glimmer *g, int phase, int logical) {
    int range = gl_target_range(logical);
    if (range < 0) return;
    mg_end(g);
    [(id<MTLCommandBuffer>)g->metal.command encodeWaitForEvent:(id<MTLEvent>)g->metal.ready_event
                                                      value:2*(g->metal.epoch+range+1)];
    g->metal.stats.ffn_waits[phase]++;
}
#else
#define MG_READY_SCALE 1u
#endif

#ifdef GL_METAL_CONTEXT
/* Reserve intermediate GPU progress values below each layer's release.
 * Only the terminal value can satisfy the host's bank wait. */
#define MG_DONE_SCALE (2u * (CONTEXT / MAX_BATCH))
#else
#define MG_DONE_SCALE 1u
#endif

static int mg_begin(Glimmer *g) {
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) { g->metal.layers=0; return 0; }
#endif
    if (!g->metal.ready || g->metal.command || g->metal.status ||
        g->metal.epoch > UINT64_MAX / MG_READY_SCALE - LAYERS ||
        g->metal.epoch > UINT64_MAX / MG_DONE_SCALE - LAYERS) return -1;
    g->metal.scope = [NSAutoreleasePool new];
    g->metal.command = [(id<MTLCommandQueue>)g->device.queue commandBuffer];
    g->metal.layers = 0;
    return g->metal.command ? 0 : -1;
}

static int mg_layer(Glimmer *g, int phase, int layer) {
    if (g->metal.layers != (unsigned)layer) return -1;
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) {
        g->metal.record->begin[layer]=g->metal.record->count;
        g->metal.layers++;
        return 0;
    }
#endif
#ifndef GL_RESIDENT
#ifdef GL_METAL_TARGET_KEEP
    if (phase != 2) {
        int range = gl_target_range(layer);
#ifndef GL_METAL_SPREAD30
        layer = range;
#endif
        if (range < 0) {
            g->metal.stats.fixed_visits[phase]++;
            g->metal.stats.visits[phase]++;
            g->metal.layers++;
            return 0;
        }
    }
#endif
    mg_end(g);
    [(id<MTLCommandBuffer>)g->metal.command encodeWaitForEvent:(id<MTLEvent>)g->metal.ready_event
                                                      value:MG_READY_SCALE*(g->metal.epoch+layer)+1];
#endif
    g->metal.layers++;
    g->metal.stats.visits[phase]++;
    return 0;
}

#ifdef GL_METAL_CONTEXT
/* A compute-encoder boundary alone does not prevent a long GPU timeout.
 * Split the GPU work at pairs of tiles inside the same command buffer.
 * The GPU alone consumes the intermediate event; no host handoff. */
static void mg_prompt_tile(Glimmer *g, int layer, int ffn) {
#ifdef GL_METAL_SPREAD30
    /* Fixed layers have no READY/DONE pair separating their GPU work. */
    if (g->decoding || g->walk_rows<=2*MAX_BATCH) return;
#else
    if (g->decoding || g->walk_rows<=2*GL_BF_PART) return;
#endif
    unsigned tile=(unsigned)(g->tile+(g->start-g->tile)%MAX_BATCH)/MAX_BATCH+1;
    if (tile%2 && g->tile+g->batch<g->walk_rows) return;
    uint64_t progress=MG_DONE_SCALE*(g->metal.epoch+layer)+ffn*(CONTEXT/MAX_BATCH)+tile;
    mg_end(g);
    id<MTLCommandBuffer> cmd=g->metal.command;
    [cmd encodeSignalEvent:(id<MTLEvent>)g->metal.done_event value:progress];
    [cmd encodeWaitForEvent:(id<MTLEvent>)g->metal.done_event value:progress];
}
#endif

static void mg_done(Glimmer *g, int phase) {
    (void)phase;
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) {
        g->metal.record->begin[g->metal.layers]=g->metal.record->count;
        return;
    }
#endif
#ifndef GL_RESIDENT
    int range=(int)g->metal.layers-1;
#ifdef GL_METAL_TARGET_KEEP
    if (phase != 2) {
        int stream=gl_target_range(range);
        if (stream<0) return;
#ifndef GL_METAL_SPREAD30
        range=stream;
#endif
    }
#endif
    mg_end(g);
    [(id<MTLCommandBuffer>)g->metal.command encodeSignalEvent:(id<MTLEvent>)g->metal.done_event
                                                        value:MG_DONE_SCALE*(g->metal.epoch+range+1)];
#else
    (void)g;
#endif
}

#ifdef GL_METAL_READER_READY
/* A completed bank can become visible while the GPU is still consuming
 * its predecessor. Only the controller retires it, after COMPUTE_DONE. */
#ifdef GL_METAL_PROJECTION_READY
void gl_metal_attention_loaded(void *context, int layer) {
    Glimmer *g=context;
    id<MTLSharedEvent> ready=g->metal.ready_event;
    ready.signaledValue=2*(g->metal.epoch+layer)+1;
    g->metal.stats.attention_early[g->rotation.phase]++;
}
#endif
int gl_metal_loaded(void *context, int layer) {
    Glimmer *g=context;
    if (g->metal.epoch > UINT64_MAX / MG_READY_SCALE - LAYERS || gl_memory(g,NULL)) return -1;
    id<MTLSharedEvent> ready=g->metal.ready_event;
    ready.signaledValue=MG_READY_SCALE*(g->metal.epoch+layer+1);
    g->metal.stats.received++;
    g->metal.stats.ahead+=layer>g->rotation.next;
    return 0;
}
#endif

/* Only the C rotation owner hands off banks. A grant follows completed
 * reads and the GPU signals only after the last consumer. The host never
 * examines an intermediate activation or resubmits a layer. */
static int mg_finish(Glimmer *g, int phase, unsigned layers) {
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) return g->metal.layers==layers ? 0 : -1;
#endif
    id<MTLCommandBuffer> cmd = g->metal.command;
    if (!cmd || g->metal.layers != layers) return -1;
    mg_end(g);
    int rc = 0;
    [cmd commit];
    g->metal.stats.submissions[phase]++;
#ifndef GL_RESIDENT
    id<MTLSharedEvent> ready = g->metal.ready_event, done = g->metal.done_event;
    unsigned ranges = phase != 2 && layers == LAYERS ? GL_TARGET_STREAM : layers;
    for (unsigned i=0; i<ranges; i++) {
        /* Tile progress uses logical layer IDs. In the 8K retained
         * profile keep both events on that clock; only reader seats
         * and bank retirement use the compact stream ordinal. */
        unsigned event_layer = i;
#ifdef GL_METAL_SPREAD30
        if (phase != 2) event_layer = (unsigned)gl_stream_layer((int)i);
#endif
        uint64_t value = g->metal.epoch+event_layer+1;
        if (gl_rotation_enter(&g->rotation, (int)i, phase)) { rc=-1; break; }
#ifndef GL_METAL_READER_READY
        if (gl_memory(g, NULL)) { rc=-1; break; }
        ready.signaledValue = value;
        g->metal.stats.received++;
#else
        if (done.signaledValue < MG_DONE_SCALE*value) {
            g->metal.stats.wait_calls++;
#endif
        while (![done waitUntilSignaledValue:MG_DONE_SCALE*value timeoutMS:100]) {
            if (cmd.status == MTLCommandBufferStatusError ||
                salt_manifest_now_ns()-g->rotation.compute_begin > UINT64_C(120000000000)) {
                rc=-1; break;
            }
        }
#ifdef GL_METAL_READER_READY
        }
#endif
        if (rc || gl_rotation_leave(&g->rotation, (int)i)) { rc=-1; break; }
        if (phase != 2) g->rotation.traffic[phase].layer_ns +=
            g->rotation.compute_end - g->rotation.compute_begin;
        g->metal.stats.released++;
    }
    if (rc) {
        /* Drain only after joining every in-flight writer. The failed
         * generation is discarded and cannot publish or recycle a seat. */
        gl_rotation_close(&g->rotation);
    }
    /* A zero-range draft may overlap target READY publication. It must
     * not write the epoch, even to add zero. */
#ifdef GL_METAL_SPREAD30
    if (ranges) g->metal.epoch += layers;
#else
    if (ranges) g->metal.epoch += ranges;
#endif
    if (rc && ready.signaledValue < MG_READY_SCALE*g->metal.epoch)
        ready.signaledValue = MG_READY_SCALE*g->metal.epoch;
#endif
    [cmd waitUntilCompleted];
    g->metal.stats.completions[phase]++;
    if (cmd.status != MTLCommandBufferStatusCompleted || g->metal.status) rc=-1;
    mg_drop(g);
#ifdef GL_METAL_DECODE_IO
    if (!rc && !phase && layers==LAYERS && gl_metal_stream(g,1)) return -1;
#endif
    return rc;
}

static uint32_t mg_off(const Glimmer *g, const void *p) {
    return (uint32_t)((uintptr_t)p-(uintptr_t)g);
}

static id<MTLComputeCommandEncoder> mg_kernel(Glimmer *g, int kernel) {
#ifdef GL_METAL_CAPTURE
    GlMetalRecording *r=g->metal.record;
    if (r) {
        g->metal.indirect=NULL;
        if (r->count>=MG_NODE_CAP) return nil;
        id<MTLIndirectComputeCommand> cmd=[(id<MTLIndirectCommandBuffer>)r->icb
                                         indirectComputeCommandAtIndex:r->count];
        [cmd setComputePipelineState:[(NSArray *)g->device.pipeline objectAtIndex:kernel]];
        [cmd setBarrier];
        g->metal.indirect=cmd;
        return nil;
    }
#endif
    id<MTLComputeCommandEncoder> e = g->metal.encoder;
    if (!e) {
        e = [(id<MTLCommandBuffer>)g->metal.command computeCommandEncoder];
        g->metal.encoder = e;
    }
    [e setComputePipelineState:[(NSArray *)g->device.pipeline objectAtIndex:kernel]];
    return e;
}

static int mg_grid(Glimmer *g, id<MTLComputeCommandEncoder> e, int x, int y, int width) {
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) {
        id<MTLIndirectComputeCommand> cmd=g->metal.indirect;
        if (!cmd || x<=0 || y<=0) return -1;
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        g->metal.record->count++;
        g->metal.indirect=NULL;
        return 0;
    }
#endif
    if (!e || x<=0 || y<=0) return -1;
    [e dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    g->metal.stats.dispatches++;
    return 0;
}

static id<MTLComputeCommandEncoder> mg_args(Glimmer *g, int kernel, MgArgs p) {
    id<MTLComputeCommandEncoder> e = mg_kernel(g,kernel);
#ifdef GL_METAL_CAPTURE
    GlMetalRecording *r=g->metal.record;
    if (r && g->metal.indirect) {
        id<MTLIndirectComputeCommand> cmd=g->metal.indirect;
        r->node[r->count].args=p;
        [cmd setKernelBuffer:(id)g->device.work offset:0 atIndex:0];
        [cmd setKernelBuffer:(id)g->device.work offset:offsetof(Glimmer,metal.status) atIndex:1];
        [cmd setKernelBuffer:(id)g->device.work offset:mg_off(g,&r->node[r->count]) atIndex:2];
        unsigned i=g->metal.layers-1;
        if (kernel==MG_HEADS && p.n==HEADS) r->pos[i].query=r->count;
        else if (kernel==MG_HEADS) r->pos[i].key=r->count;
        else if (kernel==MG_CACHE) r->pos[i].cache=r->count;
#ifdef GL_METAL_PACKED_DECODE
        else if (kernel==MG_STORE) r->pos[i].cache=r->count;
        else if (kernel==MG_COMPACT) r->pos[i].attention=r->count;
#ifdef GL_METAL_KV_TILE
        else if (kernel==MG_TILED) {
            r->pos[i].attention=r->count;
            r->tiled_layers++;
        }
#endif
#endif
        else if (kernel==MG_TAP) r->pos[i].tap=r->count;
        else if (kernel==MG_ATTN) {
            r->pos[i].attention=r->count;
#ifdef GL_BF16_C99
            [cmd setThreadgroupMemoryLength:32*sizeof(float) atIndex:0];
#else
            [cmd setThreadgroupMemoryLength:CONTEXT*sizeof(float) atIndex:0];
#endif
        }
        return nil;
    }
#endif
    [e setBuffer:(id)g->device.work offset:0 atIndex:0];
    [e setBuffer:(id)g->device.work offset:offsetof(Glimmer,metal.status) atIndex:1];
    [e setBytes:&p length:sizeof p atIndex:2];
    return e;
}

static int mg_norm(Glimmer *g, float *x, float *y, int n, float *gain, int add) {
    MgNorm p = {mg_off(g,x)/4, mg_off(g,add ? g->projected : y)/4, mg_off(g,y)/4,
                (uint32_t)n,H,gain ? SALT_TENSOR_ENCODING_F32 : 0,add ? 1e-8f : 1e-5f,1.f};
    id<MTLComputeCommandEncoder> e = mg_kernel(g,add ? MG_ADD : MG_NORM);
#ifdef GL_METAL_CAPTURE
    GlMetalRecording *r=g->metal.record;
    if (r && g->metal.indirect) {
        id<MTLIndirectComputeCommand> cmd=g->metal.indirect;
        r->node[r->count].norm=p;
        [cmd setKernelBuffer:(id)g->device.work offset:0 atIndex:0];
        [cmd setKernelBuffer:(id)g->device.work offset:gain ? mg_off(g,gain) : 0 atIndex:1];
        [cmd setKernelBuffer:(id)g->device.work offset:offsetof(Glimmer,metal.status) atIndex:2];
        [cmd setKernelBuffer:(id)g->device.work offset:mg_off(g,&r->node[r->count]) atIndex:3];
        [cmd setThreadgroupMemoryLength:H*sizeof(float) atIndex:0];
    }
#endif
    [e setBuffer:(id)g->device.work offset:0 atIndex:0];
    [e setBuffer:(id)g->device.work offset:gain ? mg_off(g,gain) : 0 atIndex:1];
    [e setBuffer:(id)g->device.work offset:offsetof(Glimmer,metal.status) atIndex:2];
    [e setBytes:&p length:sizeof p atIndex:3];
    [e setThreadgroupMemoryLength:H*sizeof(float) atIndex:0];
    return mg_grid(g,e,n,1,256);
}

static int mg_pack(Glimmer *g, float *x, int n, int cols) {
    if (cols>F || cols%256 || n<1 || n>MAX_BATCH) return -1;
    MgArgs a = {.x=mg_off(g,x),.y=mg_off(g,g->codes),.z=mg_off(g,g->sums),
                .w=mg_off(g,g->scales),.n=(uint32_t)cols};
    g->quantized_rows+=n;
    return mg_grid(g,mg_args(g,MG_PACK,a),n,1,256);
}

#ifdef GL_METAL_TREE_WIDE
/* The Tree11 recording shares weight fragments across two eight-row halves.
 * Small K/V projections lose parallelism; the head keeps its old grid. */
static int mg_tree_wide(const GlProjection *p) {
    return p->batch==DF_NODES &&
        ((p->cols==H && (p->rows==F || p->rows==Q)) ||
         (p->rows==H && (p->cols==F || p->cols==Q)));
}
#endif

static int mg_mm_at(Glimmer *g, Matrix *m, float *x, float *y, int n, int draft, int first) {
    GlProjection p;
    if (gl_projection(g,m,x,y,n,draft,&p)) return -1;
    if (first) {
        // Row-relative views of the existing W4A8 pack, not a second pack.
        if (draft || first<0 || first>MAX_BATCH-n) return -1;
        p.input+=first*p.cols*sizeof(*g->codes);
        p.sums+=first*(p.cols/GL_GROUP)*sizeof(*g->sums);
        p.steps+=first*sizeof(*g->scales);
    }
    int k = mg_target_kernel(n);
    if (draft) {
        p.a16 = SALT_TENSOR_ENCODING_FRACTIONAL_Q4;
        p.input = mg_off(g,x);
        k = MG_A16;
    }
#ifdef GL_METAL_TREE_WIDE
    else if (g->verifying && mg_tree_wide(&p)) k=MG_WIDE;
#endif
#ifdef GL_METAL_FFN_SG2
    if (g->verifying && k==MG_INTEGER && n==DF_ROWS &&
        ((p.rows==F && p.cols==H) || (p.rows==H && p.cols==F))) k=MG_FFN_SG2;
#endif
    int pipeline=k;
    id<MTLBuffer> weights=g->device.weights;
#ifdef GL_METAL_FILE_KEEP
    if (m->file[0]) {
        weights=m->file[0]->buffer;
        pipeline=k==MG_INTEGER ? MG_FILE_8 : k==MG_WIDE ? MG_FILE_16 :
                 k==MG_B1 ? MG_FILE_B1 : MG_FILE_SHORT;
    }
#endif
    id<MTLComputeCommandEncoder> e=mg_kernel(g,pipeline);
#ifdef GL_METAL_CAPTURE
    GlMetalRecording *r=g->metal.record;
    if (r && g->metal.indirect) {
        id<MTLIndirectComputeCommand> cmd=g->metal.indirect;
        r->node[r->count].job=p;
#ifdef GL_METAL_FFN_SG2
        r->ffn_sg2+=pipeline==MG_FFN_SG2;
#endif
#ifdef GL_METAL_TREE_WIDE
        r->tree_wide+=k==MG_WIDE;
#endif
        [cmd setKernelBuffer:weights offset:0 atIndex:0];
#ifdef GL_METAL_FILE_KEEP
        if (m->file[0]) {
            [cmd setKernelBuffer:(id)m->file[1]->buffer offset:0 atIndex:3];
            [cmd setKernelBuffer:(id)m->file[2]->buffer offset:0 atIndex:4];
        }
#endif
        [cmd setKernelBuffer:(id)g->device.work offset:0 atIndex:1];
        [cmd setKernelBuffer:(id)g->device.work offset:mg_off(g,&r->node[r->count]) atIndex:2];
        if (y==g->keys) r->pos[g->metal.layers-1].k=r->count;
        if (y==g->values) r->pos[g->metal.layers-1].v=r->count;
    }
#endif
    [e setBuffer:weights offset:0 atIndex:0];
#ifdef GL_METAL_FILE_KEEP
    if (e && m->file[0]) {
        [e setBuffer:(id)m->file[1]->buffer offset:0 atIndex:3];
        [e setBuffer:(id)m->file[2]->buffer offset:0 atIndex:4];
    }
#endif
    [e setBuffer:(id)g->device.work offset:0 atIndex:1];
    [e setBytes:&p length:sizeof p atIndex:2];
    unsigned rows,tokens;
    mg_shape(k,&rows,&tokens);
    int threads=draft ? 256 : 128;
#ifdef GL_METAL_FFN_SG2
    if (k==MG_FFN_SG2) { rows=32; tokens=8; threads=64; }
#endif
    if (mg_grid(g,e,(p.rows+rows-1)/rows,(n+tokens-1)/tokens,threads)) return -1;
    if (draft) {
        g->draft->stats.projections++;
        g->gpu_draft++;
        g->metal.stats.draft_panels++;
    } else {
        g->device.completed[g->decoding]++;
        g->metal.stats.panels+=k!=MG_B1 && k!=MG_SHORT;
    }
    return 0;
}

static int mg_mm(Glimmer *g, Matrix *m, float *x, float *y, int n, int draft) {
    return mg_mm_at(g,m,x,y,n,draft,0);
}

static int mg_heads(Glimmer *g, float *x, int heads, int start, int n,
                    float *gain, int rope, float scale) {
    MgArgs p = {.x=mg_off(g,x),.y=gain ? mg_off(g,gain) : 0,
                .z=rope ? mg_off(g,g->cosine) : 0,.w=mg_off(g,g->sine),
                .m=(uint32_t)start,.n=(uint32_t)heads,.scale=scale};
#ifdef GL_METAL_TREE
    if (g->verifying && n==DF_NODES) p.tree=mg_off(g,g->metal.tree.path);
#endif
    return mg_grid(g,mg_args(g,MG_HEADS,p),heads*n,1,DIM);
}

static uint32_t mg_kv_offset(Glimmer *g, int layer, int side) {
    return g->layers[layer].capacity==RING ?
        mg_off(g,g->cached[side].local[layer-layer/4]) : mg_off(g,g->cached[side].global[layer/4]);
}

#ifdef GL_METAL_LOCAL_DIRECT
static int mg_local_direct(const Glimmer *g, int capacity) {
    return capacity==RING && RING==2560 && WINDOW==2048 && !g->decoding && !g->verifying;
}
#endif

static int mg_attention(Glimmer *g, int start, int n, int layer, int draft_layer) {
    int draft = draft_layer>=0;
    int capacity=draft ? CONTEXT : g->layers[layer].capacity;
    int end = start+n, span = end;
    if (draft) span = (start<WINDOW ? start : WINDOW-1)+n;
    else if (capacity==RING && span>WINDOW) span=WINDOW;
    if (start<0 || end>CONTEXT || n<1 || span<1) return -1;
    MgArgs p = {.x=mg_off(g,g->queries),
                .y=draft ? mg_off(g,g->draft->keys[draft_layer]) : mg_off(g,g->keys),
                .z=draft ? mg_off(g,g->draft->values[draft_layer]) : mg_off(g,g->values),
                .w=mg_off(g,g->attention),.u=(uint32_t)capacity,
                .v=draft ? 0 : mg_off(g,g->gated),.m=(uint32_t)start,.n=(uint32_t)n,
                .scale=g->metal.scale};
#ifdef GL_METAL_TREE
    if (!draft && g->verifying && n==DF_NODES) p.tree=mg_off(g,g->metal.tree.path);
#endif
#ifdef GL_BF16_C99
    if (!draft) span=32;
#ifdef GL_BF_SPLIT
    if (!draft) {
        /* Bound each dispatch, reusing inactive FFN storage. The logical
         * batch, partition cuts and ordered command buffer are unchanged. */
#ifdef GL_METAL_REGISTER
        enum { Panel=16 };
#else
        enum { Panel=64 };
#endif
        int global=capacity==CONTEXT;
#ifdef GL_METAL_RING_PREFILL
        if (mg_local_direct(g,capacity)) {
            p.y=mg_kv_offset(g,layer,0);
            p.z=mg_kv_offset(g,layer,1);
        }
#endif
        if (CONTEXT%GL_BF_PART || Panel*HEADS*GL_BF_PARTS*(DIM+2)>MAX_BATCH*F) return -1;
        for (int off=0;off<n;off+=Panel) {
            int rows=n-off<Panel ? n-off : Panel;
            p.m=start+off;
            p.n=mg_off(g,g->up);
            p.x=mg_off(g,g->queries+off*Q);
            p.v=mg_off(g,g->gated+off*Q);
            p.w=mg_off(g,g->attention+off*Q);
            int kernel=MG_ATTN;
#ifdef GL_METAL_GLOBAL_LINEAR
            if (global && !g->decoding && !g->verifying) kernel=MG_GLOBAL_LINEAR;
#endif
#ifdef GL_METAL_LOCAL_DIRECT
            if (mg_local_direct(g,capacity))
                kernel=MG_LOCAL_DIRECT;
#endif
            id<MTLComputeCommandEncoder> e=mg_args(g,kernel,p);
            [e setThreadgroupMemoryLength:32*sizeof(float) atIndex:0];
            int splits=global ? GL_BF_PARTS : 1;
#ifdef GL_METAL_ACTIVE_SPLITS
            // The final query bounds the active grid of this chronological panel.
            if (global) splits=1+(start+off+rows-1)/GL_BF_PART;
#endif
            if (mg_grid(g,e,rows*HEADS,splits,DIM)) return -1;
#ifdef GL_METAL_GLOBAL_LINEAR
            if (kernel==MG_GLOBAL_LINEAR) g->metal.stats.global_linear++;
#endif
#ifdef GL_METAL_LOCAL_DIRECT
            if (kernel==MG_LOCAL_DIRECT) g->metal.stats.local_direct++;
#endif
            if (global && mg_grid(g,mg_args(g,MG_MERGE,p),rows*HEADS,1,DIM)) return -1;
        }
        return 0;
    }
#endif
#else
    if (!draft && !g->decoding && !g->verifying && capacity==CONTEXT) {
        // Fixed across active history. FFN starts only after every attention
        // panel of the layer, on the same ordered encoder.
        enum { Panel=64 };
        if ((size_t)Panel*HEADS*CONTEXT > sizeof g->up / sizeof(float)) return -1;
        p.u=mg_off(g,g->up);
        for (int off=0;off<n;off+=Panel) {
            int rows=n-off<Panel ? n-off : Panel;
            p.m=start+off; p.n=rows;
            p.x=mg_off(g,g->queries+off*Q);
            p.v=mg_off(g,g->gated+off*Q);
            p.w=mg_off(g,g->attention+off*Q);
            if (mg_grid(g,mg_args(g,MG_GROUP_QK,p),(p.m+rows+127)/128,rows*(KV/DIM),128)) return -1;
            id<MTLComputeCommandEncoder> prob=mg_args(g,MG_GROUP_PROB,p);
            [prob setThreadgroupMemoryLength:((p.m+rows+3)/4)*16 atIndex:0];
            if (mg_grid(g,prob,rows*HEADS,1,128) ||
                mg_grid(g,mg_args(g,MG_GROUP_AV,p),DIM/32,rows*(KV/DIM),128)) return -1;
        }
        return 0;
    }
#endif
    id<MTLComputeCommandEncoder> e=mg_args(g,MG_ATTN,p);
    [e setThreadgroupMemoryLength:((span+3)/4)*16 atIndex:0];
    return mg_grid(g,e,n*HEADS,1,DIM);
}

static int mg_act(Glimmer *g, int n) {
    MgArgs p={.x=mg_off(g,g->mlp),.y=mg_off(g,g->up)};
    return mg_grid(g,mg_args(g,MG_ACT,p),n*F/256,1,256);
}

static int mg_pick(Glimmer *g, float *logits, int *out, int n, int count) {
    MgArgs p={.x=mg_off(g,logits),.y=mg_off(g,out),.n=(uint32_t)count};
#ifdef GL_METAL_TOP16
    if (count==DF_TOP) {
        // The last draft down projection retired g->mlp. Its prefix holds
        // sorted scores and IDs until the merge, in the same serial encoder.
        if (n<1 || n>=DF_ROWS || (size_t)n*256*DF_TOP*2*sizeof(float)>sizeof g->mlp) return -1;
        p.z=mg_off(g,g->mlp);
        if (mg_grid(g,mg_args(g,MG_SHORTLIST,p),256,n,256)) return -1;
        p.m=1;
        return mg_grid(g,mg_args(g,MG_SHORTLIST,p),1,n,256);
    }
#endif
    return mg_grid(g,mg_args(g,MG_PICK,p),n,1,256);
}

static int mg_target_attention(Glimmer *g, int layer, int start, int n) {
#ifdef GL_METAL_PACKED_DECODE
    int capacity=g->layers[layer].capacity;
    if (g->decoding) {
        if (n<1 || (n>DF_ROWS && n!=DF_NODES) || start<0 || start>CONTEXT-n) return -1;
        MgArgs p={.x=mg_off(g,g->queries),.y=mg_kv_offset(g,layer,0),.z=mg_kv_offset(g,layer,1),
            .w=mg_off(g,g->attention),.u=(uint32_t)capacity,.v=mg_off(g,g->gated),
            .m=(uint32_t)start,.n=mg_off(g,g->up),.scale=g->metal.scale};
#ifdef GL_METAL_TREE
        if (n==DF_NODES) {
            if (!g->verifying || !gl_tree_eligible(start,DF_ROWS)) return -1;
            p.tree=mg_off(g,g->metal.tree.path);
        }
#endif
        int global=capacity==CONTEXT;
#ifdef GL_METAL_PACKED_SHARED
        const int groups=HEADS/4;
#else
        const int groups=HEADS;
#endif
        int kernel=MG_COMPACT, grid=n*groups, threads=DIM;
#ifdef GL_METAL_KV_TILE
        if (n==DF_ROWS) {
            kernel=MG_TILED;
            grid=(n/GL_METAL_KV_TILE)*(HEADS/2);
            threads=64*GL_METAL_KV_TILE;
        }
#endif
        if (mg_grid(g,mg_args(g,kernel,p),grid,global?GL_BF_PARTS:1,threads) ||
            (global && mg_grid(g,mg_args(g,MG_MERGE,p),n*HEADS,1,DIM))) return -1;
        g->metal.stats.compact_rows+=(uint32_t)n;
        return 0;
    }
#endif
    return mg_attention(g,start,n,layer,-1);
}

static int mg_cache(Glimmer *g, int layer, int start, int n) {
    int local = g->layers[layer].capacity==RING;
    int first = local && start>=WINDOW ? start-WINDOW+1 : 0;
    /* The chronological PREFILL tile loop keeps the same layer's expanded
     * rows in place. RING holds the window plus a complete incoming tile. */
#ifdef GL_METAL_LOCAL_REUSE
    if (!g->decoding && !g->verifying && g->tile) first=start;
#else
    if (!local && !g->decoding && !g->verifying && g->tile) first=start;
#endif
    MgArgs a={.x=mg_off(g,g->keys),.y=mg_off(g,g->values),
        .z=mg_kv_offset(g,layer,0),.w=mg_kv_offset(g,layer,1),
        .u=(uint32_t)first,.v=(uint32_t)g->layers[layer].capacity,
        .m=(uint32_t)start,.n=(uint32_t)(start+n)};
    if (local) g->local_rows+=n;
    else g->global_rows+=n;
#ifdef GL_METAL_PACKED_DECODE
    if (g->decoding) {
        // New rows only. Each recorded width fixes its own store grid.
        if (n<1 || (n>DF_ROWS && n!=DF_NODES)) return -1;
        a.u=a.m;
        return mg_grid(g,mg_args(g,MG_STORE,a),(n*8+127)/128,2,128);
    }
#endif
#ifdef GL_METAL_RING_PREFILL
    if (mg_local_direct(g,g->layers[layer].capacity)) {
        // Only newly projected rows are stored. Older rows stay in the
        // canonical layer ring; no consumer reads the expanded scratch.
        a.u=a.m;
        return mg_grid(g,mg_args(g,MG_STORE,a),(n*8+127)/128,2,128);
    }
#endif
    int extent=start+n-first;
#ifdef GL_METAL_CAPTURE
    if (g->metal.record) extent=CONTEXT;
#endif
    return mg_grid(g,mg_args(g,MG_CACHE,a),(extent*8+127)/128,2,128);
}

/* The C cursor supplies every cell (including each chronological tile).
 * Only the terminal cell submits. No per-projection host transitions. */
static int mg_encode_cell(Glimmer *g, const SaltTextTokenCell *cell, int last_only) {
    if (g->cursor>=g->program.cell_count || cell!=g->program.cells+g->cursor) return -1;
#ifdef GL_METAL_CAPTURE
    if (g->decoding && !g->metal.record)
        return cell->kind==SALT_TEXT_TOKEN_FINALIZE ? mg_replay(g) : 0;
#endif
    int n=g->batch, tile=g->tile, start=g->start, i=cell->layer;
    Layer *l=i>=0 ? g->layers+i : NULL;
    int local=l && l->capacity==RING;
    int at=l ? start%l->capacity*KV : 0;
    int out=g->verifying ? n : 1;
    float *x=g->states+tile*H, *b=g->phase.branches+tile*H;
    float *logits=out>1 ? g->up : g->logits;
    if (n<1 || start<0 || start>CONTEXT-n || (l && n>MAX_BATCH)) return -1;
    // All prompt rows still own K/V. Only the final prompt row has an
    // output consumer past K/V in the untapped last layer. Keep tile
    // progress and the single layer completion on the original C cursor.
    int tail=last_only && i==LAYERS-1 && !g->decoding && !g->verifying &&
             !g->prefill.position_logits;
    int emit=!tail || tile+n==g->walk_rows;
    int first=tail ? n-1 : 0;
    if (tail && cell->kind!=SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT &&
        cell->kind!=SALT_TEXT_TOKEN_INPUT_NORM && cell->kind!=SALT_TEXT_TOKEN_QKV &&
        cell->kind!=SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE) {
        if (!emit) {
#ifdef GL_METAL_CONTEXT
            if (cell->kind==SALT_TEXT_TOKEN_ATTENTION_RESIDUAL) mg_prompt_tile(g,i,0);
            if (cell->kind==SALT_TEXT_TOKEN_LAYER_RESIDUAL) mg_prompt_tile(g,i,1);
#endif
            return 0;
        }
        x+=first*H;
        b+=first*H;
        start+=first;
        tile+=first;
        n=1;
    }
    switch (cell->kind) {
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:
        if (!tile) {
            if (!i && mg_begin(g)) return -1;
            if (mg_layer(g,g->decoding,i)) return -1;
            g->visited++;
        }
        return !i ? mg_norm(g,x,x,n,NULL,0) : 0;
    case SALT_TEXT_TOKEN_INPUT_NORM:
        return mg_norm(g,x,g->norm,n,l->gain[0],0);
    case SALT_TEXT_TOKEN_QKV:
        if (start%l->capacity+n>l->capacity || mg_pack(g,g->norm,n,H) ||
            (emit && mg_mm_at(g,&l->q,g->norm+first*H,g->queries,n-first,0,first)) ||
            mg_mm(g,&l->k,g->norm,g->keys+at,n,0) || mg_mm(g,&l->v,g->norm,g->values+at,n,0)) return -1;
        return emit ? mg_mm_at(g,&l->gate,g->norm+first*H,g->gated,n-first,0,first) : 0;
    case SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE:
        if (mg_heads(g,g->keys+at,KV/DIM,start,n,NULL,local,1.f) || mg_cache(g,i,start,n)) return -1;
        return emit ? mg_heads(g,g->queries,HEADS,start+first,n-first,NULL,local,3.87f) : 0;
    case SALT_TEXT_TOKEN_ATTENTION: return mg_target_attention(g,i,start,n);
    case SALT_TEXT_TOKEN_O_PROJECTION:
        if (mg_pack(g,g->attention,n,Q)) return -1;
        return mg_mm(g,&l->o,g->attention,g->projected,n,0);
    case SALT_TEXT_TOKEN_ATTENTION_RESIDUAL:
        if (mg_norm(g,x,b,n,l->gain[1],1)) return -1;
#ifdef GL_METAL_CONTEXT
        mg_prompt_tile(g,i,0);
#endif
        return 0;
    case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT: return 0;
    case SALT_TEXT_TOKEN_POST_ATTN_NORM: return mg_norm(g,b,g->norm,n,l->gain[2],0);
    case SALT_TEXT_TOKEN_DENSE_GATE_UP:
#ifdef GL_METAL_PROJECTION_READY
        if (g->metal.record) g->metal.record->ffn[i] = g->metal.record->count;
        else if (!tile) mg_wait_ffn(g,0,i);
#endif
        if (mg_pack(g,g->norm,n,H) || mg_mm(g,&l->up_gate,g->norm,g->mlp,n,0)) return -1;
        return mg_mm(g,&l->up,g->norm,g->up,n,0);
    case SALT_TEXT_TOKEN_DENSE_ACTIVATION: return mg_act(g,n);
    case SALT_TEXT_TOKEN_DENSE_DOWN:
        if (mg_pack(g,g->mlp,n,F)) return -1;
        return mg_mm(g,&l->down,g->mlp,g->projected,n,0);
    case SALT_TEXT_TOKEN_LAYER_RESIDUAL:
        if (mg_norm(g,b,x,n,l->gain[3],1)) return -1;
        if (g->assisted && i%12==1) {
            MgArgs a={.x=mg_off(g,x),.y=mg_off(g,g->draft->features),.z=(uint32_t)(i-1)/12,
                      .m=(uint32_t)start,.n=(uint32_t)g->draft->context_end};
            if (mg_grid(g,mg_args(g,MG_TAP,a),n*H/256,1,256)) return -1;
        }
        if (tile+n==g->walk_rows) mg_done(g,g->decoding);
#ifdef GL_METAL_CONTEXT
        else mg_prompt_tile(g,i,1);
#endif
        return 0;
    case SALT_TEXT_TOKEN_FINAL_NORM:
        return mg_norm(g,out>1 ? x : x+(n-1)*H,g->norm,out,g->final_gain,0);
    case SALT_TEXT_TOKEN_HEAD:
        if (mg_pack(g,g->norm,out,H)) return -1;
        return mg_mm(g,&g->head,g->norm,logits,out,0);
    case SALT_TEXT_TOKEN_SOFTCAP: {
        MgArgs p={.x=mg_off(g,logits),.n=(uint32_t)out*VOCAB};
        return mg_grid(g,mg_args(g,MG_CAP,p),(p.n+255)/256,1,256);
    }
    case SALT_TEXT_TOKEN_FINALIZE:
        if (mg_pick(g,logits,out>1 ? g->draft->predictions : &g->selected,out,1) ||
            mg_finish(g,g->decoding,LAYERS) || g->rotation.next!=LAYERS || g->rotation.held!=-1) return -1;
        g->device.waves[g->decoding]++;
        return 0;
    default: return -1;
    }
}

int gl_metal_cell(Glimmer *g, const SaltTextTokenCell *cell) {
#ifdef GL_METAL_LAST_ROW
    return mg_encode_cell(g,cell,1);
#else
    return mg_encode_cell(g,cell,0);
#endif
}

#ifdef GL_METAL_CAPTURE
static int mg_capture(Glimmer *g) {
    id<MTLDevice> dev=[(id<MTLCommandQueue>)g->device.queue device];
    MTLIndirectCommandBufferDescriptor *desc=[[[MTLIndirectCommandBufferDescriptor alloc] init] autorelease];
    desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
    desc.inheritBuffers=NO;
    desc.inheritPipelineState=NO;
#ifdef GL_METAL_FILE_KEEP
    desc.maxKernelBufferBindCount=5;
#else
    desc.maxKernelBufferBindCount=4;
#endif
    g->decoding=1;
    for (int slot=0;slot<(g->assisted ? DF_RECORDINGS : 1);slot++) {
        int n=slot==DF_ROWS ? DF_NODES : slot+1;
        GlMetalRecording *r=&g->metal.width[slot];
        r->icb=[dev newIndirectCommandBufferWithDescriptor:desc maxCommandCount:MG_NODE_CAP
                                                   options:MTLResourceStorageModeShared];
        if (!r->icb) return -1;
        g->metal.record=r;
        g->batch=g->walk_rows=n;
        g->verifying=n>1;
        g->device.completed[1]=g->metal.stats.panels=0;
#ifdef GL_METAL_PACKED_DECODE
        g->metal.stats.compact_rows=0;
#endif
        g->local_rows=g->global_rows=g->quantized_rows=0;
        for (g->cursor=1;g->cursor<g->program.cell_count;g->cursor++)
            if (gl_metal_cell(g,g->program.cells+g->cursor)) return -1;
        if (r->count<=r->begin[LAYERS] || g->device.completed[1]!=8*LAYERS+1) return -1;
        for (int i=0;i<LAYERS;i++) {
#ifdef GL_METAL_PROJECTION_READY
            if (r->ffn[i]<=r->begin[i] || r->ffn[i]>=r->begin[i+1]) return -1;
#endif
            if (r->begin[i]>=r->begin[i+1] || !r->pos[i].k || !r->pos[i].v ||
                !r->pos[i].key || !r->pos[i].query || !r->pos[i].attention || !r->pos[i].cache ||
                (g->assisted && i%12==1 && !r->pos[i].tap)) return -1;
        }
#ifdef GL_METAL_PACKED_DECODE
        if (g->metal.stats.compact_rows!=g->local_rows+g->global_rows ||
            g->metal.stats.compact_rows!=(uint32_t)(n*LAYERS)) return -1;
#endif
#ifdef GL_METAL_TREE_WIDE
        if (r->tree_wide!=(n==DF_NODES ? 6u*LAYERS : 0u)) return -1;
#endif
#ifdef GL_METAL_KV_TILE
        if (r->tiled_layers!=(n==DF_ROWS ? (uint32_t)LAYERS : 0u)) return -1;
#endif
        r->projections=(uint32_t)g->device.completed[1];
        r->local=(uint32_t)g->local_rows;
        r->global=(uint32_t)g->global_rows;
        r->quantized=(uint32_t)g->quantized_rows;
        r->panels=g->metal.stats.panels;
#ifdef GL_METAL_FFN_SG2
        if (r->ffn_sg2!=(n==DF_ROWS ? 3u*LAYERS : 0u)) return -1;
#endif
        g->metal.record=NULL;
    }
    g->decoding=g->verifying=g->batch=g->walk_rows=0;
    g->cursor=0;
    return 0;
}

static int mg_execute_range(Glimmer *g, GlMetalRecording *r, unsigned first, unsigned end) {
    if (end<=first || end>r->count) return -1;
    id<MTLComputeCommandEncoder> e=g->metal.encoder;
    if (!e) {
        e=[(id<MTLCommandBuffer>)g->metal.command computeCommandEncoder];
        if (!e) return -1;
        g->metal.encoder=e;
        [e useResource:(id)g->device.work usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        [e useResource:(id)g->device.weights usage:MTLResourceUsageRead];
    }
#ifdef GL_METAL_FILE_KEEP
    /* Consecutive fixed layers can share an encoder. Declare each range,
     * not only the resources used by the first layer in that encoder. */
    if (first != r->begin[LAYERS]) {
        const GlReadPlan *p=g->layers[g->metal.layers-1].fixed_plan;
        if (p) for (int i=0;i<p->file_count;i++)
            [e useResource:(id)p->file[i].buffer usage:MTLResourceUsageRead];
    }
#endif
    [e executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)r->icb withRange:NSMakeRange(first,end-first)];
    g->metal.stats.dispatches+=end-first;
    return 0;
}

static int mg_replay(Glimmer *g) {
    int n=g->batch, start=g->position;
    if (n<1 || (n>DF_ROWS && n!=DF_NODES) || g->start!=start || start<0 || start>CONTEXT-n ||
        start%RING+n>RING || (n>1)!=!!g->verifying) return -1;
    GlMetalRecording *r=&g->metal.width[n>DF_ROWS ? DF_ROWS : n-1];
    if (!r->icb || mg_begin(g)) return -1;
    for (int i=0;i<LAYERS;i++) {
        /* Patch only live position fields in the original command slots.
         * The prior target completion fences every use of this recording. */
        int capacity=g->layers[i].capacity;
        uint32_t at=(uint32_t)(start%capacity)*KV*sizeof(float);
        r->node[r->pos[i].k].job.output=mg_off(g,g->keys)+at;
        r->node[r->pos[i].v].job.output=mg_off(g,g->values)+at;
        MgArgs *key=&r->node[r->pos[i].key].args;
        key->x=mg_off(g,g->keys)+at;
        key->m=start;
        r->node[r->pos[i].query].args.m=start;
        r->node[r->pos[i].attention].args.m=start;
        MgArgs *cache=&r->node[r->pos[i].cache].args;
        cache->m=start;
        cache->n=start+n;
#ifdef GL_METAL_PACKED_DECODE
        cache->u=start;
#else
        cache->u=capacity==RING && start>=WINDOW ? start-WINDOW+1 : 0;
#endif
        if (r->pos[i].tap) {
            MgArgs *tap=&r->node[r->pos[i].tap].args;
            tap->m=start;
            tap->n=g->draft->context_end;
        }
        if (mg_layer(g,1,i)) return -1;
#ifndef GL_RESIDENT
#ifdef GL_METAL_PROJECTION_READY
        if (gl_target_range(i)>=0) {
            if (mg_execute_range(g,r,r->begin[i],r->ffn[i])) return -1;
            mg_wait_ffn(g,1,i);
            if (mg_execute_range(g,r,r->ffn[i],r->begin[i+1])) return -1;
        } else
#endif
        if (mg_execute_range(g,r,r->begin[i],r->begin[i+1])) return -1;
        mg_done(g,1);
#endif
    }
#ifdef GL_RESIDENT
    if (mg_execute_range(g,r,0,r->count)) return -1;
#else
    if (mg_execute_range(g,r,r->begin[LAYERS],r->count)) return -1;
#endif
    if (mg_finish(g,1,LAYERS) || g->rotation.next!=LAYERS || g->rotation.held!=-1) return -1;
    g->device.waves[1]++;
    g->device.completed[1]+=r->projections;
    g->metal.stats.replays++;
#ifdef GL_METAL_PACKED_DECODE
    g->metal.stats.compact_rows+=r->local+r->global;
#ifdef GL_METAL_KV_TILE
    g->metal.stats.tiled_layers+=r->tiled_layers;
#endif
#endif
#ifdef GL_METAL_TREE_WIDE
    g->metal.stats.tree_wide+=r->tree_wide;
#endif
#ifdef GL_METAL_FFN_SG2
    g->metal.stats.ffn_sg2+=r->ffn_sg2;
#endif
    g->metal.stats.panels+=r->panels;
    g->local_rows+=r->local;
    g->global_rows+=r->global;
    g->quantized_rows+=r->quantized;
    g->visited+=LAYERS;
    return 0;
}
#endif

static int mg_dkv(Glimmer *g, int i, float *x, int start, int n) {
    GlDraft *d=g->draft;
    GlDraftLayer *l=&d->layer[i];
    if (start<0 || start>CONTEXT-n || mg_mm(g,&l->k,x,g->mlp,n,1) ||
        mg_mm(g,&l->v,x,g->up,n,1) || mg_heads(g,g->mlp,DF_KV/DIM,start,n,l->k_norm,1,1.f)) return -1;
    MgArgs p={.x=mg_off(g,g->mlp),.y=mg_off(g,g->up),
        .z=mg_off(g,d->keys[i]+start*DF_KV),.w=mg_off(g,d->values[i]+start*DF_KV)};
    return mg_grid(g,mg_args(g,MG_DKV,p),n*DF_KV/256,1,256);
}

static int mg_coef(Glimmer *g, Matrix *m, int n) {
    GlDraft *d=g->draft;
    int width=m ? DF_COEF : DF_RANK;
    MgArgs a={.x=mg_off(g,g->norm),.y=m ? mg_off(g,d->coef) : mg_off(g,d->codes),
              .m=m!=NULL,.n=(uint32_t)width};
    id<MTLComputeCommandEncoder> e=mg_args(g,MG_COEF,a);
    if (m) {
        uintptr_t off=(uintptr_t)m->v-(uintptr_t)g->bank;
        if (off>g->bank_bytes || 2*DF_COEF*H>g->bank_bytes-off) return -1;
        [e setBuffer:(id)g->device.weights offset:off atIndex:3];
        d->stats.projections++;
        g->gpu_draft++;
    } else [e setBuffer:(id)g->device.work offset:mg_off(g,d->selector) atIndex:3];
    return mg_grid(g,e,width/32,n,256);
}

static int mg_conv(Glimmer *g, float *kernel, int n, int post) {
    MgArgs a={.x=mg_off(g,post ? g->projected : g->norm),.y=mg_off(g,post ? g->states : g->gated),
              .z=mg_off(g,g->draft->coef+post*DF_COEF/2),.w=mg_off(g,kernel+post*2*H),.m=(uint32_t)post};
    return mg_grid(g,mg_args(g,MG_CONV,a),n*H/256,1,256);
}

int gl_metal_propose(Glimmer *g, int rows) {
    GlDraft *d=g->draft;
    int n=g->position-d->context_end, extra=rows-1;
    if (n<1 || n>=WINDOW || rows<2 || rows>DF_ROWS || g->position>CONTEXT-rows) return -1;
#ifdef GL_METAL_DRAFT_FIXED
    /* All draft matrices are outside the rolling banks. The existing
     * readers start the single following target walk here, not at EMBED. */
    if (g->metal.epoch > UINT64_MAX / MG_READY_SCALE - LAYERS ||
        gl_rotation_begin(&g->rotation, 1)) return -1;
#elif !defined(GL_RESIDENT)
    if (gl_draft_rotation_begin(g)) return -1;
#endif
    if (mg_begin(g)) return -1;
    for (int a=0; a<n; a+=MAX_BATCH) {
        int count=n-a>MAX_BATCH ? MAX_BATCH : n-a;
        if (mg_mm(g,&d->fc,d->features+a*DF_INPUT,g->projected,count,1) ||
            mg_norm(g,g->projected,g->phase.branches+a*H,count,d->hidden_norm,0)) return -1;
    }
    for (int i=0;i<DF_LAYERS;i++) {
        GlDraftLayer *l=d->layer+i;
        if (i<GL_DRAFT_PREFIX) g->metal.stats.visits[2]++;
        else if (mg_layer(g,2,i-GL_DRAFT_PREFIX)) return -1;
        for (int a=0; a<n; a+=MAX_BATCH) {
            int count=n-a>MAX_BATCH ? MAX_BATCH : n-a;
            if (mg_dkv(g,i,g->phase.branches+a*H,d->context_end+a,count)) return -1;
        }
        for (int side=0;side<2;side++) {
            if (mg_norm(g,g->states,g->norm,rows,side ? l->post : l->input,0) ||
                mg_coef(g,l->conv+side,rows) || mg_conv(g,l->kernel[side],rows,0)) return -1;
            if (!side) {
                if (mg_dkv(g,i,g->gated,g->position,rows) || mg_mm(g,&l->q,g->gated,g->queries,rows,1) ||
                    mg_heads(g,g->queries,HEADS,g->position,rows,l->q_norm,1,1.f) ||
                    mg_attention(g,g->position,rows,-1,i) ||
                    mg_mm(g,&l->o,g->attention,g->projected,rows,1)) return -1;
            } else {
                if (mg_mm(g,&l->gate,g->gated,g->mlp,rows,1) || mg_mm(g,&l->up,g->gated,g->up,rows,1) ||
                    mg_act(g,rows) || mg_mm(g,&l->down,g->mlp,g->projected,rows,1)) return -1;
            }
            if (mg_conv(g,l->kernel[side],rows,1)) return -1;
        }
        if (i>=GL_DRAFT_PREFIX) mg_done(g,2);
    }
    if (mg_norm(g,g->states+H,g->norm,extra,d->norm,0) || mg_mm(g,&g->head,g->norm,g->up,extra,1) ||
        mg_coef(g,NULL,extra) || mg_pick(g,g->up,&d->shortlist[0][0],extra,DF_TOP)) return -1;
    MgArgs a={.x=mg_off(g,g->up),.y=mg_off(g,d->shortlist),.z=mg_off(g,d->codes),
              .w=mg_off(g,d->candidates),.u=(uint32_t)g->selected,.n=(uint32_t)extra};
    int groups=1;
#ifdef GL_METAL_TREE
    if (gl_tree_eligible(g->position,rows)) {
        a.tree=mg_off(g,g->metal.tree.edge);
        groups+=1+(DF_ROWS-2)*DF_TOP;
    }
#endif
    id<MTLComputeCommandEncoder> e;
#ifdef GL_RESIDENT
    a.m=1;
    e=mg_args(g,MG_CHOOSE,a);
    [e setBuffer:(id)g->device.weights offset:(uintptr_t)d->predecessor_rows-(uintptr_t)g->bank atIndex:3];
    [e setBuffer:(id)g->device.weights offset:(uintptr_t)d->successor_rows-(uintptr_t)g->bank atIndex:4];
    unsigned remaining=DF_LAYERS;
#else
    if (mg_finish(g,2,GL_DRAFT_STREAM)) return -1;
    d->stats.weight_bytes+=GL_DRAFT_STREAM*(DF_LAYER_BYTES-4u*DF_COEF*H);
    size_t bytes=sizeof d->from[0];
    if (gl_read(d->predecessor,g->selected*bytes,d->from[0],bytes)) return -1;
    for (int t=0;t<extra;t++) for (int j=0;j<DF_TOP;j++) {
        int token=d->shortlist[t][j], k=t*DF_TOP+j;
        if ((unsigned)token>=VOCAB || gl_read(d->successor,token*bytes,d->to[k],bytes) ||
            (t+1<extra && gl_read(d->predecessor,token*bytes,d->from[k+1],bytes))) return -1;
    }
    if (mg_begin(g)) return -1;
    e=mg_args(g,MG_CHOOSE,a);
    [e setBuffer:(id)g->device.work offset:mg_off(g,d->from) atIndex:3];
    [e setBuffer:(id)g->device.work offset:mg_off(g,d->to) atIndex:4];
    unsigned remaining=0;
#endif
    if (mg_grid(g,e,groups,1,DF_TOP) || mg_finish(g,2,remaining)) return -1;
#ifdef GL_METAL_TREE
    if (groups>1 && gl_tree_expand(g)) return -1;
#endif
    d->context_end=g->position;
    return 0;
}
