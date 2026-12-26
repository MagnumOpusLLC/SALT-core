/* Linked only into the component test, instead of projection_cuda.o. */
#include "projection_cuda.cu"
#include <cassert>
#include <cstdio>
#include <initializer_list>

extern "C" float salt_sqrtf(float);
#ifdef GL_CUDA_FFN_PAIR
extern "C" float salt_expf(float);
#endif

#ifdef GL_LONG_CUDA
extern "C" int gl_image_test_fold(Glimmer *);
extern "C" void salt_bf16_matvec(const uint16_t *, int, int, const float *, const float *, float *);
#ifdef GL_BF16_ATTENTION
static uint16_t test_bf(float x) {
    unsigned u; memcpy(&u,&x,sizeof u);
    return (uint16_t)((u+0x7fffu+((u>>16)&1))>>16);
}
static float test_f32(uint16_t x) {
    unsigned u=(unsigned)x<<16; float y; memcpy(&y,&u,sizeof y); return y;
}
static void test_absolute_rows(Glimmer *g) {
    auto s=stream_of(g);
    auto &view=gl_long(g)->view.global;
    const float scale=1.f/salt_sqrtf(float(DIM));
    g->cuda.scale=scale;
    // Compare all output lanes to the ordered path on the same rounded
    // operands. Poison the destination; no future position may contribute.
    for (int i=0;i<MAX_BATCH*Q;i++)
        g->queries[i]=test_f32(test_bf((int((i*83+i/11)%67)-33)*.14f));
    for (int i=0;i<CONTEXT*KV;i++) {
        view.keys[i]=test_bf(((i*113+i/31)%89-44)*.031f);
        view.values[i]=test_bf(((i*73+i/41)%107-53)*.034f);
        g->keys[i]=test_f32(view.keys[i]); g->values[i]=test_f32(view.values[i]);
    }
#ifdef GL_BF_SPLIT
    // Both launches must read the very same rounded operands. Fill the
    // real compact seats with distinct scales, offsets, heads and sides.
    for (int side=0;side<2;side++) for (int i=0;i<CONTEXT*KV;i+=32) {
        auto *c=g->cached[side].global[0]+i/32;
        float *w=(side ? g->values : g->keys)+i;
        auto *v=(side ? view.values : view.keys)+i;
        assert(!salt_fractional_store32(w,c));
        salt_fractional_load32(c,w);
        for (int k=0;k<32;k++) w[k]=test_f32(v[k]=test_bf(w[k]));
    }
#endif
    for (int n : {1,7,8,9,31,32,33,129,512}) {
        int start=n==1 ? 0 : CONTEXT-n-3;
        CudaPrefillAttention a={};
        a.keys=g->keys; a.values=g->values; a.queries=g->queries; a.status=&g->cuda.status;
        a.heads=HEADS; a.group=Q/KV; a.dim=DIM; a.kv_width=KV;
        a.mode=SALT_TEXT_KV_PRIVATE_ABSOLUTE; a.capacity=CONTEXT;
        a.source=start; a.stride=start+n; a.scale=scale;
        a.new_keys=g->keys+start*KV; a.new_values=g->values+start*KV;
        a.scores=g->up; a.output=g->states;
        unsigned calls=0;
        assert(!cuda_prefill_tiles<4>(a,n,MAX_BATCH*F,s,&calls) && !fence(g,0));
        memset(g->attention,0xff,n*Q*sizeof(float));
        assert(!gl_bf::run(g,3,n,start,false,s) && !fence(g,0));
#ifdef GL_BF16_C99
        // Check every head at the first, interior and last query. The
        // comparison is with the linked C99 object, not a CUDA emulation.
        for (int r : {0,n/2,n-1}) for (int head=0;head<HEADS;head++) {
            int at=r*Q+head*DIM, off=head/16*DIM;
            float ref[DIM];
            gl_bf16_head(g->queries+at,g->keys+off,g->values+off,CONTEXT,start+r,scale,ref);
            for (int k=0;k<DIM;k++) if (memcmp(ref+k,g->attention+at+k,sizeof(float))) {
                fprintf(stderr,"C99 global n=%d row=%d head=%d d=%d: %a vs %a\n",
                        n,r,head,k,ref[k],g->attention[at+k]);
                abort();
            }
        }
#endif
        double norm=0, delta=0;
        for (int i=0;i<n*Q;i++) {
            double x=g->states[i], d=g->attention[i]-x;
            norm+=x*x; delta+=d*d;
        }
        printf("BF16 global rows=%d rel_l2=%.7g\n",n,sqrt(delta/norm));
        assert(norm>0 && delta<0.0001*norm);
        // A live device position and different grouping must agree exactly.
        for (int r=0;r<n;r+=DF_ROWS) {
            int b=min(n-r,(int)DF_ROWS);
            g->position=start+r;
#ifdef GL_BF_SPLIT
            gl_bf::attention<8,32,false,2,true><<<dim3(2,gl_bf::MaxParts),256,0,s>>>(
                g->queries+r*Q,view.keys,view.values,gl_long(g)->scores,&g->position,0,b,scale,&g->cuda.status,g,0);
            gl_bf::merge<<<b*HEADS,DIM,0,s>>>(gl_long(g)->scores,g->states+r*Q,&g->position,0,
                gl_bf::MaxParts,&g->cuda.status);
#else
            gl_bf::attention<8,32,false,2><<<2,256,0,s>>>(g->queries+r*Q,view.keys,view.values,
                g->states+r*Q,&g->position,0,b,scale,&g->cuda.status);
#endif
            assert(!fence(g,0));
        }
        assert(!memcmp(g->states,g->attention,n*Q*sizeof(float)));
    }
#ifdef GL_BF_SPLIT
    // Repeat a nonuniform compact period to exercise the overflow backing,
    // panel tails and the final position without a second state allocation.
    for (int row=CONTEXT;row<GL_POSITIONS;row+=CONTEXT) {
        for (int side=0;side<2;side++)
            memcpy(gl_long(g)->history[side][0]+(row-CONTEXT)*(KV/32),
                   g->cached[side].global[0],sizeof g->cached[side].global[0]);
        memcpy(view.keys+row*KV,view.keys,CONTEXT*KV*sizeof(uint16_t));
        memcpy(view.values+row*KV,view.values,CONTEXT*KV*sizeof(uint16_t));
    }
    for (int end : {2048,2051,4099,524288,1048576}) {
        g->position=end-DF_ROWS;
        assert(!gl_bf::run(g,3,DF_ROWS,g->position,false,s) && !fence(g,0));
        memcpy(g->states,g->attention,DF_ROWS*Q*sizeof(float));
        // Poison the expanded view and every partial. Decode must not use
        // old view contents, even on either side of the 4096 boundary.
        uint16_t saved=view.keys[0]; view.keys[0]=0xffffu;
        memset(gl_long(g)->scores,0xff,DF_ROWS*gl_bf::MaxParts*gl_bf::PartStride*sizeof(float));
        assert(!gl_bf::run(g,3,DF_ROWS,-1,false,s) && !fence(g,1));
        assert(!memcmp(g->states,g->attention,DF_ROWS*Q*sizeof(float)));
        view.keys[0]=saved;
        int at=DF_ROWS*Q-DIM;
        float ref[DIM];
        gl_bf16_head(g->queries+at,g->keys+DIM,g->values+DIM,CONTEXT,end-1,scale,ref);
        assert(!memcmp(ref,g->attention+at,sizeof ref));
        printf("PASS packed history end=%d splits=%d C99 final head + all X8 vs expanded\n",
               end,(end+GL_BF_PART-1)/GL_BF_PART);
    }
#endif
    // Fill both KV groups to the actual maximum. Identical keys give a
    // known mean, including the last partial query block and the last key.
    for (int i=0;i<GL_POSITIONS*KV;i++) {
        view.keys[i]=0; view.values[i]=test_bf(i%KV<DIM ? .25f : -.5f);
    }
    assert(!gl_bf::run(g,3,9,GL_POSITIONS-9,false,s) && !fence(g,0));
    for (int j=0;j<9*Q;j++) assert(g->attention[j]==(j%Q<Q/2 ? .25f : -.5f));
    puts("PASS BF16 GQA: ordered tolerance, causal width identity, final position");
}
#else
/* Paired launches use the same pre-existing KV, query and score seats.
 * Keep the component timer out of the serving translation unit. */
static void test_absolute_rows(Glimmer *g) {
    auto s=stream_of(g);
    CudaPrefillAttention a={};
    float *k=gl_long(g)->view.global.keys, *v=gl_long(g)->view.global.values;
    a.keys=k; a.values=v; a.queries=g->queries; a.status=&g->cuda.status;
    a.heads=HEADS; a.group=Q/KV; a.dim=DIM; a.kv_width=KV;
    a.mode=SALT_TEXT_KV_PRIVATE_ABSOLUTE; a.capacity=GL_POSITIONS;
    a.scale=1.f/salt_sqrtf(float(DIM)); a.scores=(float *)gl_long(g)->scores;
    size_t room=sizeof gl_long(g)->scores/sizeof(float);
    for (int i=0;i<GL_POSITIONS*KV;i++) {
        k[i]=float(int((i*113u+i/31)%89)-44)*.013f;
        v[i]=float(int((i*73u+i/41)%107)-53)*.034f;
    }
    for (int i=0;i<MAX_BATCH*Q;i++) g->queries[i]=float((i*83+i/11)%67-33)*.041f;
    cudaEvent_t t[4]; for (auto &e:t) assert(cudaEventCreate(&e)==cudaSuccess);
    struct Case { unsigned end, rows; };
    // Keep the previous serving dispatch as a same-binary physical control.
    auto previous = [&](CudaPrefillAttention a,unsigned rows,size_t workspace,uint32_t *launches) {
        constexpr unsigned Panel=16;
        static_assert(MAX_BATCH*F >= Panel*HEADS*(1+(GL_POSITIONS+127)/128),
                      "PREFILL denominator and tile peak seats");
        if (a.stride<=MAX_BATCH)
            return cuda_prefill_absolute_rows<4>(a,rows,workspace,s,launches);
        // FFN gate storage is idle until the attention residual retires.
        if (a.stride<=CONTEXT)
            return cuda_prefill_grouped<Q/KV,Panel,true>(a,rows,workspace,s,launches);
        // Control: same score alignment, exponential producers and paired
        // AV fragments; only the QK input staging changes.
        if (workspace/a.stride<Panel*HEADS && workspace/a.stride>=24*(Q/KV))
            return cuda_prefill_grouped<Q/KV,24,true,64,12,true,true,true>(
                a,rows,workspace,s,launches,g->mlp,MAX_BATCH*F);
        if (workspace/a.stride<Panel*HEADS)
            return cuda_prefill_grouped<Q/KV,Panel,true,64>(a,rows,workspace,s,launches,
                                                           g->mlp,MAX_BATCH*F);
        if (a.stride<=65536 && workspace/a.stride>=24*HEADS)
            return cuda_prefill_grouped<Q/KV,24,true>(a,rows,workspace,s,launches,
                                                       g->mlp,MAX_BATCH*F);
        return cuda_prefill_grouped<Q/KV,Panel,true>(a,rows,workspace,s,launches,
                                                    g->mlp,MAX_BATCH*F);
    };
    for (auto c : {Case{1048576,8},Case{1048576,64},Case{127,8},Case{128,9},Case{129,16},
                   Case{511,511},Case{512,512},Case{513,9},Case{4096,512},Case{4097,1},
                   Case{4097,8},Case{4157,7},Case{8321,17},Case{12288,95},Case{16128,256},
                   Case{16384,512},Case{16896,512},Case{66307,137},Case{217088,512},
                   Case{262161,33},Case{479232,16},Case{524288,16},Case{524289,16},
                   Case{524312,24},Case{524313,23},Case{524314,26},Case{528384,32},
                   Case{65536,25},Case{65537,25},Case{699050,25},Case{699051,25},
                   Case{1048575,17}}) {
        a.stride=c.end; a.source=c.end-c.rows;
        a.new_keys=k+(size_t)a.source*KV; a.new_values=v+(size_t)a.source*KV;
        unsigned count=0; size_t bytes=c.rows*Q*sizeof(float);
        for (int pass=0;pass<7;pass++) {
            a.output=pass?g->attention:g->states;
            memset(a.output,pass?0x55:0xaa,bytes);
            if (pass>=5) memset(g->mlp,0xff,sizeof g->mlp);
            assert(cudaEventRecord(t[0],s)==cudaSuccess);
            size_t slots=c.end<=CONTEXT ? MAX_BATCH*F : room;
            // 3: matrix, 4: deferred division, 5: previous, 6: serving.
            CudaPrefillAttention live=a;
            if (c.end<=CONTEXT) live.scores=g->up;
            int rc=pass==6 ? global_prefill(g,live,c.rows,slots,s,&count) :
                   pass==5 ? previous(live,c.rows,slots,&count) :
                   pass>=3 ? cuda_prefill_grouped<Q/KV,16,true>(a,c.rows,slots,s,&count,
                                  pass==4 ? g->mlp : nullptr,16*HEADS) :
                   pass==2 ? cuda_prefill_grouped<Q/KV,16>(a,c.rows,slots,s,&count) :
                   pass==1 ? cuda_prefill_absolute_rows<4>(a,c.rows,room,s,&count) :
                          cuda_prefill_tiles<4>(a,c.rows,room,s,&count);
            cudaError_t result=cudaStreamSynchronize(s);
            if (rc || !count || result!=cudaSuccess || g->cuda.status || g->cuda.host_error) {
                fprintf(stderr,"attention end=%u rows=%u pass=%d rc=%d issued=%u CUDA=%s status=%d host=%d\n",
                        c.end,c.rows,pass,rc,count,cudaGetErrorString(result),g->cuda.status,g->cuda.host_error);
                abort();
            }
            assert(cudaEventRecord(t[1],s)==cudaSuccess && cudaEventSynchronize(t[1])==cudaSuccess);
            float ms=0; assert(cudaEventElapsedTime(&ms,t[0],t[1])==cudaSuccess);
            printf("ABS end=%u rows=%u new=%d launches=%u ms=%.4f\n",c.end,c.rows,pass,count,ms);
            fflush(stdout);
            if (pass) assert(!memcmp(g->states,g->attention,bytes));
        }
        // Deliberately force stripes smaller than the causal history. Check
        // ordering with an uneven tail and a bound just past a key stripe.
        if (c.end==8321 || c.end==262161) {
            size_t limited=(c.end==8321 ? 514u : 65538u)*16*(Q/KV);
            memset(g->attention,0x5a,bytes);
            assert((!cuda_prefill_grouped<Q/KV,16,true>(a,c.rows,limited,s,&count,g->mlp,MAX_BATCH*F)));
            assert(count>3 && !fence(g,0));
            assert(!memcmp(g->states,g->attention,bytes));
        }
        if (c.end>=217088) {
            unsigned n=8; a.first_task=0; a.output=g->attention;
            for (int pass=0;pass<2;pass++) {
                assert(cudaEventRecord(t[0],s)==cudaSuccess);
                if (pass) cuda_prefill_rows_qk<8,4><<<dim3((a.source+n+127)/128,8),128,0,s>>>(a,n);
                else cuda_prefill_qk<4><<<dim3((a.source+n+127)/128,64),128,0,s>>>(a);
                assert(cudaEventRecord(t[1],s)==cudaSuccess);
                if (pass) cuda_prefill_rows_prob<<<256,256,0,s>>>(a);
                else cuda_prefill_probabilities<<<256,256,0,s>>>(a,false);
                assert(cudaEventRecord(t[2],s)==cudaSuccess);
                if (pass) cuda_prefill_rows_av<8><<<dim3(4,32),256,0,s>>>(a,n);
                else cuda_prefill_av<4><<<dim3(1,64),128,0,s>>>(a);
                assert(cudaEventRecord(t[3],s)==cudaSuccess && !fence(g,0));
                float ms[3];for (int i=0;i<3;i++) assert(cudaEventElapsedTime(ms+i,t[i],t[i+1])==cudaSuccess);
                assert(!memcmp(g->states,g->attention,n*Q*sizeof(float)));
                printf("SPLIT source=%u rows=8 new=%d qk=%.4f prob=%.4f av=%.4f ms\n",a.source,pass,ms[0],ms[1],ms[2]);
            }
        }
        fflush(stdout);
    }
    // A real B512 tile including the final, shorter query panel. Alternate
    // launch order and compare all outputs, not just one KV group.
    for (unsigned end : {16128u,65536u,524800u,532480u,696320u,786432u,1048576u}) {
        constexpr unsigned n=MAX_BATCH;
        a.stride=end; a.source=end-n;
        a.new_keys=k+(size_t)a.source*KV; a.new_values=v+(size_t)a.source*KV;
        for (int rep=0;rep<2;rep++) {
            for (int step=0;step<2;step++) {
                bool candidate=step!=rep;
                a.output=candidate ? g->attention : g->states;
                memset(a.output,candidate ? 0x55 : 0xaa,n*Q*sizeof(float));
                unsigned issued=0;
                assert(cudaEventRecord(t[0],s)==cudaSuccess);
                int rc=candidate ? global_prefill(g,a,n,room,s,&issued)
                                 : previous(a,n,room,&issued);
                assert(!rc && issued && cudaEventRecord(t[1],s)==cudaSuccess && !fence(g,0));
                float ms=0; assert(cudaEventElapsedTime(&ms,t[0],t[1])==cudaSuccess);
                printf("BATCH end=%u rows=%u rep=%d candidate=%d launches=%u ms=%.4f\n",
                       end,n,rep,int(candidate),issued,ms);
                fflush(stdout);
            }
            assert(!memcmp(g->states,g->attention,n*Q*sizeof(float)));
        }
    }
    for (auto e:t) assert(cudaEventDestroy(e)==cudaSuccess);
    // Reproduce the low-address carry in the 1M x 8 value walk even when
    // ASLR would place V entirely within one 4 GiB region. At this point
    // the test owns the unused space between global V and the score plane.
    // Only the test relocates bytes; production never moves a KV plane.
    constexpr uintptr_t step=uintptr_t(1)<<32, low=0xfc65e158u;
    uintptr_t start=(uintptr_t)v;
    uintptr_t base=((start+step-1-low)&~(step-1))+low;
    size_t span=(size_t)KV*GL_POSITIONS*sizeof(float);
    assert(base>=start && base+span<=(uintptr_t)a.scores);
    assert((base>>32)!=((base+span-1)>>32));
    float *placed=(float *)base;
    memmove(placed,v,span);
    constexpr unsigned n=8;
    a.first_task=0; a.source=GL_POSITIONS-n; a.stride=GL_POSITIONS;
    a.values=placed;
    a.new_values=placed+(size_t)a.source*KV;
    a.new_keys=k+(size_t)a.source*KV;
    unsigned issued=0;
    a.output=g->states;
    assert(!cuda_prefill_absolute_rows<4>(a,n,room,s,&issued) && !fence(g,0));
    a.output=g->attention;
    for (int grouped=0;grouped<2;grouped++) {
        memset(a.output,0x55,n*Q*sizeof(float));
        int rc=grouped ? cuda_prefill_grouped<Q/KV,16>(a,n,room,s,&issued)
                       : global_prefill(g,a,n,room,s,&issued);
        cudaError_t result=cudaStreamSynchronize(s);
        if (rc || issued!=3 || result!=cudaSuccess || g->cuda.status || g->cuda.host_error) {
            fprintf(stderr,"4 GiB carry AV=%s rc=%d issued=%u CUDA=%s status=%d host=%d\n",
                    grouped ? "grouped" : "matrix",rc,issued,cudaGetErrorString(result),
                    g->cuda.status,g->cuda.host_error);
            abort();
        }
        assert(!memcmp(g->states,g->attention,n*Q*sizeof(float)));
    }
    // Exercise the paired loader across the same forced carry. The earlier
    // case at full capacity selects the narrower, single-row variant.
    a.source=524288; a.stride=a.source+24;
    a.new_keys=k+(size_t)a.source*KV;
    a.new_values=placed+(size_t)a.source*KV;
    a.output=g->states;
    assert(!previous(a,24,room,&issued) && !fence(g,0));
    a.output=g->attention;
    memset(a.output,0x55,24*Q*sizeof(float));
    assert(!global_prefill(g,a,24,room,s,&issued) && issued==6 && !fence(g,0));
    assert(!memcmp(g->states,g->attention,24*Q*sizeof(float)));
    puts("PASS CUDA paired AV across carry: both KV groups");
    // A tightly sized panel has no spare alignment words. The first
    // unused score word must not be written even with an unaligned base.
    size_t tight=(size_t)24*(Q/KV)*a.stride;
    a.scores[tight]=123.f;
    memset(a.output,0x55,24*Q*sizeof(float));
    assert(!global_prefill(g,a,24,tight,s,&issued) && issued==6 && !fence(g,0));
    assert(a.scores[tight]==123.f && !memcmp(g->states,g->attention,24*Q*sizeof(float)));
    puts("PASS CUDA exact fit: paired AV output and score guard");
    // Reuse the forced crossing as K. Offset by one float on the second
    // pass to check the original loader on a scalar-aligned source.
    a.values=k; a.new_values=k+(size_t)a.source*KV;
    for (unsigned shift=0;shift<2;shift++) {
        a.keys=placed+shift; a.new_keys=a.keys+(size_t)a.source*KV;
        a.output=g->states;
        assert(!previous(a,24,room,&issued) && !fence(g,0));
        a.output=g->attention;
        memset(a.output,0x55,24*Q*sizeof(float));
        assert(!global_prefill(g,a,24,room,s,&issued) && issued==6 && !fence(g,0));
        assert(!memcmp(g->states,g->attention,24*Q*sizeof(float)));
    }
    puts("PASS CUDA QK across carry: aligned and scalar views");
    puts("PASS CUDA 4 GiB address carry: ordered reference, matrix and grouped AV");
    puts("PASS absolute CUDA PREFILL vs original, ragged and multi-wave to last position, byte-identical");
}
#endif
static void test_image(Glimmer *g) {
    auto *v=&gl_long(g)->view.image;
    auto &im=g->vision;
    im.width=34; im.height=34; im.tokens=im.width*im.height/4;
    int n=im.tokens*4;
    size_t bytes=size_t(n)*VI_D*sizeof(float);
    for (int t=0;t<n;t++) for (int i=0;i<VI_DIM/2;i++) {
        v->cosine[t][i]=(t+i)%2?.8125f:.6875f;
        v->sine[t][i]=(t+i)%3?.53125f:-.375f;
    }
    for (int i=0;i<n*VI_D;i++) v->attention[i]=(i%101-50)*.019f;
    for (int layer : {0,3,49}) {
        im.completed=layer;
        for (int i=0;i<n*VI_D;i++) {
            v->queries[i]=(i%83-41)*.038f;
            v->gated[i]=(i%67-33)*.026f;
        }
        memcpy(v->norm,v->queries,bytes); memcpy(v->projected,v->gated,bytes);
        assert(!gl_image_test_fold(g));
        for (int w=0;w<g->workers;w++) assert(!g->errors[w]);
        memcpy(v->mlp,v->up,bytes); memset(v->up,0xa5,bytes);
        memcpy(v->queries,v->norm,bytes); memcpy(v->gated,v->projected,bytes);
        image_attention_run(g,n,1.f/salt_sqrtf(float(VI_DIM)));
        assert(!image_finish(g) && !memcmp(v->mlp,v->up,bytes));
    }
    for (int i=0;i<17*VI_INPUT;i++) v->up[i]=(i%51-25)*.031f;
    for (int i=0;i<19*VI_INPUT;i++) g->phase.image.weight[i]=(i%2?0xbc00:0x3d00)+i%521;
    for (int t=0;t<17;t++) salt_bf16_matvec(g->phase.image.weight,19,VI_INPUT,
                                              v->up+t*VI_INPUT,nullptr,v->norm+t*19);
    assert(!gl_cuda_image_bf16(g,v->up,v->projected,17,19,VI_INPUT,0));
    assert(!memcmp(v->norm,v->projected,17*19*sizeof(float)));
    im.width=im.height=im.tokens=im.completed=0;
    puts("PASS CUDA image: BF16 patch and 34x34 window edges, global, final attention vs CPU bytes");
}
#endif
#ifdef GL_CUDA_PREFILL_PROJECTIONS
// Exercise mm() on the real projection dimensions. Check both ends of
// each matrix against the portable fold and guard the destination offset.
static void test_prefill_projections(Glimmer *g) {
    auto s=stream_of(g);
    for (int outputs : {int(Q),int(KV),int(H)}) {
        int cols=outputs==H ? Q : H;
        size_t n=(size_t)outputs*cols;
        assert(GL_PACKED(n)<=g->bank_bytes);
        auto w=g->bank;
        auto sc=(uint16_t *)(w+n/2),off=sc+n/256;
        Matrix m={}; m.rows=outputs; m.cols=cols; m.v=(uint32_t *)w; m.s=sc; m.b=off;
        for (size_t i=0;i<n/2;i++) w[i]=(i*71+i/17)&255;
        for (size_t i=0;i<n/256;i++) { sc[i]=0x1b00+i%199; off[i]=0xc200+i%197; }
        for (int i=0;i<MAX_BATCH*cols;i++) g->mlp[i]=((i*17)%157-78)/13.f;
        for (int batch : {64,128,155,192,256,512}) {
            for (int t=0;t<batch;t++)
                assert(!salt_dynamic_i8(g->mlp+t*cols,cols,g->codes+t*cols,g->sums+t*(cols/256),g->scales+t));
            for (int start : {0,outputs-128})
                salt_fractional_i8_rows(w,sc,off,g->codes,g->sums,g->scales,outputs,cols,batch,start,start+128,g->states);
            float *y=outputs==KV ? g->keys+(RING-batch)*KV : g->up+outputs;
            size_t count=(size_t)batch*outputs;
            y[-1]=y[count]=-123.f;
            memset(y,0xa5,count*sizeof(float));
            pack_rows<<<batch,256,0,s>>>(g,g->mlp,cols);
            assert(!mm(g,m,g->mlp,y,batch) && !fence(g,0));
            assert(y[-1]==-123.f && y[count]==-123.f);
            for (int t=0;t<batch;t++) for (int start : {0,outputs-128}) {
                int at=t*outputs+start;
                assert(!memcmp(g->states+at,y+at,128*sizeof(float)));
            }
            printf("PASS attention projection vs C99: M%d K%d B%d\n",outputs,cols,batch);
        }
    }
}
#endif

extern "C" void test_graph_operators(Glimmer *g) {
#ifdef GL_LONG_CUDA
    test_image(g);
    test_absolute_rows(g);
#endif
    auto s = stream_of(g);
#ifdef GL_INT4
#ifdef GL_CUDA_PREFILL_PROJECTIONS
    test_prefill_projections(g);
#endif
    /* The c02 CPU is the arithmetic oracle, not the mixed device launcher. */
    const int widths[] = {1,2,3,4,5,6,7,8,17,95,155,512};
    for (int cols : {int(H),int(F)}) {
        Matrix m = {};
        m.rows=64; m.cols=cols;
        size_t n=(size_t)cols*m.rows;
        uint16_t *sc=(uint16_t *)(g->bank+n/2), *off=sc+n/256;
        m.v=(uint32_t *)g->bank; m.s=sc; m.b=off;
        for (size_t i=0;i<n/2;i++) g->bank[i]=(i*73+i/19)&255;
        for (size_t i=0;i<n/256;i++) { sc[i]=0x21b1+i%129; off[i]=0xc701+i%47; }
        for (int i=0;i<MAX_BATCH*cols;i++) g->mlp[i]=((i*13)%111-55)/23.f;
        for (int rows : widths) {
            for (int t=0;t<rows;t++)
                assert(!salt_dynamic_i8(g->mlp+t*cols,cols,g->codes+t*cols,g->sums+t*(cols/256),g->scales+t));
            salt_fractional_i8_rows(g->bank,sc,off,g->codes,g->sums,g->scales,64,cols,rows,0,64,g->states);
            memset(g->codes,0,(size_t)rows*cols);
            pack_rows<<<rows,256,0,s>>>(g,g->mlp,cols);
            g->position=RING+7;
            assert(!mm(g,m,g->mlp,g->up,rows,RING) && !fence(g,0));
            assert(!memcmp(g->states,g->up+7*64,(size_t)rows*64*sizeof(float)));
#ifdef GL_CUDA_FFN_DP4A
            if (rows>=3 && rows<=8) {
                GlProjection p={};
                assert(!gl_projection(g,&m,g->mlp,g->projected,rows,0,&p));
                memset(g->projected,0xa5,(size_t)rows*64*sizeof(float));
                assert(!salt_dp4a::narrow(s,g->bank,(unsigned char *)g,p) && !fence(g,0));
                assert(!memcmp(g->states,g->projected,(size_t)rows*64*sizeof(float)));
                printf("PASS FFN DP4A vs C99: X%d K%d\n",rows,cols);
            }
#endif
#ifdef GL_CUDA_FFN_PAIR
            if (rows==8 && cols==H) {
                // Two distinct packed tensors with different scales and offsets.
                Matrix u=m;
                auto w=(uint8_t *)(off+n/256);
                auto us=(uint16_t *)(w+n/2), ub=us+n/256;
                u.v=(uint32_t *)w; u.s=us; u.b=ub;
                for (size_t j=0;j<n/2;j++) w[j]=(j*53+j/13)&255;
                for (size_t j=0;j<n/256;j++) { us[j]=0x1c20+j%151; ub[j]=0xc501+j%51; }
                salt_fractional_i8_rows(w,us,ub,g->codes,g->sums,g->scales,64,H,8,0,64,g->up);
                for (int j=0;j<8*64;j++) {
                    float x=g->states[j];
                    g->states[j]=(x/(1.f+salt_expf(-x)))*g->up[j];
                }
                GlProjection a={},b={};
                assert(!gl_projection(g,&m,g->mlp,g->projected,8,0,&a));
                assert(!gl_projection(g,&u,g->mlp,g->up,8,0,&b));
                assert(!salt_i8_pair::run(s,g->bank,(unsigned char *)g,a,b,GlSilu{}) && !fence(g,0));
                assert(!memcmp(g->states,g->projected,8*64*sizeof(float)));
                puts("PASS fused X8 gate/up/SiLU vs C99");
            }
#endif
#ifdef GL_CUDA_FFN_STAGES
            if (rows==512) {
                GlProjection p={};
                assert(!gl_projection(g,&m,g->mlp,g->up,rows,0,&p));
                auto work=(unsigned char *)g;
                assert(salt_i8_wide::eligible(g->bank,work,p));
                memset(g->up,0xa5,(size_t)rows*64*sizeof(float));
                assert(!salt_i8_wide::run(s,g->bank,work,p) && !fence(g,0));
                assert(!memcmp(g->states,g->up,(size_t)rows*64*sizeof(float)));
                printf("PASS staged W4A8 vs C99: B512 K%d\n",cols);
#ifdef GL_CUDA_FFN_TILE128
                // Use the same input and ordered oracle on a full 128-output
                // tile. B192 is an incomplete large tile owned by panel<64>.
                Matrix wide=m;
                wide.rows=128;
                uint16_t *s128=(uint16_t *)(g->bank+n), *b128=s128+2*n/256;
                wide.s=s128; wide.b=b128;
                for (size_t j=n/2;j<n;j++) g->bank[j]=(j*91+j/5)&255;
                for (size_t j=0;j<2*n/256;j++) { s128[j]=0x21b1+j%129; b128[j]=0xc701+j%47; }
                salt_fractional_i8_rows(g->bank,s128,b128,g->codes,g->sums,g->scales,128,cols,rows,0,128,g->states);
                for (int batch : {128,192,256,512}) {
                    assert(!gl_projection(g,&wide,g->mlp,g->up,batch,0,&p));
                    assert(salt_i8_wide::eligible(g->bank,work,p));
                    memset(g->up,0xa5,(size_t)batch*128*sizeof(float));
                    assert(!salt_i8_wide::run<true>(s,g->bank,work,p) && !fence(g,0));
                    assert(!memcmp(g->states,g->up,(size_t)batch*128*sizeof(float)));
                    printf("PASS tile128 selector vs C99: B%d K%d\n",batch,cols);
                }
#endif
            }
#endif
        }
    }
    for (int cols : {int(H),int(F),int(DF_INPUT)}) {
        const size_t n=(size_t)64*cols;
        auto w=g->bank;
        auto sc=(uint16_t *)(w+n/2), off=sc+n/256;
        for (size_t i=0;i<n/2;i++) w[i]=(i*73+i/19)&255;
        for (size_t i=0;i<n/256;i++) { sc[i]=0x21b1+i%129; off[i]=0xc701+i%47; }
        for (int i=0;i<17*cols;i++) g->mlp[i]=((i*13)%111-55)/23.f;
        Matrix m={}; m.rows=64; m.cols=cols; m.v=(uint32_t *)w; m.s=sc; m.b=off;
        for (int rows : {1,3,7,8,17}) {
            salt_packed_a16_rows(SALT_TENSOR_ENCODING_FRACTIONAL_Q4,w,sc,off,nullptr,
                                 g->mlp,64,cols,rows,0,64,g->states);
            g->assisted=0;
            GlProjection p={};
            assert(!gl_projection(g,&m,g->mlp,g->up,rows,1,&p));
            p.a16=SALT_TENSOR_ENCODING_FRACTIONAL_Q4;
            p.input=offsetof(Glimmer,mlp);
            assert(!salt_fractional_cuda<true>(s,w,(unsigned char *)g,p) && !fence(g,0));
            assert(!memcmp(g->states,g->up,(size_t)rows*64*sizeof(float)));
        }
    }
    puts("PASS W4A16 shared activation panel vs CPU: 6656/19968/33280");
    for (int i=0;i<DF_ROWS*KV;i++) g->keys[i]=((i*19)%79-38)/37.f;
    SaltFractionalBlock32 blocks[DF_ROWS*KV/32];
    for (int i=0;i<DF_ROWS*KV/32;i++) assert(!salt_fractional_store32(g->keys+i*32,blocks+i));
#ifdef GL_BF16_ATTENTION
    auto &view=gl_long(g)->view.global;
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,0,DF_ROWS);
    assert(!fence(g,0) && !memcmp(blocks,g->cached[0].global[0],sizeof blocks));
    float rounded[32]; salt_fractional_load32(blocks,rounded);
    for (int i=0;i<32;i++) assert(view.keys[i]==test_bf(rounded[i]));
    view.keys[0]=0xffffu;
    for (int i=0;i<KV;i++) g->keys[i]=g->values[i]=.25f;
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,DF_ROWS,1,true);
    assert(!fence(g,0) && view.keys[0]==0xffffu);
    float fresh[32];
    salt_fractional_load32(&g->cached[0].global[0][DF_ROWS*(KV/32)],fresh);
    assert(view.keys[DF_ROWS*KV]==test_bf(fresh[0]));
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,DF_ROWS,1,false);
    assert(!fence(g,0) && view.keys[0]==test_bf(rounded[0]));
    puts("PASS BF16 compact KV round trip and same-layer prefix lifetime");
#else
#ifdef GL_LONG_CUDA
    memcpy(gl_long(g)->view.global.keys,g->keys,DF_ROWS*KV*sizeof(float));
#endif
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,0,DF_ROWS);
    assert(!fence(g,0) && !memcmp(blocks,g->cached[0].global[0],sizeof blocks));
    // Poison the expanded prefix: a later tile must leave it untouched,
    // and the first tile of a fresh visit must restore it from compact KV.
#ifdef GL_LONG_CUDA
    float *expanded=gl_long(g)->view.global.keys;
#else
    float *expanded=g->keys;
#endif
    float expected[32];
    memcpy(expected,expanded,sizeof expected);
    expanded[0]=123.f;
    for (int i=0;i<KV;i++) expanded[DF_ROWS*KV+i]=g->values[DF_ROWS*KV+i]=.25f;
    SaltFractionalBlock32 fresh;
    float rounded[32];
    assert(!salt_fractional_store32(expanded+DF_ROWS*KV,&fresh));
    salt_fractional_load32(&fresh,rounded);
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,DF_ROWS,1,true);
    assert(!fence(g,0));
    assert(expanded[0]==123.f);
    assert(!memcmp(&fresh,&g->cached[0].global[0][DF_ROWS*(KV/32)],sizeof fresh));
    assert(!memcmp(expanded+DF_ROWS*KV,rounded,sizeof rounded));
    stage_cached<false><<<dim3(8,2),128,0,s>>>(g,3,DF_ROWS,1,false);
    assert(!fence(g,0) && !memcmp(expanded,expected,sizeof expected));
    puts("PASS INT4 graph: CPU vs packed input and circular output B1..8/17/95/155/512, global KV bytes and prefix lifetime");
#endif
#else
    /* Compare both real FFN orientations to the existing canonical X8
     * realization, without allocating a second bank or another context. */
    size_t n = (size_t)H*F;
    assert(n/16*9 <= g->bank_bytes);
    auto v = (uint32_t *)g->bank;
    auto sc = (uint16_t *)(v+n/8);
    auto bias = sc+n/64;
    for (size_t i=0; i<n/8; i++) v[i] = (uint32_t)i*0x14321b71u;
    for (size_t i=0; i<n/64; i++) { sc[i] = 0x3b85u+i%33; bias[i] = 0xbd81u+i%21; }
    for (int i=0; i<MAX_BATCH*F; i++) g->mlp[i] = ((i*13)%111-55)/23.f;
    const int widths[] = {1,2,3,4,5,6,7,8,95,155,512};
    for (int side=0; side<2; side++) {
        Matrix m = {};
        m.rows = side ? H : F; m.cols = side ? F : H;
        m.v = v; m.s = sc; m.b = bias;
        for (int rows : widths) {
            size_t bytes = (size_t)rows*m.rows*sizeof(float);
            memset(g->states,0xa5,bytes);
            memset(g->up,0x5a,bytes);
            assert(!gl_projection(g,&m,g->mlp,g->states,rows,0,g->device.job));
            assert(!gl_device_run(&g->device,1));
            assert(!mm(g,m,g->mlp,g->up,rows) && !fence(g,0));
            assert(!memcmp(g->states,g->up,bytes));
            /* The same canonical offsets and work view must also work with
             * both of the existing text-program projection policies. */
            if (rows == 1 || rows == 8 || rows == 95) {
                GlProjection p = g->device.job[0];
                for (const auto &policy : {salt_cuda_q4::warp, salt_cuda_q4::six}) {
                    memset(g->states,0xa5,bytes);
                    assert(!salt_cuda_q4::project_view(policy,s,g->bank,p.values,p.scales,
                        p.biases,(unsigned char *)g,g->work_bytes,p.input,p.output,
                        p.rows,p.cols,p.batch));
                    assert(!fence(g,0) && !memcmp(g->states,g->up,bytes));
                }
            }
#if defined(GL_FFN_PANEL2) || defined(GL_FFN_DOWN)
            if ((rows==1 || rows==6 || rows==8 || rows>=95)) {
                cudaEvent_t a,b;
                assert(cudaEventCreate(&a)==cudaSuccess && cudaEventCreate(&b)==cudaSuccess);
                GlProjection p = g->device.job[0];
                for (int r=0; r<6; r++) {
                    int candidate = (r^(r>>1))&1;
                    assert(cudaEventRecord(a,s)==cudaSuccess);
                    for (int q=0; q<3; q++) {
                        if (candidate) assert(!mm(g,m,g->mlp,g->up,rows));
                        else if (rows>=16) project_panel<4><<<dim3((p.rows+31)/32,(rows+15)/16),256,0,s>>>(g->bank,(unsigned char *)g,p);
                        else if (rows==1) project<1><<<(p.rows+7)/8,256,0,s>>>(g->bank,(unsigned char *)g,p);
                        else project<8><<<(p.rows+7)/8,256,0,s>>>(g->bank,(unsigned char *)g,p);
                    }
                    assert(cudaEventRecord(b,s)==cudaSuccess && cudaEventSynchronize(b)==cudaSuccess);
                    float elapsed;
                    assert(cudaEventElapsedTime(&elapsed,a,b)==cudaSuccess);
                    printf("FFN_AB rows=%d R=%d C=%d candidate=%d us=%.3f\n",rows,m.rows,m.cols,candidate,elapsed*1000/3);
                }
                assert(cudaEventDestroy(a)==cudaSuccess && cudaEventDestroy(b)==cudaSuccess);
            }
#endif
        }
    }
#endif
    /* Same causal interval after ring wrap, including non-uniform scores. */
    g->cuda.scale = 1.f/salt_sqrtf(float(DIM));
    g->position = g->start = RING+3;
    g->batch = DF_ROWS;
    g->layer = 0;
    auto &l = g->layers[0];
    l.capacity = RING; l.base = 0;
    for (int r=0; r<DF_ROWS; r++) for (int j=0; j<DIM/2; j++) {
        g->sine[g->start+r][j] = 0.6f; g->cosine[g->start+r][j] = 0.8f;
    }
    for (int i=0; i<RING*KV; i++) {
        g->keys[i] = (i%47-23)*0.0003f; g->values[i] = (i%59-29)*0.012f;
    }
    for (int i=0; i<DF_ROWS*Q; i++) {
        g->queries[i] = (i%37-18)*0.029f; g->gated[i] = (i%19-9)*0.052f;
    }
    size_t nb = DF_ROWS*Q*sizeof(float);
    memcpy(g->states,g->queries,nb);
    SaltTextTokenCell cell = {};
    cell.kind = SALT_TEXT_TOKEN_ATTENTION;
    assert(!gl_operation(g,&cell));
    memcpy(g->phase.branches,g->attention,nb);
    memcpy(g->queries,g->states,nb);
    transform_heads<<<DF_ROWS*HEADS,DIM,0,s>>>(g,g->queries,HEADS,-1,RING,nullptr,true,true,false);
#ifdef GL_BF16_ATTENTION
    for (int i=0;i<RING*KV;i++) {
        g->cached[0].local[0][i]=test_bf(g->keys[i]);
        g->cached[1].local[0][i]=test_bf(g->values[i]);
    }
    assert(!encode(g,cell,DF_ROWS,0,true) && !fence(g,1));
    double delta=0, norm=0;
    for (int i=0;i<DF_ROWS*Q;i++) {
        double x=g->phase.branches[i], d=x-g->attention[i];
        delta+=d*d; norm+=x*x;
    }
    printf("BF16 wrapped local rel_l2=%.7g\n",sqrt(delta/norm));
    assert(norm>0 && delta<0.0004*norm);
#ifdef GL_BF16_C99
    assert(!memcmp(g->phase.branches,g->attention,nb));
    puts("PASS BF16 C99 oracle: global and wrapped local vs CUDA bytes");
#endif
    memcpy(g->states,g->attention,nb);
    assert(!encode(g,cell,DF_ROWS,g->start,false) && !fence(g,0));
    assert(!memcmp(g->states,g->attention,nb));
#else
    assert(!encode(g,cell,DF_ROWS,0,true) && !fence(g,1));
    assert(!memcmp(g->phase.branches,g->attention,nb));
    assert(!encode(g,cell,DF_ROWS,g->start,false) && !fence(g,0));
    assert(!memcmp(g->phase.branches,g->attention,nb));
#endif
    for (int i=0; i<H; i++) l.gain[1][i] = 0.7f+(i%11)*0.04f;
    for (int i=0; i<H*DF_ROWS; i++) {
        g->states[i] = (i%23-11)*0.81f; g->projected[i] = (i%31-15)*0.37f;
    }
    cell.kind = SALT_TEXT_TOKEN_ATTENTION_RESIDUAL;
    assert(!gl_operation(g,&cell));
    memcpy(g->up,g->phase.branches,DF_ROWS*H*sizeof(float));
    assert(!encode(g,cell,DF_ROWS,0,true) && !fence(g,1));
    assert(!memcmp(g->up,g->phase.branches,DF_ROWS*H*sizeof(float)));
#ifdef GL_BF16_ATTENTION
    puts("PASS BF16 wrapped X8 vs PREFILL, ordered residual norm byte-identical");
#else
    puts("PASS graph: wrapped X8 and tiled attention, residual norm byte-identical");
#endif
}
