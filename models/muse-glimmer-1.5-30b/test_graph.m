/* Component-only link. Exercise the production kernels on the same work
 * allocation; no second model, graph, or device KV copy. */
#include "projection_metal.m"
#include "salt/bitmath.h"
#include <assert.h>
#include <stdio.h>
#include <math.h>

static void same(const char *name, const void *a, const void *b, size_t n) {
    if (!memcmp(a,b,n)) return;
    const unsigned char *x=a, *y=b;
    size_t i=0;
    while (i<n && x[i]==y[i]) i++;
    fprintf(stderr,"Metal %s mismatch byte %zu: %u vs %u\n",name,i,x[i],y[i]);
    abort();
}

#if defined(GL_METAL_TREE_WIDE) || defined(GL_METAL_KV_TILE) || defined(GL_METAL_FFN_SG2) || defined(GL_METAL_K32)
static void check_target_projections(Glimmer *g) {
#if defined(GL_METAL_KV_TILE) || defined(GL_METAL_FFN_SG2) || defined(GL_METAL_K32)
    const int n=DF_ROWS;
#else
    const int n=DF_NODES;
#endif
    const int shapes[][2]={{F,H},{H,F},{Q,H},{H,Q},{KV,H}};
    g->verifying=1;
    for (size_t i=0; i<sizeof shapes/sizeof *shapes; i++) {
        int rows=shapes[i][0], cols=shapes[i][1];
        size_t count=(size_t)rows*cols;
        assert(GL_PACKED(count)<=g->bank_bytes);
        uint8_t *w=g->bank;
        uint16_t *s=(uint16_t *)(w+count/2), *b=s+count/256;
        for (size_t k=0;k<count/2;k++) w[k]=(uint8_t)(k*43+k/19+k/311);
        for (size_t k=0;k<count/256;k++) {
            s[k]=(uint16_t)(0x1403+k%553);
            b[k]=(uint16_t)(0xc781+k%113);
        }
        Matrix m={.rows=rows,.cols=cols,.v=(uint32_t *)w,.s=s,.b=b};
        for (int k=0;k<n*cols;k++) g->mlp[k]=((k*17+k/53)%257-128)/51.f;
        for (int t=0;t<n;t++)
            assert(!salt_dynamic_i8(g->mlp+t*cols,cols,g->codes+t*cols,
                                    g->sums+t*(cols/256),g->scales+t));
        salt_fractional_i8_rows(w,s,b,g->codes,g->sums,g->scales,rows,cols,n,0,rows,g->states);
        memset(g->up,0xff,(n+1)*rows*sizeof(float));
        assert(!mg_begin(g) && !mg_pack(g,g->mlp,n,cols));
        assert(!mg_mm(g,&m,g->mlp,g->up,n,0) && !mg_finish(g,0,0));
        same("target projection vs C99",g->states,g->up,n*rows*sizeof(float));
        for (int j=0;j<rows;j++) assert(isnan(g->up[n*rows+j]));
#if defined(GL_METAL_KV_TILE) || defined(GL_METAL_FFN_SG2) || defined(GL_METAL_K32)
        // Reuse the packed activation. One projection, no bank acquisition.
        for (int rep=0;rep<6;rep++) {
            assert(!mg_begin(g) && !mg_mm(g,&m,g->mlp,g->up,n,0));
            id<MTLCommandBuffer> cb=[(id<MTLCommandBuffer>)g->metal.command retain];
            assert(!mg_finish(g,0,0));
            printf("Metal X8 projection R=%d C=%d rep=%d GPU_ms=%.6f\n",
                   rows,cols,rep,1000.0*(cb.GPUEndTime-cb.GPUStartTime));
            [cb release];
            same("X8 projection vs C99",g->states,g->up,n*rows*sizeof(float));
        }
#endif
#ifdef GL_METAL_K32
        // Compare the same packed operands for the wide pipeline. Use the
        // larger state plane for device output plus one untouched guard row.
        g->verifying=0;
        assert((size_t)(MAX_BATCH+1)*rows<=sizeof g->states/sizeof(float));
        for (int k=0;k<MAX_BATCH*cols;k++) g->mlp[k]=((k*17+k/53)%257-128)/51.f;
        for (int t=0;t<MAX_BATCH;t++)
            assert(!salt_dynamic_i8(g->mlp+t*cols,cols,g->codes+t*cols,
                                    g->sums+t*(cols/256),g->scales+t));
        salt_fractional_i8_rows(w,s,b,g->codes,g->sums,g->scales,rows,cols,MAX_BATCH,0,rows,g->up);
        memset(g->states,0xff,(MAX_BATCH+1)*rows*sizeof(float));
        assert(!mg_begin(g) && !mg_pack(g,g->mlp,MAX_BATCH,cols));
        assert(!mg_mm(g,&m,g->mlp,g->states,MAX_BATCH,0) && !mg_finish(g,0,0));
        same("B512 projection vs C99",g->up,g->states,MAX_BATCH*rows*sizeof(float));
        for (int j=0;j<rows;j++) assert(isnan(g->states[MAX_BATCH*rows+j]));
        g->verifying=1;
#endif
    }
#ifdef GL_METAL_K32
    puts("PASS Metal B512 projections vs C99: five full matrix shapes, output guard intact");
#endif
    g->verifying=0;
#if defined(GL_METAL_KV_TILE) || defined(GL_METAL_FFN_SG2) || defined(GL_METAL_K32)
    puts("PASS Metal X8 projections vs C99: five full matrix shapes, output guard intact");
#else
    puts("PASS Metal Tree11 projections vs C99: five full matrix shapes, output guard intact");
#endif
}
#endif

#ifdef GL_METAL_TOP16
static void check_shortlist(Glimmer *g) {
    enum { N=DF_ROWS-1, SPAN=(VOCAB+255)/256 };
    int ref[N][DF_TOP];
    int *out=(int *)g->projected;
    for (int t=0;t<N;t++) {
        float *x=g->up+t*VOCAB;
        for (int i=0;i<VOCAB;i++) {
            switch (t) {
            case 0: x[i]=(i&1) ? -0.f : 0.f; break;
            case 1: x[i]=(float)i; break; // winners all in short last span
            case 2: x[i]=(float)-i; break;
            case 3: x[i]=(float)((i*71+i/13)%59-29); break;
            case 4: x[i]=i%SPAN==SPAN-1 || i%SPAN==0 ? 1.f : -1.f; break;
            case 5: x[i]=i%256==91 ? (float)i : -1.f; break;
            default: x[i]=(float)((i*937+i/73)%200003-100001)/71.f; break;
            }
            int *ids=ref[t];
            if (i>=DF_TOP && x[i]<=x[ids[DF_TOP-1]]) continue;
            int k=i<DF_TOP ? i : DF_TOP-1;
            while (k && x[i]>x[ids[k-1]]) { ids[k]=ids[k-1]; k--; }
            ids[k]=i;
        }
    }
    for (int n=1;n<=N;n++) {
        for (int rep=0;rep<(n==N ? 7 : 1);rep++) for (int order=0;order<2;order++) {
            int candidate=order^(rep&1);
            memset(out,0xff,sizeof ref+sizeof(int));
            MgArgs p={.x=mg_off(g,g->up),.y=mg_off(g,out),.n=DF_TOP};
            assert(!mg_begin(g));
            if (candidate) assert(!mg_pick(g,g->up,out,n,DF_TOP));
            else assert(!mg_grid(g,mg_args(g,MG_PICK,p),n,1,256));
            id<MTLCommandBuffer> cmd=[(id<MTLCommandBuffer>)g->metal.command retain];
            assert(!mg_finish(g,2,0));
            same("DFlash shortlist vs C99",ref,out,(size_t)n*sizeof ref[0]);
            assert(out[n*DF_TOP]==-1);
            if (n==N) printf("Metal shortlist rows=%d one_scan=%d rep=%d GPU_ms=%.6f\n",
                             n,candidate,rep,1000.0*(cmd.GPUEndTime-cmd.GPUStartTime));
            [cmd release];
        }
    }
    const float bad[]={NAN,INFINITY,-INFINITY};
    for (int i=0;i<3;i++) {
        g->up[VOCAB-1]=bad[i];
        assert(!mg_begin(g) && !mg_pick(g,g->up,out,1,DF_TOP));
        assert(mg_finish(g,2,0)!=0 && g->metal.status==1);
        g->metal.status=0;
    }
    puts("PASS Metal DFlash top-16: 1-7 rows vs original and C99, ties, tail, nonfinite");
}
#endif

static void check_pack(Glimmer *g) {
    const int widths[]={Q,H,F};
    for (unsigned i=0;i<sizeof widths/sizeof widths[0];i++) {
        int c=widths[i];
        for (int k=0;k<17*c;k++) g->mlp[k]=((k*937)%10001-5000)/391.f;
        memset(g->mlp,0,2*c*sizeof(float));
        g->mlp[0]=127.f; g->mlp[1]=0.5f; g->mlp[2]=-1.5f; g->mlp[3]=2.5f;
        assert(!mg_begin(g) && !mg_pack(g,g->mlp,17,c) && !mg_finish(g,0,0));
        for (int t=0;t<17;t++) {
            int8_t codes[F]; int32_t sums[F/256]; float scale;
            assert(!salt_dynamic_i8(g->mlp+t*c,c,codes,sums,&scale));
            same("scale",&scale,&g->scales[t],sizeof scale);
            same("activation",codes,g->codes+t*c,c);
            same("group sum",sums,g->sums+t*c/256,c/256*sizeof(int32_t));
        }
    }
}

static void check_attention(Glimmer *g, int layer, int start) {
    const int local=layer==0, n=8;
    const int capacity=local ? RING : CONTEXT;
    g->layer=layer; g->start=start; g->batch=n;
    g->layers[layer].capacity=capacity; g->layers[layer].base=0;
    for (int t=start;t<start+n;t++) for (int i=0;i<64;i++) {
        g->sine[t][i]=0.6f; g->cosine[t][i]=0.8f;
    }
    for (int t=0;t<n*KV;t++) {
        g->mlp[t]=((t*13)%257-128)/101.f;
        g->up[t]=((t*19)%229-114)/103.f;
    }
    size_t bytes=n*KV*sizeof(float), at=start%capacity*KV;
    memcpy(g->keys+at,g->mlp,bytes); memcpy(g->values+at,g->up,bytes);
    for (int i=0;i<n*Q;i++) {
        g->queries[i]=((i*13)%53-26)/123.f;
        g->gated[i]=((i*11)%97-48)/39.f;
    }
    memcpy(g->states,g->queries,n*Q*sizeof(float));
    SaltTextTokenCell cell={.kind=SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE,.layer=layer};
    assert(!gl_operation(g,&cell));
    cell.kind=SALT_TEXT_TOKEN_ATTENTION;
    assert(!gl_operation(g,&cell));
    memcpy(g->phase.branches,g->attention,n*Q*sizeof(float));
    memcpy(g->projected,g->keys+at,bytes); memcpy(g->projected+n*KV,g->values+at,bytes);
    memcpy(g->keys+at,g->mlp,bytes); memcpy(g->values+at,g->up,bytes);
    memcpy(g->queries,g->states,n*Q*sizeof(float));
    g->metal.ready=1;
    assert(!mg_begin(g) && !mg_heads(g,g->keys+at,KV/DIM,start,n,NULL,local,1.f));
    assert(!mg_cache(g,layer,start,n) && !mg_heads(g,g->queries,HEADS,start,n,NULL,local,3.87f));
    assert(!mg_attention(g,start,n,layer,-1) && !mg_finish(g,0,0));
#ifdef GL_METAL_RING_PREFILL
    if (local) {
        for (int j=0;j<n*KV;j++) {
            assert(g->cached[0].local[0][at+j]==salt_b16_bits(g->projected[j]));
            assert(g->cached[1].local[0][at+j]==salt_b16_bits(g->projected[n*KV+j]));
        }
        same("ring attention",g->phase.branches,g->attention,n*Q*sizeof(float));
        return;
    }
#endif
    same("key",g->projected,g->keys+at,bytes);
    same("value",g->projected+n*KV,g->values+at,bytes);
    same("attention",g->phase.branches,g->attention,n*Q*sizeof(float));
}

#ifdef GL_METAL_TREE
/* Compare one noncontiguous path to the identical three-row linear pass.
 * All unrelated siblings have different K/V. Position-dependent RoPE must
 * index depth, not the physical row; sliding history crosses the ring. */
static void check_tree(Glimmer *g, int layer, int start) {
    int local=layer==0, capacity=local ? RING : CONTEXT;
    int at=(start%capacity)*KV;
    assert(gl_tree_eligible(start,DF_ROWS));
    g->layers[layer].capacity=capacity;
    g->decoding=1;
    GlDraftTree *tree=&g->metal.tree;
    for (int i=0;i<DF_NODES;i++) {
        unsigned depth=i==0 ? 0 : i==9 ? 2 : 1;
        tree->path[i][0]=depth;
        tree->path[i][1]=0;
        if (depth) tree->path[i][2]=depth==1 ? i : 8;
        if (depth==2) tree->path[i][3]=9;
        for (int k=0;k<64;k++) {
            g->sine[start+i][k]=0.02f*(i+1);
            g->cosine[start+i][k]=1.f-0.01f*i;
        }
    }
    for (int pass=0;pass<2;pass++) {
        int n=pass ? DF_NODES : 3;
        g->verifying=pass;
        for (int j=0;j<n;j++) {
            int src=!pass ? j : j==8 ? 1 : j==9 ? 2 : j ? j+10 : 0;
            for (int k=0;k<KV;k++) {
                g->keys[at+j*KV+k]=((k*19+src*27)%127-63)/51.f;
                g->values[at+j*KV+k]=((k*17+src*11)%97-48)/17.f;
            }
            for (int k=0;k<Q;k++) {
                g->queries[j*Q+k]=((k*7+src*3)%51-25)/27.f;
                g->gated[j*Q+k]=(k%13)/9.f;
            }
        }
        assert(!mg_begin(g) && !mg_heads(g,g->keys+at,KV/DIM,start,n,NULL,local,1.f));
        assert(!mg_cache(g,layer,start,n) && !mg_heads(g,g->queries,HEADS,start,n,NULL,local,3.87f));
        assert(!mg_target_attention(g,layer,start,n) && !mg_finish(g,0,0));
        if (!pass) memcpy(g->projected,g->attention,3*Q*sizeof(float));
        else {
            same("tree root",g->projected,g->attention,Q*sizeof(float));
            same("tree children",g->projected+Q,g->attention+8*Q,2*Q*sizeof(float));
#ifdef GL_METAL_PACKED_DECODE
            /* Reconstruct each physical node's chronological C99 operands
             * from the stored bytes, never from the Metal attention output. */
            for (int node=0;node<n;node++) {
                const int pos=start+tree->path[node][0];
                const int first=local && pos>=WINDOW ? pos+1-WINDOW : 0;
                for (int t=first;t<=pos;t++) {
                    int seat=t<start ? t : start+tree->path[node][1+t-start];
                    assert(seat>=0 && seat<start+n);
                    int src=(seat%capacity)*KV, dst=(t%capacity)*KV;
                    for (int side=0;side<2;side++) {
                        float *v=(side ? g->values : g->keys)+dst;
                        if (local) for (int k=0;k<KV;k++)
                            v[k]=salt_b16_float(g->cached[side].local[0][src+k]);
                        else for (int k=0;k<KV;k+=32)
                            salt_fractional_load32(&g->cached[side].global[0][(src+k)/32],v+k);
                    }
                }
                for (int h=0;h<HEADS;h++) {
                    int off=h/16*DIM, dst=node*Q+h*DIM;
                    gl_bf16_head(g->queries+dst,g->keys+off,g->values+off,capacity,pos,
                                 g->metal.scale,g->states+dst);
                    for (int k=0;k<DIM;k++) g->states[dst+k]/=1.f+salt_expf(-g->gated[dst+k]);
                }
            }
            same("every tree node vs C99",g->states,g->attention,n*Q*sizeof(float));
            if (start>=RING) for (int rep=0;rep<5;rep++) {
                memset(g->attention,0xff,n*Q*sizeof(float));
                assert(!mg_begin(g) && !mg_target_attention(g,layer,start,n));
                id<MTLCommandBuffer> cmd=[(id<MTLCommandBuffer>)g->metal.command retain];
                assert(!mg_finish(g,0,0));
                same("repeated tree vs C99",g->states,g->attention,n*Q*sizeof(float));
                printf("Metal Tree attention local=%d start=%d rows=%d GPU_ms=%.4f\n",
                       local,start,n,1000.0*(cmd.GPUEndTime-cmd.GPUStartTime));
                [cmd release];
            }
#endif
        }
    }
    g->verifying=g->decoding=0;
}
#endif

#ifdef GL_METAL_MERGE_SCALARS
/* Exercise the actual merge without QK/AV masking errors. Poison every
 * inactive seat except the first zero mass; cover ties and changing maxima. */
static void check_merge_scalars(Glimmer *g) {
    MgArgs p={.n=mg_off(g,g->up),.v=mg_off(g,g->gated),.w=mg_off(g,g->attention)};
    memset(g->up,0xff,HEADS*GL_BF_PARTS*(DIM+2)*sizeof(float));
    for (int h=0;h<HEADS;h++) {
        int n=1+h%GL_BF_PARTS;
        float *a=g->up+h*GL_BF_PARTS*(DIM+2);
        if (n<GL_BF_PARTS) a[n*(DIM+2)+DIM+1]=0.f;
        for (int k=0;k<n;k++) {
            float *b=a+k*(DIM+2);
            b[DIM]=h<GL_BF_PARTS ? 0.f : ((h*31+k*17)%37-18)/4.f;
            b[DIM+1]=1.f+(float)((h+k)%5)/8.f;
            for (int j=0;j<DIM;j++) b[j]=((h*43+k*23+j*19)%277-138)/37.f;
        }
        for (int j=0;j<DIM;j++) {
            int at=h*DIM+j;
            g->gated[at]=(j-61)/19.f;
            float peak=a[DIM], total=a[DIM+1], value=a[j];
            for (int k=1;k<n;k++) {
                const float *b=a+k*(DIM+2);
                float top=peak>b[DIM] ? peak : b[DIM];
                float l=salt_expf(peak-top), r=salt_expf(b[DIM]-top);
                value=value*l+b[j]*r;
                total=total*l+b[DIM+1]*r;
                peak=top;
            }
            float y=salt_b16_float(salt_b16_bits(value*(1.f/total)));
            g->states[at]=y/(1.f+salt_expf(-g->gated[at]));
        }
    }
    assert(!mg_begin(g) && !mg_grid(g,mg_args(g,MG_MERGE,p),HEADS,1,DIM) && !mg_finish(g,0,0));
    same("shared partition scales vs C99",g->states,g->attention,Q*sizeof(float));
    puts("PASS Metal shared merge: all 1-4 partition counts, ties, changing peaks, poisoned suffix");
}
#endif

static void check_global_panels(Glimmer *g) {
    g->layers[3].capacity=CONTEXT;
    g->decoding=g->verifying=g->tile=0;
    for (int i=0;i<CONTEXT*KV;i++) {
        g->keys[i]=((i*97+i/47)%257-128)/51.f;
        g->values[i]=((i*31+i/61)%229-114)/39.f;
    }
    for (int i=0;i<MAX_BATCH*Q;i++) {
        g->queries[i]=((i*23+i/41)%111-55)/31.f;
        g->gated[i]=((i*17+i/37)%211-105)/37.f;
    }
    int widths[]={1,7,64,65,95,512};
    for (unsigned k=0;k<sizeof widths/sizeof widths[0];k++) {
        int rows=widths[k],end=k==0 ? 1 : k==1 ? 130 : k==2 ? 512 : k==3 ? 577 : k==4 ? 607 : CONTEXT;
        size_t bytes=(size_t)rows*Q*sizeof(float);
        for (int pass=0;pass<2;pass++) {
            memset(g->attention,pass?0x55:0xaa,bytes);
            g->decoding=!pass;
            assert(!mg_begin(g));
#ifdef GL_METAL_GLOBAL_LINEAR
            unsigned before=g->metal.stats.global_linear;
#endif
            assert(!mg_attention(g,end-rows,rows,3,-1));
#ifdef GL_METAL_GLOBAL_LINEAR
            assert(g->metal.stats.global_linear-before==(pass ? (unsigned)(rows+15)/16 : 0u));
#endif
            id<MTLCommandBuffer> cb=[(id<MTLCommandBuffer>)g->metal.command retain];
            assert(!mg_finish(g,0,0));
            printf("Metal attention end=%d rows=%d grouped=%d GPU_ms=%.4f\n",
                   end,rows,pass,1000.0*(cb.GPUEndTime-cb.GPUStartTime));
            [cb release];
            if (!pass) memcpy(g->states,g->attention,bytes);
            else same("grouped absolute attention",g->states,g->attention,bytes);
        }
    }
    assert(!mg_begin(g) && !mg_cache(g,3,0,MAX_BATCH) && !mg_finish(g,0,0));
    float k=g->keys[0],v=g->values[0];
    g->keys[0]=123.f; g->values[0]=-123.f;
    g->tile=MAX_BATCH;
    assert(!mg_begin(g) && !mg_cache(g,3,MAX_BATCH,95) && !mg_finish(g,0,0));
    assert(g->keys[0]==123.f && g->values[0]==-123.f);
    g->tile=0;
    assert(!mg_begin(g) && !mg_cache(g,3,MAX_BATCH,95) && !mg_finish(g,0,0));
    assert(g->keys[0]==k && g->values[0]==v);
    puts("PASS Metal grouped global attention and same-layer KV lifetime");
}

#ifdef GL_METAL_LOCAL_REUSE
/* Successive tiles share a layer's expanded plane. Poison one historical
 * compact seat after its first expansion: a second expansion would spoil
 * the view. A new layer at tile zero must instead reload its own history. */
static void check_local_reuse(Glimmer *g) {
    g->layers[0].capacity=g->layers[1].capacity=RING;
    g->decoding=g->verifying=0;
    for (int start=0;start<=RING;start+=MAX_BATCH) {
        int n=start==RING ? 7 : MAX_BATCH;
        int at=start%RING;
        g->tile=start;
        for (int side=0;side<2;side++) {
            float *view=side ? g->values : g->keys;
            for (int j=0;j<n*KV;j++) view[at*KV+j]=((start*KV+j+side*31)%211-105)/49.f;
            if (start) g->cached[side].local[0][(start-1)%RING*KV]=0x7fc0;
        }
        assert(!mg_begin(g) && !mg_cache(g,0,start,n) && !mg_finish(g,0,0));
        for (int side=0;side<2;side++) {
            const float *view=side ? g->values : g->keys;
            for (int t=start>=WINDOW ? start-WINDOW+1 : 0;t<start+n;t++) {
                for (int j=0;j<KV;j++) {
                    int seat=(t%RING)*KV+j;
                    uint16_t want=salt_b16_bits(((t*KV+j+side*31)%211-105)/49.f);
                    assert(view[seat]==salt_b16_float(want));
                    if (t>=start) assert(g->cached[side].local[0][seat]==want);
                }
            }
            if (start) g->cached[side].local[0][(start-1)%RING*KV]=salt_b16_bits(view[(start-1)%RING*KV]);
        }
    }
    g->tile=0;
    for (int s=0;s<2;s++) g->cached[s].local[1][0]=salt_b16_bits(5.f+s);
    assert(!mg_begin(g) && !mg_cache(g,1,MAX_BATCH,1) && !mg_finish(g,0,0));
    assert(g->keys[0]==5.f && g->values[0]==6.f);
    puts("PASS Metal local KV: new rows only, BF16 bytes, historical view, ring wrap, fresh layer");
}
#endif

#ifdef GL_METAL_PACKED_DECODE
/* Run the actual store and attention together. Poison the unexpanded plane
 * and every new cached row, so the previously decoded view cannot help.
 * Include ragged cuts and the final local/global layer offsets. */
#ifdef GL_METAL_ACTIVE_SPLITS
static void check_split_seats(const Glimmer *g, int start, int n) {
    for (int h=0;h<n*HEADS;h++) {
        int active=(start+h/HEADS)/GL_BF_PART+1;
        for (int split=0;split<GL_BF_PARTS;split++) {
            const float *seat=g->up+(h*GL_BF_PARTS+split)*(DIM+2);
            if (split<active) {
                assert(isfinite(seat[DIM]) && isfinite(seat[DIM+1]) && seat[DIM+1]>0.f);
            } else {
                // Entire scratch was poisoned. Only the first inactive mass
                // may change, including for queries straddling a boundary.
                for (int j=0;j<DIM+2;j++) {
                    uint32_t bits;
                    memcpy(&bits,seat+j,sizeof bits);
                    assert(bits==((split==active && j==DIM+1) ? 0u : UINT32_MAX));
                }
            }
        }
    }
}
#endif
static void check_compact_decode(Glimmer *g) {
    const int starts[]={0,31,127,151,GL_BF_PART-3,GL_BF_PART,RING-7,RING+3,3832,CONTEXT-8
#ifdef GL_METAL_KV_TILE
        ,0,28,155,GL_BF_PART-3,GL_BF_PART+28,RING-8,RING
#endif
#ifdef GL_METAL_CONTEXT
        ,2*GL_BF_PART-3,2*GL_BF_PART,3*GL_BF_PART-3,3*GL_BF_PART,CONTEXT-MAX_OUTPUT
#endif
    };
    for (int local=0;local<2;local++) {
        int layer=local ? LAYERS-2 : LAYERS-1, capacity=local ? RING : CONTEXT;
        g->layers[layer].capacity=capacity;
        size_t stride=local ? KV*sizeof(uint16_t) : KV/32*sizeof(SaltFractionalBlock32);
        unsigned char *cache[2];
        for (int side=0;side<2;side++) {
            cache[side]=local ? (unsigned char *)g->cached[side].local[38] :
                                (unsigned char *)g->cached[side].global[12];
            assert(mg_kv_offset(g,layer,side)==mg_off(g,cache[side]));
            for (int i=0;i<capacity*KV;i+=32) {
                float row[32];
                for (int d=0;d<32;d++) row[d]=(((i+d)*17+i/29+side*71)%257-128)/73.f;
                if (local) for (int d=0;d<32;d++)
                    g->cached[side].local[38][i+d]=salt_b16_bits(row[d]);
                else assert(!salt_fractional_store32(row,&g->cached[side].global[12][i/32]));
            }
        }
        for (unsigned z=0;z<sizeof starts/sizeof starts[0];z++) {
            int start=starts[z], n=z<8 ? (int)z+1 : DF_ROWS;
            int at=start%capacity;
            for (int i=0;i<n*Q;i++) {
                g->queries[i]=((i*13+i/41)%101-50)/41.f;
                g->gated[i]=((i*31+i/11)%97-48)/39.f;
            }
            g->tile=0;
            for (int pass=0;pass<2;pass++) {
                g->decoding=pass;
                for (int side=0;side<2;side++) {
                    float *view=side ? g->values : g->keys;
                    memset(view,0xff,capacity*KV*sizeof(float));
                    memset(cache[side]+at*stride,0xff,n*stride);
                    for (int i=0;i<n*KV;i++) view[at*KV+i]=((i*13+side*81)%199-99)/41.f;
                }
                memset(g->attention,pass?0x55:0xaa,n*Q*sizeof(float));
                memset(g->up,0xff,n*HEADS*GL_BF_PARTS*(DIM+2)*sizeof(float));
                assert(!mg_begin(g) && !mg_cache(g,layer,start,n));
#ifdef GL_METAL_GLOBAL_LINEAR
                unsigned before=g->metal.stats.global_linear;
#endif
#ifdef GL_METAL_LOCAL_DIRECT
                unsigned ring_before=g->metal.stats.local_direct;
#endif
                assert(!mg_target_attention(g,layer,start,n));
#ifdef GL_METAL_LOCAL_DIRECT
                assert(g->metal.stats.local_direct-ring_before==(unsigned)(!pass && local));
#endif
#ifdef GL_METAL_GLOBAL_LINEAR
                assert(g->metal.stats.global_linear-before==(unsigned)(!pass && !local));
#endif
                id<MTLCommandBuffer> cb=[(id<MTLCommandBuffer>)g->metal.command retain];
                assert(!mg_finish(g,0,0));
#ifdef GL_METAL_ACTIVE_SPLITS
                if (!local) check_split_seats(g,start,n);
#endif
                printf("Metal KV+attention local=%d start=%d rows=%d compact=%d GPU_ms=%.4f\n",
                       local,start,n,pass,1000.0*(cb.GPUEndTime-cb.GPUStartTime));
                [cb release];
                for (int s=0;s<2;s++) {
                    unsigned char *ref=(unsigned char *)g->projected+s*n*stride;
                    if (!pass) memcpy(ref,cache[s]+at*stride,n*stride);
                    else same("stored KV",ref,cache[s]+at*stride,n*stride);
                }
                if (!pass) {
#ifdef GL_METAL_RING_PREFILL
                    if (local) {
                        // Neither current nor historical scratch may have been
                        // expanded. Supply the C99 oracle only after completion.
                        for (int side=0;side<2;side++) {
                            float *v=side ? g->values : g->keys;
                            for (int j=0;j<capacity*KV;j++) {
                                int i=j-at*KV;
                                if (i>=0 && i<n*KV) {
                                    float raw=((i*13+side*81)%199-99)/41.f;
                                    assert(v[j]==raw && g->cached[side].local[38][j]==salt_b16_bits(raw));
                                } else assert(isnan(v[j]));
                                v[j]=salt_b16_float(g->cached[side].local[38][j]);
                            }
                        }
                    }
#endif
                    /* Check every lane of every head using the stored KV. */
                    for (int h=0;h<n*HEADS;h++) {
                        int off=(h%HEADS)/16*DIM;
                        float *dst=g->states+h*DIM;
                        gl_bf16_head(g->queries+h*DIM,g->keys+off,g->values+off,
                                     capacity,start+h/HEADS,g->metal.scale,dst);
                        for (int j=0;j<DIM;j++) dst[j]/=1.f+salt_expf(-g->gated[h*DIM+j]);
                    }
                    same("prefill vs C99",g->states,g->attention,n*Q*sizeof(float));
                } else {
                    same("compact vs C99",g->states,g->attention,n*Q*sizeof(float));
#ifdef GL_METAL_KV_TILE
                    // Interleave direct/tiled on the same stored KV, including
                    // the existing global merge. Rep 0 is warmup for both.
                    if (n==DF_ROWS && (start==155 || start==3832 || start==CONTEXT-8 ||
                            start==2*GL_BF_PART || start==CONTEXT-MAX_OUTPUT)) {
                        MgArgs p={.x=mg_off(g,g->queries),.y=mg_kv_offset(g,layer,0),
                            .z=mg_kv_offset(g,layer,1),.w=mg_off(g,g->attention),
                            .u=(uint32_t)capacity,.v=mg_off(g,g->gated),.m=(uint32_t)start,
                            .n=mg_off(g,g->up),.scale=g->metal.scale};
                        for (int rep=0;rep<6;rep++) for (int order=0;order<2;order++) {
                            int tiled=order^(rep&1);
                            memset(g->attention,0xff,n*Q*sizeof(float));
                            memset(g->up,0xff,n*HEADS*GL_BF_PARTS*(DIM+2)*sizeof(float));
                            assert(!mg_begin(g));
                            if (tiled) assert(!mg_target_attention(g,layer,start,n));
                            else {
                                assert(!mg_grid(g,mg_args(g,MG_COMPACT,p),n*HEADS,local?1:GL_BF_PARTS,DIM));
                                if (!local) assert(!mg_grid(g,mg_args(g,MG_MERGE,p),n*HEADS,1,DIM));
                            }
                            id<MTLCommandBuffer> cmd=[(id<MTLCommandBuffer>)g->metal.command retain];
                            assert(!mg_finish(g,0,0));
                            printf("Metal X8 attention local=%d start=%d tile=%d rep=%d GPU_ms=%.6f\n",
                                   local,start,tiled?GL_METAL_KV_TILE:0,rep,
                                   1000.0*(cmd.GPUEndTime-cmd.GPUStartTime));
                            [cmd release];
                            same("X8 direct/tiled vs C99",g->states,g->attention,n*Q*sizeof(float));
                        }
                    }
#endif
                    if (start>0) {
                        int prev=(start-1)%capacity*KV;
                        assert(isnan(g->keys[prev]) && isnan(g->values[prev]));
                    }
                }
            }
        }
    }
    g->decoding=0;
#ifdef GL_METAL_ACTIVE_SPLITS
    puts("PASS Metal active splits: expanded/packed vs C99, only first inactive mass written");
#endif
    puts("PASS Metal decode: new KV only, packed global, BF16 ring, all attention bytes");
}
#endif

#ifdef GL_METAL_FILE_KEEP
/* Independent source runs, as at a metadata shard cut. */
static void check_file_views(Glimmer *g) {
    enum { R = 64, C = 512, MAX_N = 17 };
    uint8_t w[R*C/2];
    uint16_t s[R*C/256], b[R*C/256];
    for (size_t j=0;j<sizeof w;j++) w[j]=(uint8_t)(j*23+j/109);
    for (int j=0;j<R*C/256;j++) { s[j]=(uint16_t)(0x1800+j); b[j]=(uint16_t)(0xc500+j); }
    const void *data[]={w,s,b};
    const size_t size[]={sizeof w,sizeof s,sizeof b};
    GlReadPlan *p=&g->rotation.plan[GL_TARGET_STREAM];
    FILE *files[3];
    Matrix m={.rows=R,.cols=C};
    for (int j=0;j<3;j++) {
        FILE *f=files[j]=tmpfile();
        assert(f && !fseek(f,16,SEEK_SET) && fwrite(data[j],1,size[j],f)==size[j] && !fflush(f));
        Source src={fileno(f),16};
        assert(gl_file_view(g,&p->file[j],src,size[j]+1));
        assert(!gl_file_view(g,&p->file[j],src,size[j]));
        m.file[j]=&p->file[j];
        p->file_count++;
    }
    m.v=(const uint32_t *)((char *)m.file[0]->address+16);
    m.s=(const uint16_t *)((char *)m.file[1]->address+16);
    m.b=(const uint16_t *)((char *)m.file[2]->address+16);
    for (int i=0;i<MAX_N*C;i++) g->mlp[i]=((i*17+i/53)%257-128)/51.f;
    const int sizes[]={1,2,8,MAX_N};
    for (int j=0;j<4;j++) {
        int n=sizes[j];
        for (int t=0;t<n;t++) assert(!salt_dynamic_i8(g->mlp+t*C,C,g->codes+t*C,
            g->sums+t*(C/256),g->scales+t));
        salt_fractional_i8_rows(w,s,b,g->codes,g->sums,g->scales,R,C,n,0,R,g->states);
        assert(!mg_begin(g) && !mg_pack(g,g->mlp,n,C));
        assert(!mg_mm(g,&m,g->mlp,g->up,n,0) && !mg_finish(g,0,0));
        same("file views vs C99",g->states,g->up,n*R*sizeof(float));
    }
    gl_file_close(&g->rotation);
    for (int i=0;i<3;i++) fclose(files[i]);
    puts("PASS Metal file-backed Q4 projections B1/2/8/17 vs C99, split metadata, short extent rejected");
}
#endif

#ifdef GL_METAL_LAST_ROW
/* One bounded fixture bank, shared by the full-row and narrowed passes.
 * The unused preceding KV plane and logits hold the comparison bytes. */
static void check_last_row(Glimmer *g) {
    const int layer=LAYERS-1, plane=layer/4;
    Layer *l=&g->layers[layer];
    l->capacity=CONTEXT;
    assert(gl_target_range(layer)<0 && !g->assisted);
    size_t count=(size_t)H*F;
    assert(GL_PACKED(count)<=g->bank_bytes);
    uint8_t *w=g->bank;
    uint16_t *sc=(uint16_t *)(w+count/2), *bias=sc+count/GL_GROUP;
    for (size_t j=0;j<count/2;j++) w[j]=(uint8_t)(j*43+j/19+j/311);
    for (size_t j=0;j<count/GL_GROUP;j++) {
        sc[j]=(uint16_t)(0x1403+j%553);
        bias[j]=(uint16_t)(0xc781+j%113);
    }
    Matrix *mat[]={&l->q,&l->gate,&l->k,&l->v,&l->o,&l->up_gate,&l->up,&l->down};
    const int rows[]={Q,Q,KV,KV,H,F,F,H}, cols[]={H,H,H,H,Q,H,H,F};
    for (int i=0;i<8;i++) *mat[i]=(Matrix){.rows=rows[i],.cols=cols[i],
        .v=(uint32_t *)w,.s=sc+(i<5 ? i : 0),.b=bias+(i<5 ? i : 0)};
    for (int i=0;i<4;i++) for (int j=0;j<H;j++) l->gain[i][j]=1.f+(j%7)*0.01f;
    g->metal.ready=1;
    g->decoding=g->verifying=g->drafting=0;
    // The standalone operator fixture does not run gl_metal_prepare.
    // Set up the same GPU tile-progress event before the long panel case.
    assert(!g->metal.done_event);
    g->metal.done_event=[[(id<MTLCommandQueue>)g->device.queue device] newSharedEvent];
    assert(g->metal.done_event);
    const int sizes[]={1,8,MAX_BATCH,MAX_BATCH+17,4096};
    for (size_t k=0;k<sizeof sizes/sizeof *sizes;k++) {
        int n=sizes[k], tiles=(n+MAX_BATCH-1)/MAX_BATCH;
        size_t bytes=(size_t)n*(KV/32)*sizeof(SaltFractionalBlock32);
        for (int narrow=0;narrow<=1;narrow++) {
            for (int j=0;j<n*H;j++) g->states[j]=((j*17+j/53)%257-128)/51.f;
            for (int side=0;side<2;side++) memset(g->cached[side].global[plane],narrow?0x55:0xaa,bytes);
            memset(g->phase.branches,0xff,(size_t)n*H*sizeof(float));
            g->walk_rows=n;
            size_t packed=g->quantized_rows, projections=g->device.completed[0];
            assert(!mg_begin(g));
            // No streamed banks in this fixture; advance the event epoch explicitly.
            g->metal.epoch+=LAYERS;
            g->metal.layers=layer;
            for (int phase=0;phase<2;phase++) for (int off=0;off<n;off+=MAX_BATCH) {
                g->tile=g->start=off;
                g->batch=n-off<MAX_BATCH ? n-off : MAX_BATCH;
                uint32_t end=phase ? g->layer_end[layer] : g->attention_end[layer];
                for (g->cursor=phase ? g->attention_end[layer] : g->layer_end[layer-1];
                     g->cursor<end;g->cursor++) {
                    const SaltTextTokenCell *c=g->program.cells+g->cursor;
                    assert(!(narrow ? gl_metal_cell(g,c) : mg_encode_cell(g,c,0)));
                }
            }
            assert(g->metal.layers==LAYERS);
            g->metal.layers=0;
            assert(!mg_finish(g,0,0));
            assert(g->quantized_rows-packed==(size_t)(narrow ? n+3 : 4*n));
            assert(g->device.completed[0]-projections==(size_t)(narrow ? 2*tiles+6 : 8*tiles));
            for (int side=0;side<2;side++) {
                void *ref=g->cached[side].global[plane-1], *live=g->cached[side].global[plane];
                if (narrow) same("last layer all KV",ref,live,bytes);
                else memcpy(ref,live,bytes);
            }
            float *last=g->states+(n-1)*H;
            for (int j=0;j<H;j++) assert(isfinite(last[j]));
            if (!narrow) memcpy(g->logits,last,H*sizeof(float));
            else {
                same("last layer output",g->logits,last,H*sizeof(float));
                for (int j=0;j<(n-1)*H;j++) assert(isnan(g->phase.branches[j]));
            }
        }
        printf("PASS Metal last row P%d: every compact K/V byte, final hidden row, untouched earlier branches, counts\n",n);
    }
    [(id)g->metal.done_event release];
    g->metal.done_event=NULL;
    g->tile=g->start=0;
}
#endif

void test_graph_operators(Glimmer *g) {
    g->metal.scale=1.f/salt_sqrtf((float)DIM);
    g->metal.ready=1;
    check_pack(g);
#ifdef GL_METAL_TOP16
    check_shortlist(g);
#endif
#ifdef GL_METAL_FILE_KEEP
    check_file_views(g);
#endif
#if defined(GL_METAL_TREE_WIDE) || defined(GL_METAL_KV_TILE) || defined(GL_METAL_FFN_SG2) || defined(GL_METAL_K32)
    check_target_projections(g);
#endif
#ifdef GL_METAL_MERGE_SCALARS
    check_merge_scalars(g);
#endif
    check_global_panels(g);
#ifdef GL_METAL_LOCAL_REUSE
    check_local_reuse(g);
#endif
#ifdef GL_METAL_PACKED_DECODE
    check_compact_decode(g);
#endif
    /* Direct CPU cells are the comparison oracle. */
    for (int k=0;k<2;k++) {
        g->metal.ready=0;
        check_attention(g,k?3:0,k?31:RING+3);
#ifdef GL_BF_SPLIT
        g->metal.ready=0;
        check_attention(g,3,k ? CONTEXT-8 : GL_BF_PART-3);
#endif
    }
#ifdef GL_BF_SPLIT
    // Straddle the four-stripe panel and test a partially masked panel
    // on both sides of the local ring wrap against the portable cells.
    g->metal.ready=0;
    check_attention(g,3,125);
    g->metal.ready=0;
    check_attention(g,0,CONTEXT-8);
    puts("PASS Metal split vs C99: 128-key and 2048-key cuts, ring wrap, last row");
#endif
#ifdef GL_METAL_TREE
    check_tree(g,0,RING+3);
    check_tree(g,3,31);
#ifdef GL_METAL_PACKED_DECODE
    // The third logical ancestor is across a split; its physical siblings
    // occupy the same final panel but must not change the cut or the AV sum.
    check_tree(g,3,GL_BF_PART-2);
    check_tree(g,3,CONTEXT-DF_NODES);
    check_tree(g,0,RING-DF_NODES);
    check_tree(g,0,CONTEXT-DF_NODES);
    puts("PASS Metal tree vs C99: all nodes and columns, local ring and global split");
#endif
    puts("PASS Metal: sibling isolation, depth RoPE, global and sliding tree attention vs linear");
#endif
#ifdef GL_METAL_LAST_ROW
    check_last_row(g);
#endif
    puts("PASS Metal: graph pack and sums, compact global and wrapped local KV, causal attention");
}
