/* Glimmer text attention, alternate BF16 arithmetic track. A warp owns all
 * 16 queries of one GQA group for one position. K/V are rounded once in
 * the existing layer workspace. No score or probability leaves the warp. */
#pragma once
namespace gl_bf {
#ifdef GL_ATTENTION_SPLIT_REDUCTION
// Near cancellation even the low part's rounding matters. Keep the
// two original binary64 operations out of the common instruction stream.
__device__ __noinline__ static float close_residual(float x, float n) {
    return (float)__dsub_rn((double)x,__dmul_rn((double)n,0x1.62e42fefa39efp-1));
}

__device__ __forceinline__ float reduce_exp(float x, float &n) {
    // Positive magnitudes only. The rounded-down log2(e) estimate can
    // fall one unit short at a half-step; test the high residual before
    // restoring the sign. 1.5*2^23 gives unit spacing for every index.
    constexpr float high=0x1.62e430p-1f;
    float a=fabsf(x);
    float q=__fmaf_rn(a,0x1.715476p0f,0x1.8p23f)-0x1.8p23f;
    float r=__fmaf_rn(-q,high,a);
    q+=r>=high*0.5f ? 1.f : 0.f;
    n=copysignf(q,x);
    float rf=__fmaf_rn(n,0x1.05c610p-29f,__fmaf_rn(-n,high,x));
    if (q==0.f) rf=x;
    else if (fabsf(rf)<0x1p-12f) rf=close_residual(x,n);
    return rf;
}

__device__ __forceinline__ float split_expf(float original) {
    float x=fminf(fmaxf(original,-87.336548f),88.722839f);
    float n;
    float rf=reduce_exp(x,n);
    float p=gl_attention_exp::polynomial(rf);
    int shift=__float2int_rn(n);
    float factor=__uint_as_float(unsigned(min(shift,127)+127)<<23);
    float value=__fmul_rn(shift==128 ? p+p : p,factor);
    return original!=original ? original : original>88.722839f ? 3.402823466e+38f :
           original < -87.336548f ? 0.f : value;
}
#endif

template<bool Global=false>
__device__ __forceinline__ float weight(float delta) {
#ifdef GL_ATTENTION_SPLIT_REDUCTION
    if constexpr (Global) return split_expf(delta);
#elif defined(GL_ATTENTION_SCALED)
    if constexpr (Global) return gl_attention_exp::scaled_expf(delta);
#endif
#ifdef GL_BF16_C99
#ifdef GL_ATTENTION_RINT
    return gl_attention_exp::salt_expf(delta);
#else
    return cuda_salt_expf(delta);
#endif
#else
    float x=delta*1.4426950408889634f;
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}
__device__ __forceinline__ unsigned pair(float lo, float hi) {
    unsigned x;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(x) : "f"(hi), "f"(lo));
    return x;
}
__device__ __forceinline__ void mma(float *c, const unsigned *a, const unsigned *b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ int slot(int row, int col) {
    return row*128+(col^((row&7)*8));
}
template<bool Transpose>
__device__ __forceinline__ void fragment(unsigned *b, const uint16_t *p) {
    unsigned addr=__cvta_generic_to_shared(p);
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(addr));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(b[0]),"=r"(b[1]),"=r"(b[2]),"=r"(b[3]) : "r"(addr));
}

template<int Warps, int Stripe, bool Local>
__device__ __forceinline__ void load(uint16_t *dst, const uint16_t *k, const uint16_t *v,
                                     int base, int end) {
    constexpr int Plane=Stripe*128;
#pragma unroll
    for (int i=threadIdx.x;i<2*Plane/4;i+=Warps*32) {
        int r=(i/32)%Stripe, col=(i%32)*4;
        int pos=base+r;
        int at=pos<end ? (Local ? pos%RING : pos) : 0;
        const uint16_t *src=(i<Plane/4 ? k : v)+at*KV+col;
        unsigned address=__cvta_generic_to_shared(dst+(i<Plane/4?0:Plane)+slot(r,col));
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                     :: "r"(address), "l"(src), "r"(pos<end?8:0) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

#ifdef GL_BF_SPLIT
constexpr int MaxParts=GL_POSITIONS/GL_BF_PART;
constexpr int PartStride=HEADS*(DIM+2);
static_assert(GL_POSITIONS%GL_BF_PART==0 && GL_BF_PART%32==0 && MaxParts<=512);

// One lane owns one group of 32 keys or values. The compact address is
// fixed by the same prefix/overflow split as stage_cached. Reuse its codec.
__device__ __forceinline__ void packed_tile(uint16_t *dst, Glimmer *g,
                                           int layer, int group, int base, int end) {
    int side=threadIdx.x/128, r=(threadIdx.x%128)/4, d=(threadIdx.x%4)*32;
    int pos=base+r;
    float row[32]={};
    if (pos<end) {
        int off=group*4+d/32;
        const SaltFractionalBlock32 *p=pos<CONTEXT ?
            &g->cached[side].global[layer][pos*8+off] :
            &gl_long(g)->history[side][layer][(pos-CONTEXT)*8+off];
        salt_codec::salt_fractional_load32(p,row);
    }
#pragma unroll
    for (int i=0;i<32;i+=2) {
        unsigned bits=pair(row[i],row[i+1]);
        int at=side*32*DIM+slot(r,d+i);
        dst[at]=(uint16_t)bits;
        dst[at+1]=(uint16_t)(bits>>16);
    }
}

// One block per query/head. Prefix maxima are independent of the FP32
// add order. Compute rescaling factors in parallel, then fold ascending
// partitions exactly as in attention_c99.c, without an atomic reduction.
__global__ static void merge(const float *parts, float *out, const int *position,
                             int start, int stride, int *status) {
    const int h=blockIdx.x, j=threadIdx.x;
    int count=((position ? *position : start)+h/HEADS)/GL_BF_PART+1;
    const float *src=parts+(h/HEADS*stride*HEADS+h%HEADS)*(DIM+2);
    __shared__ float peaks[MaxParts], left[MaxParts], right[MaxParts], inv;
    for (int i=j;i<count;i+=DIM) peaks[i]=src[i*PartStride+DIM];
    __syncthreads();
    if (!j) {
        float top=peaks[0];
        for (int i=1;i<count;i++) peaks[i]=top=fmaxf(top,peaks[i]);
    }
    __syncthreads();
    for (int i=j+1;i<count;i+=DIM) {
        left[i]=weight(peaks[i-1]-peaks[i]);
        right[i]=weight(src[i*PartStride+DIM]-peaks[i]);
    }
    __syncthreads();
    float a=src[j], sum=src[DIM+1];
    for (int i=1;i<count;i++) {
        float l=left[i], r=right[i];
        a=__fadd_rn(__fmul_rn(a,l),__fmul_rn(src[i*PartStride+j],r));
        if (!j) sum=__fadd_rn(__fmul_rn(sum,l),__fmul_rn(src[i*PartStride+DIM+1],r));
    }
    if (!j) inv=__fdiv_rn(1.f,sum);
    __syncthreads();
    float y=__fmul_rn(a,inv);
    if (!isfinite(y)) cuda_text_fail(status);
    out[h*DIM+j]=salt_cuda_b16(y);
}
#endif

// The first and last causal stripes are masked per query. Stripe boundaries
// are absolute, independent of chunk, proposal width and block ownership.
template<int Warps, int Stripe, bool Local, int Banks, bool Packed=false>
__global__ static void attention(const float *queries, const uint16_t *keys,
        const uint16_t *values, float *out, const int *position, int start,
        int count, float scale, int *status, Glimmer *g=nullptr, int layer=0) {
    static_assert(DIM==128 && KV==256 && HEADS==32 && RING%64==0, "GQA layout");
    static_assert(Stripe==32 && Warps==8 && Banks==2, "BF16 tile");
    __shared__ __align__(16) uint16_t shared[Banks][2*Stripe*DIM];
    const int lane=threadIdx.x%32, warp=threadIdx.x/32, group=blockIdx.x%2;
    const int row0=(blockIdx.x/2)*Warps, row=row0+warp;
    if (position) start=*position;
    int last=start+min(count,row0+Warps);
    const int pos=start+min(row,count-1), lower=Local ? max(0,pos-WINDOW+1) : 0;
    int first=Local ? max(0,start+row0-WINDOW+1)/Stripe*Stripe : 0;
#ifdef GL_BF_SPLIT
    if constexpr (!Local) {
        first=blockIdx.y*GL_BF_PART;
        if (first>=last) return;
        last=min(last,first+GL_BF_PART);
    }
#endif
    const int h=lane/4, z=lane%4;
    const float *q=queries+min(row,count-1)*Q+(group*16+h)*DIM;
    unsigned qreg[8][4];
#pragma unroll
    for (int d=0;d<8;d++) {
#pragma unroll
        for (int j=0;j<4;j++) {
            int c=16*d+2*z+(j/2)*8+(j%2)*8*DIM;
            qreg[d][j]=pair(q[c],q[c+1]);
        }
    }
    float acc[16][4]={};
    float peak[2]={-INFINITY,-INFINITY}, sum[2]={};
    const uint16_t *k=keys+group*DIM, *v=values+group*DIM;
#ifdef GL_BF_SPLIT
    if constexpr (Packed) packed_tile(shared[0],g,layer,group,first,last);
    else
#endif
    load<Warps,Stripe,Local>(shared[0],k,v,first,last);
    for (int base=first,bank=0;base<last;base+=Stripe,bank^=1) {
#ifdef GL_BF_SPLIT
        if constexpr (Packed) {
            if (base+Stripe<last) packed_tile(shared[1-bank],g,layer,group,base+Stripe,last);
        } else
#endif
        if (base+Stripe<last) {
            load<Warps,Stripe,Local>(shared[1-bank],k,v,base+Stripe,last);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        if (row<count && base<=pos && base+Stripe>lower) {
            const uint16_t *tile=shared[bank];
            float scores[Stripe/8][4]={};
#pragma unroll
            for (int d=0;d<8;d++) {
#pragma unroll
                for (int n=0;n<Stripe/16;n++) {
                    unsigned b[4];
                    fragment<false>(b,tile+slot(n*16+(lane&7)+(lane/16)*8,d*16+(lane&8)));
                    mma(scores[2*n],qreg[d],b);
                    mma(scores[2*n+1],qreg[d],b+2);
                }
            }
            // Two independent heads per four-lane subgroup. Carry the
            // running maximum, denominator and output in FP32 registers.
#pragma unroll
            for (int j=0;j<2;j++) {
                float mx=peak[j];
#pragma unroll
                for (int n=0;n<Stripe/8;n++) {
#pragma unroll
                    for (int u=0;u<2;u++) {
                        const int ix=base+n*8+2*z+u;
                        float &x=scores[n][j*2+u];
                        x=(ix>=lower && ix<=pos) ? x*scale : -INFINITY;
                        mx=fmaxf(mx,x);
                    }
                }
                mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,2));
                mx=fmaxf(mx,__shfl_xor_sync(~0u,mx,1));
                float delta=peak[j]-mx;
#ifdef GL_ATTENTION_IDENTITY_RESCALE
                // A zero delta gives weight(±0) == 1 exactly. Test the
                // subtraction, not equality of peaks: -inf - -inf is NaN.
                bool rescale=Local || delta!=0.f;
#else
                constexpr bool rescale=true;
#endif
                float alpha=rescale ? weight<!Local>(delta) : 1.f;
                peak[j]=mx;
                float subtotal=0.f;
#pragma unroll
                for (int n=0;n<Stripe/8;n++) {
#pragma unroll
                    for (int u=0;u<2;u++) {
                        float &x=scores[n][j*2+u];
                        x=weight<!Local>(x-mx);
                        subtotal+=x;
                    }
                }
                subtotal+=__shfl_xor_sync(~0u,subtotal,2);
                subtotal+=__shfl_xor_sync(~0u,subtotal,1);
                if (rescale) {
                    sum[j]*=alpha;
#pragma unroll
                    for (int d=0;d<16;d++) {
                        acc[d][2*j]*=alpha;
                        acc[d][2*j+1]*=alpha;
                    }
                }
                sum[j]+=subtotal;
            }
#pragma unroll
            for (int n=0;n<Stripe/16;n++) {
                unsigned p[4];
#pragma unroll
                for (int u=0;u<4;u++) {
                    float *a=scores[2*n+u/2]+(u%2)*2;
                    p[u]=pair(a[0],a[1]);
                }
#pragma unroll
                for (int d=0;d<8;d++) {
                    unsigned b[4];
                    fragment<true>(b,tile+Stripe*DIM+slot(n*16+lane%16,d*16+lane/16*8));
                    mma(acc[2*d],p,b);
                    mma(acc[2*d+1],p,b+2);
                }
            }
        }
        __syncthreads();
    }
    if (row>=count || first>pos) return;
#ifdef GL_BF_SPLIT
    if constexpr (!Local) {
        if (gridDim.y>1) {
#pragma unroll
            for (int j=0;j<2;j++) {
                float *part=out+(row*gridDim.y+blockIdx.y)*PartStride+(group*16+h+8*j)*(DIM+2);
#pragma unroll
                for (int d=0;d<16;d++) {
                    part[8*d+2*z]=acc[d][2*j];
                    part[8*d+2*z+1]=acc[d][2*j+1];
                }
                if (!z) { part[DIM]=peak[j]; part[DIM+1]=sum[j]; }
            }
            return;
        }
    }
#endif
#pragma unroll
    for (int j=0;j<2;j++) {
        float inv=1.f/sum[j];
        float *y=out+row*Q+(group*16+h+8*j)*DIM;
#pragma unroll
        for (int d=0;d<16;d++) {
            float a=acc[d][2*j]*inv, b=acc[d][2*j+1]*inv;
            if (!isfinite(a) || !isfinite(b)) cuda_text_fail(status);
            unsigned bits=pair(a,b);
            y[8*d+2*z]=__uint_as_float(bits<<16);
            y[8*d+2*z+1]=__uint_as_float(bits&0xffff0000u);
        }
    }
}

static int run(Glimmer *g, int layer, int rows, int start, bool local, cudaStream_t s) {
    static_assert((offsetof(Glimmer,cached)%8)==0 && GL_LONG_OFFSET%8==0,
                  "BF16 asynchronous copies require aligned source rows");
    const int *position=start<0 ? &g->position : nullptr;
    const int blocks=2*((rows+7)/8);
    if (local) {
        int i=layer-layer/4;
        attention<8,32,true,2><<<blocks,256,0,s>>>(g->queries,g->cached[0].local[i],
            g->cached[1].local[i],g->attention,position,start,rows,g->cuda.scale,&g->cuda.status);
    } else {
        auto &view=gl_long(g)->view.global;
#ifdef GL_BF_SPLIT
        // A captured graph has a fixed grid. Empty splits retire before
        // touching KV. PREFILL instead knows both bounds at encode time.
        int parts=position ? MaxParts : (start+rows+GL_BF_PART-1)/GL_BF_PART;
        constexpr int floats=sizeof gl_long(g)->scores/sizeof(float);
        static_assert(floats>=DF_ROWS*MaxParts*PartStride);
        int panel=min((int)MAX_BATCH,floats/(parts*PartStride)/8*8);
        for (int off=0;off<rows;off+=panel) {
            int n=min(panel,rows-off);
            dim3 grid(2*((n+7)/8),parts);
            float *y=g->attention+off*Q;
            float *dst=parts==1 ? y : gl_long(g)->scores;
            if (position)
                attention<8,32,false,2,true><<<grid,256,0,s>>>(g->queries+off*Q,view.keys,view.values,
                    dst,position,0,n,g->cuda.scale,&g->cuda.status,g,layer/4);
            else
                attention<8,32,false,2><<<grid,256,0,s>>>(g->queries+off*Q,view.keys,view.values,
                    dst,nullptr,start+off,n,g->cuda.scale,&g->cuda.status);
            if (parts>1)
                merge<<<n*HEADS,DIM,0,s>>>(dst,y,position,start+off,parts,&g->cuda.status);
        }
#else
        attention<8,32,false,2><<<blocks,256,0,s>>>(g->queries,view.keys,view.values,
            g->attention,position,start,rows,g->cuda.scale,&g->cuda.status);
#endif
    }
    return cudaPeekAtLastError()==cudaSuccess ? 0 : -1;
}
} // namespace gl_bf
