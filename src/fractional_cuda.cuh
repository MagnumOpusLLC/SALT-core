#pragma once
#include <cuda_fp16.h>

/* Device view borrows the same bank/work spans as the host implementation.
 * One warp per output. Low/high nibbles match even/odd signed activations. */
template<int Tile, class Job>
__global__ void salt_fractional_dot(const unsigned char *bank, unsigned char *work, Job p,
                                    const int *position, int capacity) {
    unsigned r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    unsigned t = blockIdx.y * Tile, lane = threadIdx.x & 31u;
    if (r >= p.rows || t >= p.batch) return;
    const unsigned char *w = bank + p.base;
    const int *codes = reinterpret_cast<const int *>(work + p.input);
    const int *sums = reinterpret_cast<const int *>(work + p.sums);
    const float *steps = reinterpret_cast<const float *>(work + p.steps);
    float *out = reinterpret_cast<float *>(work + p.output);
    if (position) out += (*position % capacity) * p.rows;
    float accum[Tile] = {};
    unsigned groups = p.cols / 256;
    for (unsigned j = 0; j < groups; j++) {
        unsigned g = r * groups + j;
        unsigned word = reinterpret_cast<const unsigned *>(w + p.values)[g*32 + lane];
        unsigned even = word & 0x0f0f0f0fu, odd = (word >> 4) & 0x0f0f0f0fu;
        float a = __half2float(reinterpret_cast<const __half *>(w + p.scales)[g]);
        float b = __half2float(reinterpret_cast<const __half *>(w + p.biases)[g]);
        for (unsigned i = 0; i < Tile && t+i < p.batch; i++) {
            unsigned at = ((t+i)*groups + j)*64 + lane*2;
            int l = codes[at], h = codes[at+1];
            int dot = __dp4a((int)even, (int)__byte_perm(l,h,0x6420), 0);
            dot = __dp4a((int)odd, (int)__byte_perm(l,h,0x7531), dot);
            dot = __reduce_add_sync(0xffffffffu, dot);
            if (!lane) {
                float f = __fadd_rn((float)dot, __fmul_rn(b, (float)sums[(t+i)*groups+j]));
                accum[i] = __fadd_rn(accum[i], __fmul_rn(f,a));
            }
        }
    }
    if (!lane) for (unsigned i = 0; i < Tile && t+i < p.batch; i++)
        out[(t+i)*p.rows+r] = __fmul_rn(accum[i],steps[t+i]);
}

__device__ static inline float salt_cuda_b16(float x) {
    unsigned u = __float_as_uint(x);
    return __uint_as_float((u + 0x7fffu + ((u>>16)&1u)) & 0xffff0000u);
}

template<class Job>
__global__ void salt_packed_a16(const unsigned char *bank, unsigned char *work, Job d) {
    unsigned r = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    unsigned k = threadIdx.x % 8, first = blockIdx.y * 8;
    if (r >= d.rows) return;
    const unsigned char *w = bank + d.base;
    const float *x = reinterpret_cast<const float *>(work+d.input);
    float *out = reinterpret_cast<float *>(work+d.output);
    bool frac = d.a16 == 8, eight = d.a16 == 10;
    unsigned group = frac ? 256u : 32u;
    float acc[8] = {};
    for (unsigned j=0; j<d.cols; j+=group) {
        unsigned g=(r*d.cols+j)/group;
        float s=__half2float(reinterpret_cast<const __half *>(w+d.scales)[g]);
        float z=eight ? 0.0f : __half2float(reinterpret_cast<const __half *>(w+d.biases)[g]);
        for (unsigned i=j+k; i<j+group; i+=8) {
            unsigned at=r*d.cols+i;
            int q=eight ? int(reinterpret_cast<const signed char *>(w+d.values)[at]) :
                          int((w[d.values+at/2]>>((k&1)*4))&15);
            float a=salt_cuda_b16(frac ? __fmul_rn(__fadd_rn(float(q),z),s) :
                                        __fadd_rn(__fmul_rn(float(q),s),z));
            for (unsigned t=0;t<8 && first+t<d.batch;t++) {
                float product=__fmul_rn(a,salt_cuda_b16(x[(first+t)*d.cols+i]));
                acc[t]=__fadd_rn(acc[t],product);
            }
        }
    }
    unsigned mask=0xffu << (threadIdx.x & 24);
    for (unsigned t=0;t<8 && first+t<d.batch;t++) {
        float v=acc[t];
        for (int j=4;j;j>>=1) v=__fadd_rn(v,__shfl_xor_sync(mask,v,j,8));
        if (!k) out[(first+t)*d.rows+r]=salt_cuda_b16(__fadd_rn(v,d.bias ?
                reinterpret_cast<const float *>(work+d.bias)[r] : 0.0f));
    }
}

/* W4A16: share one rounded input tile across 32 outputs. A lane still owns
 * columns k,k+8,...; packed-word broadcasts change loads, never the fold. */
template<class Job>
__global__ void salt_fractional_a16_panel(const unsigned char *bank, unsigned char *work, Job d) {
    __shared__ float panel[2][8][256];
    unsigned tid=threadIdx.x, k=tid%8, row=blockIdx.x*32+tid/8;
    unsigned first=blockIdx.y*8, groups=d.cols/256;
    const unsigned char *w=bank+d.base;
    const unsigned *codes=(const unsigned *)(w+d.values);
    const float *x=(const float *)(work+d.input);
    float *out=(float *)(work+d.output);
    float acc[8]={};
    for (unsigned j=0;j<groups;j++) {
        unsigned g=row*groups+j;
        float scale=__half2float(((const __half *)(w+d.scales))[g]);
        float offset=__half2float(((const __half *)(w+d.biases))[g]);
        #pragma unroll
        for (unsigned t=0;t<8;t++) {
            float a=first+t<d.batch ? x[(first+t)*d.cols+j*256+tid] : 0.f;
            panel[j&1][t][tid]=salt_cuda_b16(a);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned tile=0;tile<32;tile+=8) {
            unsigned src=codes[g*32+tile+k];
            #pragma unroll
            for (unsigned i=0;i<8;i++) {
                unsigned word=__shfl_sync(~0u,src,i,8);
                float a=salt_cuda_b16(__fmul_rn(__fadd_rn(float((word>>(4*k))&15),offset),scale));
                #pragma unroll
                for (unsigned t=0;t<8;t++) {
                    float product=__fmul_rn(a,panel[j&1][t][(tile+i)*8+k]);
                    acc[t]=__fadd_rn(acc[t],product);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned t=0;t<8;t++) {
        float v=acc[t];
        #pragma unroll
        for (int i=4;i;i>>=1) v=__fadd_rn(v,__shfl_xor_sync(~0u,v,i,8));
        if (!k && first+t<d.batch) out[(first+t)*d.rows+row]=salt_cuda_b16(__fadd_rn(v,0.f));
    }
}

/* Tensor cores accumulate only exact signed integer products inside one
 * 256-column group. No FP tensor operation and no cross-group reduction.
 * Each warp reuses 16 packed weight rows over Panels sets of eight inputs. */
__device__ static inline unsigned salt_unpack4(unsigned q) {
    unsigned z = (q | (q << 8)) & 0x00ff00ffu;
    return (z | (z << 4)) & 0x0f0f0f0fu;
}

template<int Panels, bool Vector = false, class Job>
__global__ void salt_i8_panel(const unsigned char *bank, unsigned char *work, Job p,
                              const int *position, int capacity) {
    int lane = threadIdx.x % 32, line = lane / 4, k = lane % 4;
    int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16 + line;
    int first = blockIdx.y * (Panels*8);
    int groups = p.cols/256;
    const unsigned char *w = bank + p.base;
    const unsigned short *a = (const unsigned short *)(w+p.values);
    const int *b = (const int *)(work+p.input);
    const int *sums = (const int *)(work+p.sums);
    const float *steps = (const float *)(work+p.steps);
    float *out = (float *)(work+p.output);
    if (position) out += (*position % capacity) * p.rows;
    float acc[Panels][4] = {};
    for (int g=0; g<groups; g++) {
        int dot[Panels][4] = {};
        if constexpr (Vector) {
            static_assert(Panels == 1);
            // Four lanes cover 128 consecutive columns. Each lane fetches
            // 32 nibbles; pair even/odd codes with the corresponding A8 bytes.
            // This permutation is confined to a single exact integer dot.
            #pragma unroll
            for (int half=0; half<2; half++) {
                int at=(r*groups+g)*8+half*4+k;
                uint4 lo=((const uint4 *)a)[at];
                uint4 hi=((const uint4 *)a)[at+8*groups*8];
                unsigned l[4]={lo.x,lo.y,lo.z,lo.w}, h[4]={hi.x,hi.y,hi.z,hi.w};
                int col=(line*groups+g)*16+half*8+k*2;
                uint4 v0=((const uint4 *)b)[col], v1=((const uint4 *)b)[col+1];
                unsigned v[8]={v0.x,v0.y,v0.z,v0.w,v1.x,v1.y,v1.z,v1.w};
                #pragma unroll
                for (int i=0; i<4; i++) {
                    unsigned a0=l[i]&0x0f0f0f0fu, a1=h[i]&0x0f0f0f0fu;
                    unsigned a2=(l[i]>>4)&0x0f0f0f0fu, a3=(h[i]>>4)&0x0f0f0f0fu;
                    unsigned x=v[i*2], y=v[i*2+1];
                    unsigned b0=__byte_perm(x,y,0x6420), b1=__byte_perm(x,y,0x7531);
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+r"(dot[0][0]), "+r"(dot[0][1]), "+r"(dot[0][2]), "+r"(dot[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        } else {
            #pragma unroll
            for (int t=0; t<8; t++) {
                int at = (r*groups+g)*64 + t*8 + k;
                unsigned a0=salt_unpack4(a[at]), a1=salt_unpack4(a[at+8*groups*64]);
                unsigned a2=salt_unpack4(a[at+4]), a3=salt_unpack4(a[at+8*groups*64+4]);
                #pragma unroll
                for (int z=0; z<Panels; z++) {
                    int row=first+z*8+line;
                    int col=(row*groups+g)*64+t*8+k;
                    int b0=row<p.batch ? b[col] : 0, b1=row<p.batch ? b[col+4] : 0;
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                        : "+r"(dot[z][0]), "+r"(dot[z][1]), "+r"(dot[z][2]), "+r"(dot[z][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
        }
        #pragma unroll
        for (int j=0; j<4; j++) {
            int at=(r+(j/2)*8)*groups+g;
            float scale=__half2float(((const __half *)(w+p.scales))[at]);
            float off=__half2float(((const __half *)(w+p.biases))[at]);
            #pragma unroll
            for (int z=0; z<Panels; z++) {
                int row=first+z*8+k*2+(j&1);
                if (row<p.batch) {
                    float v=__fadd_rn(float(dot[z][j]),__fmul_rn(off,float(sums[row*groups+g])));
                    acc[z][j]=__fadd_rn(acc[z][j],__fmul_rn(v,scale));
                }
            }
        }
    }
    #pragma unroll
    for (int z=0; z<Panels; z++) for (int j=0; j<4; j++) {
        int row=first+z*8+k*2+(j&1);
        if (row<p.batch) out[row*p.rows+r+(j/2)*8]=__fmul_rn(acc[z][j],steps[row]);
    }
}

template<bool Panel = false, bool Vector = false, class Job>
static int salt_fractional_cuda(cudaStream_t stream, const unsigned char *bank, unsigned char *work, Job p,
                                const int *position = nullptr, int capacity = 0) {
    if (position && (!capacity || p.a16)) return -1;
    if (Panel && p.a16 == 8 && !p.bias && !(p.rows % 32))
        salt_fractional_a16_panel<<<dim3(p.rows/32,(p.batch+7)/8),256,0,stream>>>(bank,work,p);
    else if (p.a16)
        salt_packed_a16<<<dim3((p.rows+15)/16,(p.batch+7)/8),128,0,stream>>>(p.bias ? work : bank,work,p);
    else if (Panel && p.batch >= 16 && !(p.rows % 64))
        salt_i8_panel<4><<<dim3(p.rows/64,(p.batch+31)/32),128,0,stream>>>(bank,work,p,position,capacity);
    else if (Panel && p.batch >= 3 && !(p.rows % 64)) {
        if constexpr (Vector) {
            if (p.batch == 8 && !((reinterpret_cast<uintptr_t>(bank + p.base + p.values) |
                                  reinterpret_cast<uintptr_t>(work + p.input)) & 15u)) {
                salt_i8_panel<1,true><<<p.rows/64,128,0,stream>>>(bank,work,p,position,capacity);
                return cudaGetLastError() == cudaSuccess ? 0 : -1;
            }
        }
        salt_i8_panel<1><<<dim3(p.rows/64,(p.batch+7)/8),128,0,stream>>>(bank,work,p,position,capacity);
    } else if (p.batch == 1)
        salt_fractional_dot<1><<<(p.rows+7)/8,256,0,stream>>>(bank,work,p,position,capacity);
    else
        salt_fractional_dot<8><<<dim3((p.rows+7)/8,(p.batch+7)/8),256,0,stream>>>(bank,work,p,position,capacity);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
