#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

// One block covers Side outputs x Side tokens. A stage holds 64 columns,
// not a partial sum: the only floating-point fold is at the G256 boundary.
namespace salt_i8_wide {
template<int Side>
struct Stage {
    static_assert(Side==64 || Side==128);
    uint4 weights[Side*2];
    uint4 inputs[Side*4];

    // Only the layout inside shared memory changes. Both the async writer
    // and the fragment reader address the same 16-byte logical pieces.
    __device__ static constexpr int weight(int r, int part) {
        if constexpr (Side==128) return r*2+(part^((r/4)%2));
        return part*Side+r;
    }
    __device__ static constexpr int input(int t, int part) {
        if constexpr (Side==128) return t*4+(part^((t/2)%4));
        return (part/2*Side+t)*2+part%2;
    }
};

__device__ __forceinline__ void copy16(uint4 *dst, const uint4 *src) {
    unsigned addr=__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

template<int Side>
__device__ __forceinline__ void load(Stage<Side> &s, const uint4 *w, const uint4 *x,
                                     int tile, int tiles) {
    if (tile<tiles) {
        int tid=threadIdx.x, row=tid/2, part=tid%2;
        copy16(&s.weights[s.weight(row,part)],w+(row*tiles+tile)*2+part);
        #pragma unroll
        for (int i=0;i<2;i++) {
            int token=tid/4+i*(Side/2);
            copy16(&s.inputs[s.input(token,tid%4)],x+(token*tiles+tile)*4+tid%4);
        }
    }
    // Empty groups at the tail keep the same wait distance, without overreading.
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void mma(int *d, unsigned a0, unsigned a1, unsigned a2,
                                    unsigned a3, unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Each warp owns 32 outputs by Side/2 tokens. For one 64-column tile,
// pair low/high nibbles with even/odd signed activation bytes in registers.
template<int Side>
__device__ __forceinline__ void consume(const Stage<Side> &s, int (&dot)[2][Side/16][4]) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    unsigned b[Side/16][2][2];
    #pragma unroll
    for (int z=0;z<Side/16;z++) {
        int t=(warp/(Side/32))*(Side/2)+8*z+lane/4;
        #pragma unroll
        for (int h=0;h<2;h++) {
            int part=h*2+(lane%4)/2;
            uint2 v=((const uint2 *)&s.inputs[s.input(t,part)])[lane%2];
            b[z][0][h]=__byte_perm(v.x,v.y,0x6420);
            b[z][1][h]=__byte_perm(v.x,v.y,0x7531);
        }
    }
    #pragma unroll
    for (int i=0;i<2;i++) {
        unsigned a[4];
        int r=(warp%(Side/32))*32+16*i+lane%16;
        unsigned addr=__cvta_generic_to_shared(&s.weights[s.weight(r,lane/16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(a[0]),"=r"(a[1]),"=r"(a[2]),"=r"(a[3]) : "r"(addr) : "memory");
        #pragma unroll
        for (int p=0;p<2;p++) {
            unsigned w[4];
            #pragma unroll
            for (int j=0;j<4;j++) w[j]=(a[j]>>(4*p))&0x0f0f0f0fu;
            #pragma unroll
            for (int z=0;z<Side/16;z++) mma(dot[i][z],w[0],w[1],w[2],w[3],b[z][p][0],b[z][p][1]);
        }
    }
}

template<int Side, class Job>
__global__ void panel(const unsigned char *bank, unsigned char *work, Job p) {
    __shared__ Stage<Side> s[3];
    constexpr int WarpsAcross=Side/32, Unroll=Side==128 ? 2 : 4;
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int first=blockIdx.x*Side, base=blockIdx.y*Side, groups=p.cols/256;
    int row=base+warp%WarpsAcross*32+lane/4, token=first+warp/WarpsAcross*(Side/2)+lane%4*2;
    const unsigned char *w=bank+p.base;
    const uint4 *packed=(const uint4 *)(w+p.values)+base*(p.cols/32);
    const uint4 *codes=(const uint4 *)(work+p.input)+first*(p.cols/16);
    const int *sums=(const int *)(work+p.sums);
    const float *steps=(const float *)(work+p.steps);
    float *out=(float *)(work+p.output);
    float acc[2][Side/16][4]={};
    load(s[0],packed,codes,0,groups*4);
    load(s[1],packed,codes,1,groups*4);
    for (int g=0;g<groups;g++) {
        int dot[2][Side/16][4]={};
        #pragma unroll Unroll
        for (int k=0;k<4;k++) {
            int tile=g*4+k;
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            load(s[(tile+2)%3],packed,codes,tile+2,groups*4);
            consume(s[tile%3],dot);
        }
        #pragma unroll
        for (int i=0;i<2;i++) {
            #pragma unroll
            for (int j=0;j<4;j++) {
                int at=(row+i*16+j/2*8)*groups+g;
                float sc=__half2float(((const __half *)(w+p.scales))[at]);
                float off=__half2float(((const __half *)(w+p.biases))[at]);
                #pragma unroll
                for (int z=0;z<Side/16;z++) {
                    int t=token+z*8+j%2;
                    float v=__fadd_rn(float(dot[i][z][j]),__fmul_rn(off,float(sums[t*groups+g])));
                    acc[i][z][j]=__fadd_rn(acc[i][z][j],__fmul_rn(v,sc));
                }
            }
        }
    }
    #pragma unroll
    for (int i=0;i<2;i++) for (int z=0;z<Side/16;z++) for (int j=0;j<4;j++) {
        int t=token+z*8+j%2;
        out[t*p.rows+row+i*16+j/2*8]=__fmul_rn(acc[i][z][j],steps[t]);
    }
}

// Caller selects the projection family. Only aligned complete tiles with a
// fixed destination are eligible; the regular panel owns all other shapes.
template<class Job>
static bool eligible(const unsigned char *bank, const unsigned char *work, const Job &p) {
    return !p.a16 && p.batch>=64 && !(p.batch%64) && !(p.rows%64) && !(p.cols%256) &&
        !((reinterpret_cast<uintptr_t>(bank+p.base+p.values) |
           reinterpret_cast<uintptr_t>(work+p.input)) & 15u);
}

template<bool Large = false, class Job>
static int run(cudaStream_t stream, const unsigned char *bank, unsigned char *work, Job p) {
    if constexpr (Large) {
        if (p.batch>=128 && !(p.batch%128) && !(p.rows%128)) {
            panel<128><<<dim3(p.batch/128,p.rows/128),256,0,stream>>>(bank,work,p);
            return cudaGetLastError()==cudaSuccess ? 0 : -1;
        }
    }
    panel<64><<<dim3(p.batch/64,p.rows/64),128,0,stream>>>(bank,work,p);
    return cudaGetLastError()==cudaSuccess ? 0 : -1;
}
} // namespace salt_i8_wide
