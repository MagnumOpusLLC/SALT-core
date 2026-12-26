#pragma once
#include <cuda_fp16.h>

// Warp rows 0..7 and 8..15 of the same integer MMA are paired gate/up
// outputs. They share one activation fragment and one set of group sums.
namespace salt_i8_pair {
template<class Job, class Activate>
__global__ void gated_panel(const unsigned char *bank, unsigned char *work,
                            Job gate, Job up, Activate activation) {
    int lane=threadIdx.x%32, line=lane/4, k=lane%4;
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32*8+line;
    int groups=gate.cols/256;
    const unsigned char *wg=bank+gate.base, *wu=bank+up.base;
    const uint4 *ag=(const uint4 *)(wg+gate.values), *au=(const uint4 *)(wu+up.values);
    const uint4 *codes=(const uint4 *)(work+gate.input);
    const int *sums=(const int *)(work+gate.sums);
    const float *steps=(const float *)(work+gate.steps);
    float *out=(float *)(work+gate.output);
    float acc[4]={};
    for (int g=0;g<groups;g++) {
        int at=row*groups+g;
        int dot[4]={};
        #pragma unroll
        for (int h=0;h<2;h++) {
            int i=at*8+h*4+k, c=(line*groups+g)*16+h*8+k*2;
            uint4 a=ag[i], b=au[i], lo=codes[c], hi=codes[c+1];
            unsigned l[4]={a.x,a.y,a.z,a.w}, u[4]={b.x,b.y,b.z,b.w};
            unsigned v[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
            #pragma unroll
            for (int j=0;j<4;j++) {
                unsigned x=v[2*j], y=v[2*j+1];
                unsigned b0=__byte_perm(x,y,0x6420), b1=__byte_perm(x,y,0x7531);
                unsigned a0=l[j]&0x0f0f0f0fu, a1=u[j]&0x0f0f0f0fu;
                unsigned a2=(l[j]>>4)&0x0f0f0f0fu, a3=(u[j]>>4)&0x0f0f0f0fu;
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                    : "+r"(dot[0]), "+r"(dot[1]), "+r"(dot[2]), "+r"(dot[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        float sg=__half2float(((const __half *)(wg+gate.scales))[at]);
        float og=__half2float(((const __half *)(wg+gate.biases))[at]);
        float su=__half2float(((const __half *)(wu+up.scales))[at]);
        float ou=__half2float(((const __half *)(wu+up.biases))[at]);
        #pragma unroll
        for (int j=0;j<2;j++) {
            float sum=float(sums[(k*2+j)*groups+g]);
            float v=__fadd_rn(float(dot[j]),__fmul_rn(og,sum));
            float w=__fadd_rn(float(dot[j+2]),__fmul_rn(ou,sum));
            acc[j]=__fadd_rn(acc[j],__fmul_rn(v,sg));
            acc[j+2]=__fadd_rn(acc[j+2],__fmul_rn(w,su));
        }
    }
    #pragma unroll
    for (int j=0;j<2;j++) {
        int t=k*2+j;
        float a=__fmul_rn(acc[j],steps[t]);
        float b=__fmul_rn(acc[j+2],steps[t]);
        out[t*gate.rows+row]=activation(a,b);
    }
}

template<class Job, class Activate>
static int run(cudaStream_t s, const unsigned char *bank, unsigned char *work,
               Job gate, Job up, Activate activation) {
    if (gate.batch!=8 || up.batch!=8 || gate.a16 || up.a16 || gate.rows%32 ||
        gate.cols%256 || gate.rows!=up.rows || gate.cols!=up.cols ||
        gate.input!=up.input || gate.sums!=up.sums || gate.steps!=up.steps ||
        ((reinterpret_cast<uintptr_t>(bank+gate.base+gate.values) |
          reinterpret_cast<uintptr_t>(bank+up.base+up.values) |
          reinterpret_cast<uintptr_t>(work+gate.input)) & 15u)) return -1;
    gated_panel<<<gate.rows/32,128,0,s>>>(bank,work,gate,up,activation);
    return cudaGetLastError()==cudaSuccess ? 0 : -1;
}
} // namespace salt_i8_pair
