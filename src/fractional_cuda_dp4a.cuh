#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

namespace salt_dp4a {
// Each 8-lane team loads one complete G256 weight group (32 codes/lane).
// Exchange only integer partials. Lane t receives the complete dot for
// token t and owns its FP32 fold for all groups in ascending order.
template<int Count>
__device__ __forceinline__ int exchange(int *v, int lane) {
    if constexpr (Count==1) return v[0];
    else {
        constexpr int bit=Count/2;
        #pragma unroll
        for(int i=0;i<bit;i++) {
            int keep=(lane&bit) ? v[i+bit] : v[i];
            int send=(lane&bit) ? v[i] : v[i+bit];
            v[i]=keep+__shfl_xor_sync(0xffffffffu,send,bit,8);
        }
        return exchange<bit>(v,lane);
    }
}

// Width 16 is an operator-only control: both groups of eight reuse each weight load.
template<int Width, int Tile, int Unroll, class Job>
__global__ void panel(const unsigned char *bank, unsigned char *work, Job p) {
    static_assert((Width>=3 && Width<=8) || Width==16);
    constexpr int N=Width<=4 ? 4 : 8, Parts=Width==16 ? 2 : 1;
    __shared__ int4 act[Parts*N][Tile][16];
    const unsigned char *w=bank+p.base;
    const int4 *x=(const int4 *)(work+p.input);
    const uint4 *weights=(const uint4 *)(w+p.values);
    const int *sums=(const int *)(work+p.sums);
    const float *steps=(const float *)(work+p.steps);
    int id=threadIdx.x, lane=id%8, row=(blockIdx.x*blockDim.x+id)/8;
    int groups=p.cols/256;
    float acc[Parts]={};
    for(int base=0;base<groups;base+=Tile) {
        if(base) __syncthreads();
        // Rearrange the raw signed activation bytes once per CTA.
        for(int i=id;i<Width*Tile*16;i+=blockDim.x) {
            int t=i/(16*Tile), j=i/16%Tile, k=i%16;
            if(base+j<groups) {
                int4 v=x[(t*groups+base+j)*16+k];
                act[t][j][(k&1)*8+k/2]=make_int4(__byte_perm(v.x,v.y,0x6420),__byte_perm(v.x,v.y,0x7531),
                                      __byte_perm(v.z,v.w,0x6420),__byte_perm(v.z,v.w,0x7531));
            }
        }
        __syncthreads();
        #pragma unroll Unroll
        for(int j=0;j<Tile && base+j<groups;j++) {
            int at=row*groups+base+j;
            uint4 a=weights[at*8+lane];
            unsigned data[]={a.x,a.y,a.z,a.w};
            #pragma unroll
            for(int part=0;part<Parts;part++) {
                int token=part*N+lane;
                int dot[N];
                #pragma unroll
                for(int t=0;t<N;t++) {
                    int d=0;
                    if(part*N+t<Width) {
                        #pragma unroll
                        for(int i=0;i<2;i++) {
                            int4 b=act[part*N+t][j][i*8+lane];
                            unsigned lo=data[i*2], hi=data[i*2+1];
                            d=__dp4a(int(lo&0x0f0f0f0f),b.x,d);
                            d=__dp4a(int((lo>>4)&0x0f0f0f0f),b.y,d);
                            d=__dp4a(int(hi&0x0f0f0f0f),b.z,d);
                            d=__dp4a(int((hi>>4)&0x0f0f0f0f),b.w,d);
                        }
                    }
                    dot[t]=d;
                }
                int total=exchange<N>(dot,lane);
                if constexpr (N==4) total+=__shfl_xor_sync(0xffffffffu,total,4,8);
                if(lane<N && token<Width) {
                    float scale=__half2float(((const __half *)(w+p.scales))[at]);
                    float off=__half2float(((const __half *)(w+p.biases))[at]);
                    float v=__fadd_rn(float(total),__fmul_rn(off,float(sums[token*groups+base+j])));
                    acc[part]=__fadd_rn(acc[part],__fmul_rn(v,scale));
                }
            }
        }
    }
    #pragma unroll
    for(int part=0;part<Parts;part++) {
        int t=part*N+lane;
        if(lane<N && t<Width) ((float *)(work+p.output))[t*p.rows+row]=__fmul_rn(acc[part],steps[t]);
    }
}

template<int Width, int Threads=128, int Tile=4, int Unroll=1, class Job>
static int launch(cudaStream_t s,const unsigned char *bank,unsigned char *work,Job p) {
    if(p.batch!=Width || p.a16 || p.rows%(Threads/8) || p.cols%256 ||
       ((uintptr_t(bank+p.base+p.values)|uintptr_t(work+p.input))&15u))return -1;
    panel<Width,Tile,Unroll><<<p.rows/(Threads/8),Threads,0,s>>>(bank,work,p);
    return cudaGetLastError()==cudaSuccess ? 0 : -1;
}

// Only called when capturing a target FFN, never for a prompt or draft.
template<class Job>
static int narrow(cudaStream_t s,const unsigned char *bank,unsigned char *work,Job p) {
    switch(p.batch) {
    case 3: return launch<3>(s,bank,work,p);
    case 4: return launch<4>(s,bank,work,p);
    case 5: return launch<5>(s,bank,work,p);
    case 6: return launch<6>(s,bank,work,p);
    case 7: return launch<7>(s,bank,work,p);
    case 8: return launch<8>(s,bank,work,p);
    default: return -1;
    }
}
} // namespace salt_dp4a
