#ifndef SALT_GPU_CUDA_Q4_PACKED_CUH
#define SALT_GPU_CUDA_Q4_PACKED_CUH

/* One warp per output, N complete contiguous input rows. The three
 * component addresses need not belong to a common resource. */
template<int N>
__device__ __forceinline__ void salt_q4_packed_rows(const unsigned char *values,
        const unsigned short *scales, const unsigned short *biases,
        const float *x, float *y, int rows, int cols) {
    int row=int(blockIdx.x*blockDim.x+threadIdx.x)/32,lane=threadIdx.x%32;
    x+=size_t(blockIdx.y)*N*cols;
    y+=size_t(blockIdx.y)*N*rows;
    if(row>=rows)return;
    size_t base=size_t(row)*cols;
    const unsigned char *codes=values+(base>>1);
    int group=int(base>>6),shift=4*(lane&1);
    float z[N]={};
    for(int j=0;j<cols;j+=64,++group,codes+=32){
        unsigned word=codes[lane];
        unsigned lo=__shfl_sync(~0u,word,lane>>1);
        unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
        float s=__uint_as_float(unsigned(scales[group])<<16);
        float b=__uint_as_float(unsigned(biases[group])<<16);
        float w0=__fadd_rn(__fmul_rn(float((lo>>shift)&15u),s),b);
        float w1=__fadd_rn(__fmul_rn(float((hi>>shift)&15u),s),b);
        #pragma unroll
        for(int t=0;t<N;t++){
            z[t]=__fadd_rn(z[t],__fmul_rn(w0,x[t*cols+j+lane]));
            z[t]=__fadd_rn(z[t],__fmul_rn(w1,x[t*cols+j+32+lane]));
        }
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z[t],4*j+(lane&3)));
        float pair=__fadd_rn(sum,__shfl_sync(~0u,sum,2+(lane&1)));
        float result=__fadd_rn(pair,__shfl_sync(~0u,pair,1));
        if(!lane)y[t*rows+row]=result;
    }
}
#endif
