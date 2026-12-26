// One signed integer product tile per quantization group. U4 codes fit
// positive int8; the dot bound is 256*15*127. Never reduce scaled groups.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp;
using namespace mpp::tensor_ops;

kernel void project_integer(device const uchar *bank [[buffer(0)]],
    device uchar *work [[buffer(1)]], constant Job &p [[buffer(2)]],
    uint2 block [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M=8, N=32, K=256;
    threadgroup int8_t weights[N*K], activations[M*K];
    threadgroup int32_t dots[M*N];
    constexpr auto desc=matmul2d_descriptor(M,N,K,false,true);
    matmul2d<desc,execution_simdgroups<4>> op;
    auto A=tensor(activations,extents<int,K,M>{},array<int,2>{1,K});
    auto B=tensor(weights,extents<int,K,N>{},array<int,2>{1,K});
    auto D=tensor(dots,extents<int,N,M>{},array<int,2>{1,N});
    device const uchar *w=bank+p.base;
    device const char *x=(device const char *)(work+p.input);
    device const int *sums=(device const int *)(work+p.sums);
    device const float *scale=(device const float *)(work+p.steps);
    device float *out=(device float *)(work+p.output);
    uint start=block.x*N, first=block.y*M, groups=p.cols/K;
    uint r=start+tid%N, token=first+tid/N;
    float acc[2]={};
    for (uint j=0; j<groups; j++) {
        for (uint i=tid;i<N*K/8;i+=128) {
            uint row=start+i/32;
            uint a=row<p.rows ? ((device const uint *)(w+p.values))[(row*groups+j)*32+i%32] : 0u;
            for (uint k=0;k<8;k++) weights[i*8+k]=int8_t((a>>(k*4))&15u);
        }
        for (uint i=tid;i<M*K;i+=128) {
            uint t=first+i/K;
            activations[i]=t<p.batch ? int8_t(x[(t*groups+j)*K+i%K]) : int8_t(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(A,B,D);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r<p.rows) {
            float a=float(((device const half *)(w+p.scales))[r*groups+j]);
            float b=float(((device const half *)(w+p.biases))[r*groups+j]);
            for (uint i=0;i<2;i++) if (token+i*4<p.batch) {
                float correction=b*float(sums[(token+i*4)*groups+j]);
                float product=(float(dots[tid+i*128])+correction)*a;
                acc[i]+=product;
            }
        }
    }
    for (uint i=0;i<2;i++) if (r<p.rows && token+i*4<p.batch)
        out[(token+i*4)*p.rows+r]=acc[i]*scale[token+i*4];
}

// Each SIMD group owns R*8 outputs over T*8 token rows. The operands
// are integer codes, not dequantized weights. Both inputs and products
// (<= 15*127) are exactly representable even in half. Each FP32 partial
// is bounded by 487680; no group correction enters the matrix operation.
// Apple SIMD32 8x8 layout: each lane carries two adjacent columns.
template<int R, int T> inline void reg_panel(device const uchar *bank,
        device uchar *work,constant Job &p,uint2 block,uint lane,uint sg) {
    device const uchar *w=bank+p.base;
    device const char *x=(device const char *)(work+p.input);
    device const int *sums=(device const int *)(work+p.sums);
    device const float *scale=(device const float *)(work+p.steps);
    device float *out=(device float *)(work+p.output);
    uint row=((lane>>1)&3) | ((lane>>2)&4), col=((lane<<1)&2) | ((lane>>1)&4);
    uint start=(block.x*4+sg)*(8*R), first=block.y*(8*T), groups=p.cols/256;
    if (start>=p.rows) return;
    float2 acc[R][T]={};
    for(uint j=0;j<groups;j++) {
        simdgroup_float8x8 d[R][T];
        for(int h=0;h<R;h++) for(int t=0;t<T;t++) d[h][t]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
        #pragma clang loop unroll_count(4)
        for(uint k=0;k<256;k+=8) {
            simdgroup_half8x8 a[R],b[T];
            for(int h=0;h<R;h++) {
                uint r=min(start+8*h+row,p.rows-1);
                uchar u=w[p.values+(r*groups+j)*128+(k+col)/2];
                a[h].thread_elements()[0]=half(u&15u);
                a[h].thread_elements()[1]=half(u>>4);
            }
            for(int t=0;t<T;t++) {
                uint token=first+8*t+col;
                for(uint v=0;v<2;v++) b[t].thread_elements()[v]=half(x[(min(token+v,p.batch-1)*groups+j)*256+k+row]);
            }
            for(int h=0;h<R;h++) for(int t=0;t<T;t++) simdgroup_multiply_accumulate(d[h][t],a[h],b[t],d[h][t]);
        }
        for(int h=0;h<R;h++) {
            uint r=start+8*h+row;
            uint at=min(r,p.rows-1)*groups+j;
            float a=float(((device const half *)(w+p.scales))[at]);
            float b=float(((device const half *)(w+p.biases))[at]);
            for(int t=0;t<T;t++) for(uint v=0;v<2;v++) {
                uint token=first+t*8+col+v;
                float correction=b*float(sums[min(token,p.batch-1)*groups+j]);
                float product=(d[h][t].thread_elements()[v]+correction)*a;
                acc[h][t][v]+=product;
            }
        }
    }
    for(int h=0;h<R;h++) for(int t=0;t<T;t++) for(uint v=0;v<2;v++) {
        uint r=start+8*h+row,token=first+8*t+col+v;
        if(r<p.rows && token<p.batch)out[token*p.rows+r]=acc[h][t][v]*scale[token];
    }
}

kernel void project_register8(device const uchar *bank [[buffer(0)]],
    device uchar *work [[buffer(1)]], constant Job &p [[buffer(2)]],
    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    reg_panel<2,1>(bank,work,p,block,lane,sg);
}

kernel void project_register16(device const uchar *bank [[buffer(0)]],
    device uchar *work [[buffer(1)]], constant Job &p [[buffer(2)]],
    uint2 block [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    reg_panel<2,2>(bank,work,p,block,lane,sg);
}
