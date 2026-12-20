#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <initializer_list>
#include "device.h"
#include "router_topk.h"
namespace exact {
#define SALT_BITMATH_EMBEDDED 1
#define SALT_BITMATH_API static __device__
#define SALT_BITMATH_LOCAL static __device__
#include "bitmath.c"
}
using namespace exact;
using byte=unsigned char;
constexpr int X=Q4_SPEC_WIDTH, DC=Q4_CUDA_CONTEXT+X;
constexpr int B=192,H=2048,W=8192,V=248320,K=8,F=512,LIN=128*128*32+3*W;
struct Input {
    int n,pos,bank,prefill,id[B];
    Q4TokenRowSeat draft[2],token[B];
    Q4PleRowSeat ple[B][Q4_PLE_TABLES];
};
struct Work {
    Input in; Done out;
    Q4BinSourceBook book; Q4PleHashPlan hash; Q4StatePlan plan;
    float state[B*W],branches[B*W],norm[B*W],mixed[B*H],branch[B*H];
    float down[B*260],act[B*256],up[B*W],inj[B*4],gated[B*4096],logits[X*V];
    float tmp[B*W],z[B*4096],a[B*32],b[B*32],qkv[B*W];
    float key[B*512],value[B*512],idx[B*640];
    float scores[B*256],gate[B*K*F],other[B*K*F],expert[B*K*H],shared[B*H],sw[B];
    Q4RouterChoice route[B];
    // Bank 0 is the canonical allocation. Parent plus X distinct causal prefixes.
    float next[X][30][LIN]; unsigned altple[X][9*W+5];
    byte *live;
    float features[B*5*H],draftK[5*DC*256],draftV[5*DC*256];
    int stripe[(X-1)*256*16],shortlist[(X-1)*16];
};
struct Device {
    SeatJob *job,*device_job;
    byte *seats,*device_seats;
    size_t seat_bytes,rolling; byte *dense; unsigned retained;
    Work *w; byte *live,*weight; size_t bytes,total; int bank;
    cudaStream_t s; cudaGraphExec_t graph[X]; cudaGraph_t capture[X];
    int published,draft_end,side_fd=-1; bool stream_side;
    const Q4BinSourceBook *book; const Q4StatePlan *p;
    Input *input; Done *result;
};
#define CHECK(x) do {cudaError_t rc_=(x);if(rc_!=cudaSuccess){fprintf(stderr,"CUDA:%d %s\n",__LINE__,cudaGetErrorString(rc_));return -1;}}while(0)
#define D __device__ __forceinline__
#define G static __global__ void
#define iX int(blockIdx.x*blockDim.x+threadIdx.x)
D float bf(const byte *p,int j){return __uint_as_float(unsigned(((const unsigned short*)p)[j])<<16);}
D float sig(float x){return 1.f/(1.f+salt_expf(-x));}
D float silu(float x){return x/(1.f+salt_expf(-x));}
D float ordered(const float *x,int n){
    float s=0;
    #pragma unroll 8
    for(int j=0;j<n;j++)s=__fadd_rn(s,x[j]);
    return s;
}
struct Aff {const byte *v,*s,*b; const SeatJob *job;};
constexpr size_t job_bytes=Q4_TEXT_LAYERS*sizeof(SeatJob);
D Aff atSeat(Aff a,int id){
    size_t off=a.job->offset[id];
    return {a.v+off,a.s+off,a.b+off,nullptr};
}
__host__ D Aff aff(const Q4BinAffine &x){return {x.values.data,x.scales.data,x.biases.data};}
D float val(Aff a,size_t i){return __fadd_rn(__fmul_rn(float((a.v[i>>1]>>((i&1)*4))&15),bf(a.s,i>>6)),bf(a.b,i>>6));}
// One warp owns a row, preserving the 32 CPU accumulation positions.
G proj(Aff a,const float *x,float *y,int rows,int cols,const Q4RouterChoice *choices,int down){
    int row=iX/32,lane=threadIdx.x%32,t=blockIdx.y;
    if(row>=rows)return;
    size_t base=size_t(row)*cols;
    if(choices){if(a.job->failed)return;a=atSeat(a,choices[t/K].expert[t%K]);x+=(down?t:t/K)*cols;}
    else x+=t*cols;
    float z=0;
    #pragma unroll 2
    for(int j=lane;j<cols;j+=32)z=__fadd_rn(z,__fmul_rn(val(a,base+j),x[j]));
    float sum=0;
    #pragma unroll
    for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z,4*j+(lane&3)));
    float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
    float result=pair+__shfl_sync(~0u,pair,1);
    if(!lane)y[t*rows+row]=result;
}
G packedGroup(Aff a,const float *x,float *y,int rows,int cols,const Q4RouterChoice *choices,int down){
    int row=iX/32,lane=threadIdx.x%32,t=blockIdx.y;
    if(row>=rows)return;
    size_t base=size_t(row)*cols;
    if(choices){if(a.job->failed)return;a=atSeat(a,choices[t/K].expert[t%K]);x+=(down?t:t/K)*cols;}
    else x+=t*cols;
    const byte *codes=a.v+(base>>1);
    int group=int(base>>6),shift=4*(lane&1);
    float z=0;
    #pragma unroll 4
    for(int j=0;j<cols;j+=64,++group,codes+=32){
        // Lane u supplies both nibbles of byte u to the owning column streams.
        unsigned word=codes[lane];
        unsigned lo=__shfl_sync(~0u,word,lane>>1);
        unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
        float s=bf(a.s,group),b=bf(a.b,group);
        float w0=__fadd_rn(__fmul_rn(float((lo>>shift)&15u),s),b);
        float w1=__fadd_rn(__fmul_rn(float((hi>>shift)&15u),s),b);
        z=__fadd_rn(z,__fmul_rn(w0,x[j+lane]));
        z=__fadd_rn(z,__fmul_rn(w1,x[j+32+lane]));
    }
    float sum=0;
    #pragma unroll
    for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z,4*j+(lane&3)));
    float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
    float result=pair+__shfl_sync(~0u,pair,1);
    if(!lane)y[t*rows+row]=result;
}
// X8 routed TARGET: a leader owns one or two jobs for this expert. Keep
// separate packedGroup streams; down reads per-rank activations, not mixed.
template<int C, int N>
D void pairDot(Aff a,const float *x,float *y,int expert,int t,int u){
    constexpr int R=C==H?F:H;
    int row=iX/32,lane=threadIdx.x%32,shift=4*(lane&1);
    const int job[2]={t,u};
    size_t base=(size_t(expert)*R+row)*C;
    const byte *codes=a.v+(base>>1);
    int group=int(base>>6);
    float z[N]={};
    #pragma unroll 4
    for(int j=0;j<C;j+=64,++group,codes+=32){
        unsigned word=codes[lane];
        unsigned lo=__shfl_sync(~0u,word,lane>>1);
        unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
        float s=bf(a.s,group),b=bf(a.b,group);
        float w0=__fadd_rn(__fmul_rn(float((lo>>shift)&15u),s),b);
        float w1=__fadd_rn(__fmul_rn(float((hi>>shift)&15u),s),b);
        #pragma unroll
        for(int i=0;i<N;i++){
            int k=(C==H?job[i]/K:job[i])*C+j+lane;
            z[i]=__fadd_rn(z[i],__fmul_rn(w0,x[k]));
            z[i]=__fadd_rn(z[i],__fmul_rn(w1,x[k+32]));
        }
    }
    #pragma unroll
    for(int i=0;i<N;i++){
        float sum=0;
        #pragma unroll
        for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z[i],4*j+(lane&3)));
        float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
        float result=pair+__shfl_sync(~0u,pair,1);
        if(!lane)y[job[i]*R+row]=result;
    }
}
template<int C>
G packedPairs(Aff a,const float *x,float *y,const float *jobs){
    int t=blockIdx.y,code=int(jobs[t]);
    if(code<0 || a.job->failed)return;
    a=atSeat(a,code>>7);
    int u=(code&127)-1;
    if(u<0)pairDot<C,1>(a,x,y,0,t,t);
    else pairDot<C,2>(a,x,y,0,t,u);
}
// Dense TARGET: one warp unpacks each weight once across N causal rows.
// The reduction and order within each row match packedGroup exactly.
template<int N>
G packedRows(Aff a,const float *x,float *y,int rows,int cols){
    int row=iX/32,lane=threadIdx.x%32;
    x+=size_t(blockIdx.y)*N*cols;
    y+=size_t(blockIdx.y)*N*rows;
    if(row>=rows)return;
    size_t base=size_t(row)*cols;
    const byte *codes=a.v+(base>>1);
    int group=int(base>>6),shift=4*(lane&1);
    float z[N]={};
    for(int j=0;j<cols;j+=64,++group,codes+=32){
        unsigned word=codes[lane];
        unsigned lo=__shfl_sync(~0u,word,lane>>1);
        unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
        float s=bf(a.s,group),b=bf(a.b,group);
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
        float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
        float result=pair+__shfl_sync(~0u,pair,1);
        if(!lane)y[t*rows+row]=result;
    }
}
G mixTile(Aff a,const float *x,float *y){
    x+=blockIdx.y*W;y+=blockIdx.y*gridDim.x;
    constexpr int producers=8, tile=128*producers;
    __shared__ float terms[tile];
    int row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int shift=4*(lane&1);
    float z=0;
    for(int start=0;start<W;start+=tile){
        #pragma unroll
        for(int q=warp;q<tile/64;q+=producers){
            int j=start+64*q,group=(row*W+j)/64;
            const byte *codes=a.v+group*32;
            // Lane u supplies both nibbles of byte u to the owning column streams.
            unsigned word=codes[lane];
            unsigned lo=__shfl_sync(~0u,word,lane>>1);
            unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
            float s=bf(a.s,group),b=bf(a.b,group);
            float w0=__fadd_rn(__fmul_rn(float((lo>>shift)&15u),s),b);
            float w1=__fadd_rn(__fmul_rn(float((hi>>shift)&15u),s),b);
            terms[q*64+lane]=__fmul_rn(w0,x[j+lane]);
            terms[q*64+32+lane]=__fmul_rn(w1,x[j+32+lane]);
        }
        __syncthreads();
        if(!warp){
            #pragma unroll
            for(int k=lane;k<tile;k+=32)z=__fadd_rn(z,terms[k]);
        }
        __syncthreads();
    }
    if(warp)return;
    float sum=0;
    #pragma unroll
    for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z,4*j+(lane&3)));
    float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
    float result=pair+__shfl_sync(~0u,pair,1);
    if(!lane)y[row]=result;
}
G shortTile(Aff a,const float *x,float *y){
    x+=blockIdx.y*H;y+=blockIdx.y*gridDim.x;
    constexpr int producers=8, tile=H;
    __shared__ float terms[tile];
    int row=blockIdx.x,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int shift=4*(lane&1);
    float z=0;
    for(int start=0;start<H;start+=tile){
        #pragma unroll
        for(int q=warp;q<tile/64;q+=producers){
            int j=start+64*q,group=(row*H+j)/64;
            const byte *codes=a.v+group*32;
            // Lane u supplies both nibbles of byte u to the owning column streams.
            unsigned word=codes[lane];
            unsigned lo=__shfl_sync(~0u,word,lane>>1);
            unsigned hi=__shfl_sync(~0u,word,16+(lane>>1));
            float s=bf(a.s,group),b=bf(a.b,group);
            float w0=__fadd_rn(__fmul_rn(float((lo>>shift)&15u),s),b);
            float w1=__fadd_rn(__fmul_rn(float((hi>>shift)&15u),s),b);
            terms[q*64+lane]=__fmul_rn(w0,x[j+lane]);
            terms[q*64+32+lane]=__fmul_rn(w1,x[j+32+lane]);
        }
        __syncthreads();
        if(!warp){
            #pragma unroll
            for(int k=lane;k<tile;k+=32)z=__fadd_rn(z,terms[k]);
        }
        __syncthreads();
    }
    if(warp)return;
    float sum=0;
    #pragma unroll
    for(int j=0;j<8;j++)sum=__fadd_rn(sum,__shfl_sync(~0u,z,4*j+(lane&3)));
    float pair=sum+__shfl_sync(~0u,sum,2+(lane&1));
    float result=pair+__shfl_sync(~0u,pair,1);
    if(!lane)y[row]=result;
}
G expand(Work *w){int j=iX,t=j/W;w->state[j]=w->mixed[t*H+j%H];}
template<class Row> D Aff selectedRow(const Row &row){
    return {(const byte*)row.values,(const byte*)row.scales,(const byte*)row.biases,nullptr};
}
G embed(Work *w){int j=iX;w->mixed[j]=val(selectedRow(w->in.token[j/H]),j%H);}
// Parallel square production, one ascending add chain per stream.
G rms(const float *x,float *y,const byte *gain){
    __shared__ float terms[H],inv;
    int b=blockIdx.x*H,i=threadIdx.x;
    #pragma unroll
    for(int j=i;j<H;j+=256)terms[j]=x[b+j]*x[b+j];
    __syncthreads();
    if(!i)inv=salt_rsqrtf(ordered(terms,H)/float(H)+1e-6f);
    __syncthreads();
    for(int j=i;j<H;j+=256)y[b+j]=(x[b+j]*inv)*bf(gain,(b+j)%W);
}
G mixAct(Work *w,int stride){int i=iX; w->act[i]=silu(w->down[i/256*stride+i%256]/4.f);}
G mixEnd(Work *w,int stride){
    int i=iX,t=i/H,j=i%H;float s=0;
    for(int a=0;a<4;a++){int r=t*W+a*H+j;s+=sig(w->up[r])*w->norm[r];}
    w->mixed[i]=s/4.f;
    if(j<4 && stride==260)w->inj[t*4+j]=2.f*sig(w->down[t*260+256+j]/4.f);
    if(!i)w->out.mix++;
}
G inject(Work *w,const float *x,float *y,int last){int i=iX;y[i]=x[i]+w->branch[i/W*H+i%H]*w->inj[i/H];if(!i && last)w->out.layers++;}
D unsigned *ple(Work *w,int bank){return bank?w->altple[bank-1]:(unsigned*)(w->live+w->plan.ple_conv_offset);}
G ngram(Work *w){
    int t=blockIdx.x,h=blockIdx.y,i=threadIdx.x;
    auto m=ple(w,w->in.bank)+9*W;
    w->mixed[t*H+h*128+i]=val(selectedRow(w->in.ple[t][h]),i);
    if(!t&&!h&&!i && (m[0]!=unsigned(w->in.pos%9)||m[1]!=unsigned(w->in.pos)||m[2]))atomicOr(&w->out.error,1u);
}
G pleGate(Work *w){
    __shared__ float a[H],b[H],inv1,inv2,gate;
    int off=blockIdx.x*H,i=threadIdx.x;
    auto &src=w->book.trunk[1].ple;
    for(int j=i;j<H;j+=256){float k=w->up[off+j],q=w->state[off+j];a[j]=k*k;b[j]=q*q;}
    __syncthreads();
    if(!i){inv1=salt_rsqrtf(ordered(a,H)/H+1e-6f);inv2=salt_rsqrtf(ordered(b,H)/H+1e-6f);}
    __syncthreads();
    for(int j=i;j<H;j+=256){int r=off+j;float k=w->up[r]*inv1*bf(src.norm_key.data,r%W);float q=w->state[r]*inv2*bf(src.norm_query.data,r%W);a[j]=k*q;}
    __syncthreads();
    if(!i){float d=ordered(a,H)/salt_sqrtf(float(H));float root=salt_sqrtf(fmaxf(fabsf(d),1e-6f));gate=sig(d<0?-root:d>0?root:0);}
    __syncthreads();
    for(int j=i;j<H;j+=256)w->tmp[off+j]=gate*w->branch[off/W*H+j];
}
// PREFILL needs only its final state. TARGET writes every active prefix.
D int seat(Work *w,int depth){return (w->in.bank+depth)%(X+1);}
G pleConv(Work *w){
    int j=iX,n=w->in.n,pos=w->in.pos;
    unsigned *old=ple(w,w->in.bank);
    for(int t=0;t<n;t++){
        float sum=0;
        for(int k=0;k<4;k++){
            int r=t+3*k-9;
            float v=r<0?((float*)old)[(pos+r+9)%9*W+j]:w->norm[r*W+j];
            sum+=v*bf(w->book.trunk[1].ple.conv.data,j*4+k);
        }
        int at=t*W+j;w->state[at]=w->state[at]+(w->tmp[at]+silu(sum));
    }
    for(int depth=w->in.prefill?n:1;depth<=n;depth++){
        unsigned *next=ple(w,seat(w,w->in.prefill?1:depth));
        for(int k=0;k<9;k++){
            int t=depth-1-(pos+depth-1-k+9)%9;
            ((float*)next)[k*W+j]=t<0?((float*)old)[k*W+j]:w->norm[t*W+j];
        }
        if(!j){unsigned *m=next+9*W,eos=w->hash.eos_token;
            m[0]=(pos+depth)%9;m[1]=pos+depth;m[2]=0;m[3]=w->in.id[depth-1];
            m[4]=m[3]==eos?eos:depth>1?w->in.id[depth-2]:pos?old[9*W+3]:eos;
            w->out.ple=1;
        }
    }
}

D float *linear(Work *w,int l,int bank){return bank?w->next[bank-1][l-l/4]:(float*)(w->live+w->plan.matrix_offset[l]);}
G conv(Work *w,int l){
    int i=iX,j=i%W,t=i/W;
    auto &d=w->book.trunk[l].delta;
    float *past=linear(w,l,w->in.bank)+128*128*32;
    float sum=0;
    for(int k=0;k<4;k++){
        int r=t+k-3;float v=r<0?past[(r+3)*W+j]:w->qkv[r*W+j];
        sum+=v*bf(d.conv.data,4*j+k);
    }
    w->tmp[i]=silu(sum);
    if(!t){
        for(int depth=w->in.prefill?w->in.n:1;depth<=w->in.n;depth++){
            float *dest=linear(w,l,seat(w,w->in.prefill?1:depth))+128*128*32;
            for(int k=0;k<3;k++){
                int r=depth+k-3;dest[k*W+j]=r<0?past[(r+3)*W+j]:w->qkv[r*W+j];
            }
        }
        if(!j)w->out.delta++;
    }
    if(j<32){int k=t*32+j;float dt=w->a[k]+bf(d.dt_bias.data,j);
        float sp=dt>0?dt+salt_log1pf(salt_expf(-dt)):salt_log1pf(salt_expf(dt));
        w->a[k]=salt_expf(-(salt_expf(bf(d.a_log.data,j))*sp));w->b[k]=sig(w->b[k]);}
}
G unit(Work *w){
    int j=threadIdx.x,h=blockIdx.x%32,t=blockIdx.x/32;float *x=w->tmp+t*W+h*128;
    __shared__ float sq[128],inv;
    float v=x[j];sq[j]=v*v;__syncthreads();
    if(!j)inv=salt_rsqrtf(ordered(sq,128)/128.f+1e-6f);
    __syncthreads();x[j]=(h<16?1.f/128:salt_rsqrtf(128.f))*(v*inv);
}
// A column is independent; keep it in registers through the causal batch.
G recur(Work *w,int l){
    int j=iX%128,h=iX/128,off=h*128*128+j;
    float *past=linear(w,l,w->in.bank)+off;
    float m[128];
    #pragma unroll
    for(int k=0;k<128;k++)m[k]=past[k*128];
    for(int t=0;t<w->in.n;t++){
        float *q=w->tmp+t*W+h/2*128,*key=q+H;
        float d=0,y=0,decay=w->a[t*32+h];
        #pragma unroll
        for(int k=0;k<128;k++){m[k]*=decay;d+=m[k]*key[k];}
        int idx=t*4096+h*128+j;d=(w->tmp[t*W+4096+h*128+j]-d)*w->b[t*32+h];
        #pragma unroll
        for(int k=0;k<128;k++){m[k]+=key[k]*d;y+=m[k]*q[k];}
        w->gated[idx]=y;
        if(!w->in.prefill || t+1==w->in.n){
            float *dest=linear(w,l,seat(w,w->in.prefill?1:t+1))+off;
            #pragma unroll
            for(int k=0;k<128;k++)dest[k*128]=m[k];
        }
    }
}
G gateNorm(Work *w,const byte *norm){
    int j=threadIdx.x,i=iX;__shared__ float sq[128],inv;float v=w->gated[i];
    sq[j]=v*v;__syncthreads();if(!j)inv=salt_rsqrtf(ordered(sq,128)/128.f+1e-6f);
    __syncthreads();w->gated[i]=sig(w->z[i])*((v*inv)*bf(norm,j));
}
G transform(Work *w,int l){
    int j=threadIdx.x,h=blockIdx.x%18,t=blockIdx.x/18,pos=w->in.pos+t;
    auto &a=w->book.trunk[l].attention;
    float v=h<16?w->qkv[t*W+h*512+j]:w->key[t*512+(h-16)*256+j];
    __shared__ float x[256],inv;
    x[j]=v*v;__syncthreads();if(!j)inv=salt_rsqrtf(ordered(x,256)/256.f+1e-6f);
    __syncthreads();x[j]=v*inv*bf(h<16?a.q_norm.data:a.k_norm.data,j);__syncthreads();
    if(j<32){float angle=float(pos)*salt_powf(1e7f,-float(2*j)/64.f),c=salt_cosf(angle),s=salt_sinf(angle);
        float a=x[j],b=x[j+32];x[j]=a*c-b*s;x[j+32]=b*c+a*s;}
    __syncthreads();
    if(h<16)w->tmp[t*4096+h*256+j]=x[j];
    else {
        int r=(h-16)*256+j;
        ((float*)(w->live+w->plan.key_offset[l]))[pos*512+r]=x[j];
        ((float*)(w->live+w->plan.value_offset[l]))[pos*512+r]=w->value[t*512+r];
        if(r<128)((float*)(w->live+w->plan.index_key_offset[l]))[pos*128+r]=w->idx[t*640+512+r];
    }
    if(!blockIdx.x&&!j)w->out.attention++;
}
G attend(Work *w,int l){
    int j=threadIdx.x,h=blockIdx.x%16,t=blockIdx.x/16,n=w->in.pos+t+1;
    float *key=(float*)(w->live+w->plan.key_offset[l])+h/8*256;
    float *value=(float*)(w->live+w->plan.value_offset[l])+h/8*256;
    __shared__ float q[256],scores[Q4_CUDA_CONTEXT],mx,den;
    q[j]=w->tmp[iX];__syncthreads();
    for(int r=j;r<n;r+=256){float s=0;
        #pragma unroll 8
        for(int i=0;i<256;i++)s+=q[i]*key[r*512+i];
        scores[r]=s*(1.f/salt_sqrtf(256.f));}
    __syncthreads();if(!j){float m=scores[0];for(int r=1;r<n;r++)if(scores[r]>m)m=scores[r];mx=m;}
    __syncthreads();for(int r=j;r<n;r+=256)scores[r]=salt_expf(scores[r]-mx);
    __syncthreads();if(!j){den=ordered(scores,n);if(!(den>0))atomicOr(&w->out.error,2u);}
    // Reuse the exact rounded probability across value dimensions. No reciprocal.
    __syncthreads();
    for(int r=j;r<n;r+=256)scores[r]=__fdiv_rn(scores[r],den);
    __syncthreads();float y=0;
    for(int r=0;r<n;r++)y=__fadd_rn(y,__fmul_rn(scores[r],value[r*512+j]));
    w->gated[iX]=y*sig(w->qkv[t*W+h*512+256+j]);
}
G router(Work *w,const byte *weights){
    int t=blockIdx.y,h=iX/8,j=threadIdx.x%8;float a=0;
    #pragma unroll 8
    for(int i=j;i<H;i+=8)a+=bf(weights,h*H+i)*w->mixed[t*H+i];
    a+=__shfl_down_sync(~0u,a,2,8);a+=__shfl_down_sync(~0u,a,4,8);a+=__shfl_down_sync(~0u,a,1,8);
    if(!j)w->scores[t*256+h]=a+0.f;
}
D void best(float &v,int &id){
    for(int k=16;k;k/=2){float x=__shfl_xor_sync(~0u,v,k);int y=__shfl_xor_sync(~0u,id,k);
        if(x>v || (x==v&&y<id)){v=x;id=y;}}
}
G top(Work *w){
    int t=blockIdx.x,j=threadIdx.x;float a[8];auto &r=w->route[t];
    for(int i=0;i<8;i++){a[i]=w->scores[t*256+i*32+j];if(!isfinite(a[i]))atomicOr(&w->out.error,4u);}
    float mx=0,e[8];double sum=0;
    for(int k=0;k<8;k++){
        float v=-INFINITY;int id=0;
        for(int i=0;i<8;i++)if(a[i]>v){v=a[i];id=i*32+j;}
        best(v,id);if(!k)mx=v;
        for(int i=0;i<8;i++)if(i*32+j==id)a[i]=-INFINITY;
        if(!j){r.expert[k]=id;e[k]=salt_expf(v-mx);sum+=double(e[k]);}
    }
    if(!j)for(int k=0;k<8;k++)r.weight[k]=float(double(e[k])/sum);
}
// One bit per canonical (row,rank) in each expert's mask. Even occurrence
// ranks take the next set bit, leaving an odd tail as a singleton. Reuse
// dead router scores after top: -1 follower, else expert*128 + mate+1.
G pairCensus(Work *w,int l){
    __shared__ unsigned long long mask[256];
    int lane=threadIdx.x;
    for(int e=lane;e<256;e+=32)mask[e]=0;
    __syncwarp();
    for(int i=lane;i<64;i+=32)atomicOr(mask+w->route[i/K].expert[i%K],1ull<<i);
    __syncwarp();
    unsigned unique=0;
    for(int i=lane;i<64;i+=32){
        int e=w->route[i/K].expert[i%K];
        unsigned long long bits=mask[e],bit=1ull<<i,prior=bits&(bit-1);
        unique+=__popc(__ballot_sync(~0u,!prior));
        int mate=__ffsll(bits&~(prior|bit));
        w->scores[i]=(__popcll(prior)&1)?-1.f:float(e*128+mate);
    }
    if(!lane)w->out.unique[l]=unique;
}
G census(Work *w,int l){
    __shared__ unsigned mask[8];int j=threadIdx.x;if(j<8)mask[j]=0;__syncthreads();
    for(int i=j;i<w->in.n*K;i+=32){unsigned u=w->route[i/K].expert[i%K];atomicOr(mask+(u>>5),1u<<(u&31));}
    __syncthreads();if(!j){unsigned n=0;for(int i=0;i<8;i++)n+=__popc(mask[i]);w->out.unique[l]=n;}
}
G activate(Work *w){int i=iX;float v=w->gate[i];w->gate[i]=(v*sig(v))*w->other[i];}
G combine(Work *w){int i=iX,t=i/H;float s=0;
    for(int k=0;k<K;k++)s+=w->route[t].weight[k]*w->expert[(t*K+k)*H+i%H];
    w->branch[i]=s+sig(w->sw[t])*w->shared[i];}
G pick(Work *w){
    __shared__ float scores[32];__shared__ int ids[32];int j=threadIdx.x;float v=-INFINITY;int id=V;
    for(int i=j;i<V;i+=1024){float x=w->logits[blockIdx.x*V+i];if(!isfinite(x))atomicOr(&w->out.error,8u);if(x>v){v=x;id=i;}}
    best(v,id);if(!(j%32)){scores[j/32]=v;ids[j/32]=id;}__syncthreads();
    if(j<32){v=scores[j];id=ids[j];best(v,id);if(!j){w->out.selected[blockIdx.x]=id;
        if(!blockIdx.x){w->out.rows=w->in.n;w->out.position=w->in.pos+w->in.n;}}}
}

G flashTap(Work *w,int tap){int i=iX;w->features[(i/H*5+tap)*H+i%H]=w->mixed[i];}
static int encode(Device *d,const SaltTextTokenCell &c,int n,bool decode=false){
    auto *w=d->w;auto s=d->s;int l=c.layer;auto &b=*d->book;auto &x=b.trunk[l<0?0:l];
    auto resolve=[&]()->int{
        SeatJob *j=d->job+l;
        CHECK(cudaMemcpyAsync(j->choice,w->route,n*sizeof(Q4RouterChoice),cudaMemcpyDeviceToHost,s));
        CHECK(cudaLaunchHostFunc(s,q4_service_seats,j));
        return 0;
    };
    auto mm=[&](const Q4BinAffine &a,const float *input,float *out,int cnt,int routed=0){
        int r=a.values.shape[a.values.rank-2],k=a.values.shape[a.values.rank-1]*8;
        Aff source=aff(a);
        if(routed){
            int p=int(&a-b.layer[l]);auto seg=b.expert_seat[p];
            source={d->device_seats+seg[0].offset,d->device_seats+seg[1].offset,
                    d->device_seats+seg[2].offset,d->device_job+l};
        }
        // PREFILL only: eight independent rows share one packed weight stream.
        if(!decode && !routed && cnt>=8 && cnt%8==0 && k%64==0){
            packedRows<8><<<dim3((r+7)/8,cnt/8),256,0,s>>>(aff(a),input,out,r,k);
            return;
        }
        if(!decode && k%64==0){
            packedGroup<<<dim3((r+7)/8,cnt),256,0,s>>>(source,input,out,r,k,routed?w->route:nullptr,routed==2);
            return;
        }
        if(decode && !routed && k==H && (r==1 || r==32)){
            shortTile<<<dim3(r,cnt),256,0,s>>>(aff(a),input,out);
            return;
        }
        if(decode && !routed && k==W && (r==260 || r==256)){
            mixTile<<<dim3(r,cnt),256,0,s>>>(aff(a),input,out);
            return;
        }
        if(decode && !routed && cnt>1 && k%64==0){
            switch(cnt){
            case 2:packedRows<2><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 3:packedRows<3><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 4:packedRows<4><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 5:packedRows<5><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 6:packedRows<6><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 7:packedRows<7><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            case 8:packedRows<8><<<(r+7)/8,256,0,s>>>(aff(a),input,out,r,k);return;
            }
        }
        if(decode && n==8 && cnt==8*K && routed==1 && k==H && r==F){
            packedPairs<H><<<dim3(F/8,cnt),256,0,s>>>(source,input,out,w->scores);
            return;
        }
        if(decode && n==8 && cnt==8*K && routed==2 && k==F && r==H){
            packedPairs<F><<<dim3(H/8,cnt),256,0,s>>>(source,input,out,w->scores);
            return;
        }
        if(decode && k%64==0){
            packedGroup<<<dim3((r+7)/8,cnt),256,0,s>>>(source,input,out,r,k,routed?w->route:nullptr,routed==2);
            return;
        }
        proj<<<dim3((r+7)/8,cnt),256,0,s>>>(source,input,out,r,k,routed?w->route:nullptr,routed==2);
    };
    auto tip=[&](cudaGraphNode_t *node)->int{
        cudaStreamCaptureStatus status;
        const cudaGraphNode_t *deps=nullptr;
        size_t count=0;
        CHECK(cudaStreamGetCaptureInfo(s,&status,nullptr,nullptr,&deps,nullptr,&count));
        if(status!=cudaStreamCaptureStatusActive || count!=1 || !deps)return -1;
        *node=deps[0];
        return 0;
    };
    // At capture, give the four independent readers the same predecessor.
    // Copy each handle before the next stream operation invalidates the list.
    auto group=[&](const Q4BinAffine &p0,float *y0,const Q4BinAffine &p1,float *y1,
                   const Q4BinAffine &p2,float *y2,const Q4BinAffine &p3,float *y3)->int{
        if(!decode){
            mm(p0,w->mixed,y0,n);mm(p1,w->mixed,y1,n);
            mm(p2,w->mixed,y2,n);mm(p3,w->mixed,y3,n);
            return 0;
        }
        cudaGraphNode_t parent,outputs[4];
        if(tip(&parent))return -1;
        const Q4BinAffine *p[]={&p0,&p1,&p2,&p3};
        float *y[]={y0,y1,y2,y3};
        for(int j=0;j<4;j++){
            if(j)CHECK(cudaStreamUpdateCaptureDependencies(s,&parent,nullptr,1,cudaStreamSetCaptureDependencies));
            mm(*p[j],w->mixed,y[j],n);
            if(tip(&outputs[j]))return -1;
        }
        CHECK(cudaStreamUpdateCaptureDependencies(s,outputs,nullptr,4,cudaStreamSetCaptureDependencies));
        return 0;
    };
    auto mix=[&](const Q4HyperSource &a,float *v,int rows,int stride){
        rms<<<4*rows,256,0,s>>>(v,w->norm,a.norm.data);
        mm(a.mix_down,w->norm,w->down,rows);mixAct<<<rows,256,0,s>>>(w,stride);
        mm(a.mix_up,w->act,w->up,rows);mixEnd<<<rows*8,256,0,s>>>(w,stride);
    };
    switch(c.kind){
    case SALT_TEXT_TOKEN_EMBED:embed<<<n*8,256,0,s>>>(w);break;
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:
        if(unsigned(l)>=d->retained){CHECK(cudaLaunchHostFunc(s,q4_service_dense,d->job+l));}
        break;
    case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT:break;
    case SALT_TEXT_TOKEN_MODEL_OP:switch(c.unit){
        case Q4_TOKEN_HYPER_EXPAND:expand<<<n*32,256,0,s>>>(w);break;
        case Q4_TOKEN_PLE:
            ngram<<<dim3(n,16),128,0,s>>>(w);
            mm(x.ple.key,w->mixed,w->up,n);mm(x.ple.value,w->mixed,w->branch,n);
            pleGate<<<4*n,256,0,s>>>(w);rms<<<4*n,256,0,s>>>(w->tmp,w->norm,x.ple.norm_conv.data);
            pleConv<<<32,256,0,s>>>(w);break;
        case Q4_TOKEN_ATTENTION_MIX:
            mix(x.attention_hyper,w->state,n,260);
            if(l>=20 && l<=36 && !(l%4))flashTap<<<n*8,256,0,s>>>(w,(l-20)/4);
            break;
        case Q4_TOKEN_DELTA_NET:{auto &a=x.delta;
            if(group(a.qkv,w->qkv,a.a,w->a,a.b,w->b,a.z,w->z))return -1;
            conv<<<32*n,256,0,s>>>(w,l);unit<<<32*n,128,0,s>>>(w);
            recur<<<128,32,0,s>>>(w,l);gateNorm<<<n*32,128,0,s>>>(w,a.norm.data);
            mm(a.output,w->gated,w->branch,n);break;}
        case Q4_TOKEN_QSA:{auto &a=x.attention;
            if(group(a.q,w->qkv,a.k,w->key,a.v,w->value,a.index_qk,w->idx))return -1;
            transform<<<18*n,256,0,s>>>(w,l);attend<<<16*n,256,0,s>>>(w,l);mm(a.output,w->gated,w->branch,n);break;}
        case Q4_TOKEN_ATTENTION_INJECT:inject<<<n*32,256,0,s>>>(w,w->state,w->branches,0);break;
        case Q4_TOKEN_MOE_MIX:mix(x.mlp_hyper,w->branches,n,260);break;
        case Q4_TOKEN_MOE_INJECT:inject<<<n*32,256,0,s>>>(w,w->branches,w->state,1);break;
        case Q4_TOKEN_FINAL_MIX:mix(b.final_hyper,w->state+(decode?0:(n-1)*W),decode?n:1,256);break;
        default:return -1;
    }break;
    case SALT_TEXT_TOKEN_ROUTER:{
        if(!decode){router<<<dim3(8,n),256,0,s>>>(w,x.router.data);break;}
        // All four branches consume finalized mixed. Top-k/census use only router results.
        cudaGraphNode_t parent,ends[4];
        if(tip(&parent))return -1;
        router<<<dim3(8,n),256,0,s>>>(w,x.router.data);
        top<<<n,32,0,s>>>(w);
        if(n==8)pairCensus<<<1,32,0,s>>>(w,l);
        else census<<<1,32,0,s>>>(w,l);
        if(resolve() || tip(&ends[0]))return -1;
        const Q4BinAffine *p[]={&x.shared_gate,&x.shared_up,&x.shared_expert_gate};
        float *y[]={w->gate,w->other,w->sw};
        for(int j=0;j<3;j++){
            CHECK(cudaStreamUpdateCaptureDependencies(s,&parent,nullptr,1,cudaStreamSetCaptureDependencies));
            mm(*p[j],w->mixed,y[j],n);
            if(tip(&ends[j+1]))return -1;
        }
        CHECK(cudaStreamUpdateCaptureDependencies(s,ends,nullptr,4,cudaStreamSetCaptureDependencies));
        break;}
    case SALT_TEXT_TOKEN_TOPK:
        if(!decode)top<<<n,32,0,s>>>(w);
        break;
    case SALT_TEXT_TOKEN_EXPERT_RESOURCE_CHECK:
        if(!decode){
            census<<<1,32,0,s>>>(w,l);
            if(resolve())return -1;
            mm(x.shared_gate,w->mixed,w->gate,n);mm(x.shared_up,w->mixed,w->other,n);
            mm(x.shared_expert_gate,w->mixed,w->sw,n);
        }
        activate<<<2*n,256,0,s>>>(w);mm(x.shared_down,w->gate,w->shared,n);break;
    case SALT_TEXT_TOKEN_EXPERT_GATE_UP:{
        // Shared down has consumed gate. Routed gate/up now own disjoint outputs.
        cudaGraphNode_t parent,ends[2];
        if(decode && tip(&parent))return -1;
        mm(b.layer[l][0],w->mixed,w->gate,n*K,1);
        if(decode){
            if(tip(&ends[0]))return -1;
            CHECK(cudaStreamUpdateCaptureDependencies(s,&parent,nullptr,1,cudaStreamSetCaptureDependencies));
        }
        mm(b.layer[l][1],w->mixed,w->other,n*K,1);
        if(decode){
            if(tip(&ends[1]))return -1;
            CHECK(cudaStreamUpdateCaptureDependencies(s,ends,nullptr,2,cudaStreamSetCaptureDependencies));
        }
        break;}
    case SALT_TEXT_TOKEN_EXPERT_ACTIVATION:activate<<<n*16,256,0,s>>>(w);break;
    case SALT_TEXT_TOKEN_EXPERT_DOWN:mm(b.layer[l][2],w->gate,w->expert,n*K,2);break;
    case SALT_TEXT_TOKEN_EXPERT_COMBINE:combine<<<n*8,256,0,s>>>(w);break;
    case SALT_TEXT_TOKEN_HEAD:mm(b.head,w->mixed,w->logits,decode?n:1);break;
    case SALT_TEXT_TOKEN_FINALIZE:pick<<<(decode?n:1),1024,0,s>>>(w);break;
    default:return -1;
    }
    CHECK(cudaGetLastError());return 0;
}
// 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d; DFlash2, BF16, offsets from payload.
static constexpr size_t side_bytes=790326352, chunk_bytes=1048576;
static constexpr size_t side_prefix=8784+297275392,side_layer=98607616;
static_assert(side_prefix+5*side_layer+4096==side_bytes);
// Each direction uses a 256-component BF16 row per vocabulary ID.
static constexpr size_t markov_start=8784+1048576, row_bytes=512;
static constexpr size_t direction=V*row_bytes, lookup_bytes=2*direction;
static_assert(markov_start+lookup_bytes==8784+255328256);
static size_t side_size(bool stream){return stream?side_prefix-lookup_bytes+4096:side_bytes;}
static bool read_side(int fd,byte *dst,size_t bytes,size_t off){
    while(bytes){
        ssize_t got=pread(fd,dst,bytes,off);
        if(got<0 && errno==EINTR)continue;
        if(got<=0)return false;
        bytes-=got;dst+=got;off+=got;
    }
    return true;
}
// The launcher passes the descriptor checked against the local receipt.
// Compare the same handle before/after loading; never reopen a pathname.
static int load_dflash(Device *d, int fd){
    struct stat before{}, after{};
    if (fd < 3 || fstat(fd, &before) || !S_ISREG(before.st_mode) ||
        before.st_size != side_bytes || (fcntl(fd, F_GETFL) & O_ACCMODE) != O_RDONLY)
        return -1;
    bool ok=true;
    auto tmp=new byte[chunk_bytes];
    const size_t end=d->stream_side?side_prefix-lookup_bytes:side_bytes;
    for(size_t off=0;ok && off<end;){
        size_t len=end-off<chunk_bytes?end-off:chunk_bytes;
        if(d->stream_side && off<markov_start && len>markov_start-off)len=markov_start-off;
        size_t source=off+(d->stream_side && off>=markov_start?lookup_bytes:0);
        ok=read_side(fd,tmp,len,source) &&
           cudaMemcpy(d->weight+d->bytes+off,tmp,len,cudaMemcpyHostToDevice)==cudaSuccess;
        off+=len;
    }
    if(ok && d->stream_side)ok=read_side(fd,tmp,4096,side_bytes-4096) &&
        cudaMemcpy(d->weight+d->bytes+end,tmp,4096,cudaMemcpyHostToDevice)==cudaSuccess;
    delete[] tmp;
    ok = ok && !fstat(fd, &after) && before.st_dev == after.st_dev &&
         before.st_ino == after.st_ino && before.st_size == after.st_size &&
         before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
         before.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
         before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
         before.st_ctim.tv_nsec == after.st_ctim.tv_nsec;
    if(ok && d->stream_side){d->side_fd=fd;return 0;}
    return close(fd)==0 && ok?0:-1;
}

template<int N> G preNorm(const float *x,float *y,const byte *gain){
    int j=threadIdx.x,b=blockIdx.x*N;
    __shared__ float r[256];float z=0;
    for(int k=j;k<N;k+=256)z+=x[b+k]*x[b+k];
    r[j]=z;__syncthreads();
    for(int k=128;k;k/=2){if(j<k)r[j]+=r[j+k];__syncthreads();}
    float inv=rsqrtf(r[0]/float(N)+1.e-6f);
    for(int k=j;k<N;k+=256)y[b+k]=x[b+k]*inv*bf(gain,k);
}

// Proposal-only. The target graph stores attention-mix reads in five columns.
// Rows after the published prefix are never admitted to the context cache.
constexpr int PART=256;
G flashInput(Work *w){
    int j=iX;w->state[j]=val(selectedRow(w->in.draft[j/H?1:0]),j%H);
}
// BF16 weight tiles reused across N positions. FP32 draft accumulators.
template<int N> G flashMM(const byte *p,const float *x,float *y,int rows,int cols,int n){
    int r=iX/32,j=threadIdx.x%32,t=blockIdx.y*N;
    if(r>=rows)return;
    float z[N]={};
    for(int k=j;k<cols;k+=32){
        float a=bf(p,r*cols+k);
        #pragma unroll
        for(int q=0;q<N;q++)if(t+q<n)z[q]=__fmaf_rn(a,x[(t+q)*cols+k],z[q]);
    }
    #pragma unroll
    for(int q=0;q<N;q++){
        for(int b=16;b;b/=2)z[q]+=__shfl_xor_sync(~0u,z[q],b);
        if(!j&&t+q<n)y[(t+q)*rows+r]=z[q];
    }
}
G flashConv(const float *x,const float *coef,const byte *base,float *y,int side){
    int i=iX,t=i/H,j=i%H;
    int b=side*2*H+j,c=t*512+side*256+j/16;
    float v=(bf(base,b)+coef[c])*x[i];
    if(t)v+=(bf(base,b+H)+coef[c+128])*x[i-H];
    if(side)y[i]+=v;else y[i]=v;
}
G flashRoPE(float *x,int start,const byte *gain,int heads){
    int t=blockIdx.x/heads,b=blockIdx.x*128,j=threadIdx.x;
    float a=x[b+j],c=x[b+j+64],v=a*a+c*c;
    __shared__ float r[2];
    for(int k=16;k;k/=2)v+=__shfl_xor_sync(~0u,v,k);
    if(!(j%32))r[j/32]=v;
    __syncthreads();
    float inv=rsqrtf((r[0]+r[1])/128.f+1.e-6f);
    a*=inv*bf(gain,j);c*=inv*bf(gain,j+64);
    float sn,cs;sincosf(float(start+t)*powf(1.e7f,-float(j)/64.f),&sn,&cs);
    x[b+j]=a*cs-c*sn;x[b+j+64]=a*sn+c*cs;
}
G flashAttn(const float *q,const float *k,const float *v,float *out,int pos){
    int h=blockIdx.x%16,t=blockIdx.x/16,j=threadIdx.x,lane=j%32,b=blockIdx.x*128;
    int end=pos+t+1;
    __shared__ float score[DC],red[128];
    float a[4];for(int c=0;c<4;c++)a[c]=q[b+lane+32*c];
    for(int i=j/32;i<end;i+=4){
        float dot=0;
        for(int c=0;c<4;c++)dot+=a[c]*k[i*256+h/8*128+lane+32*c];
        for(int s=16;s;s/=2)dot+=__shfl_xor_sync(~0u,dot,s);
        if(!lane)score[i]=dot*0.08838834764831845f;
    }
    __syncthreads();float m=-INFINITY;
    for(int i=j;i<end;i+=128)m=fmaxf(m,score[i]);
    red[j]=m;__syncthreads();
    for(int s=64;s;s/=2){if(j<s)red[j]=fmaxf(red[j],red[j+s]);__syncthreads();}
    m=red[0];__syncthreads();float den=0;
    for(int i=j;i<end;i+=128){float p=expf(score[i]-m);score[i]=p;den+=p;}
    red[j]=den;__syncthreads();
    for(int s=64;s;s/=2){if(j<s)red[j]+=red[j+s];__syncthreads();}
    float y=0;for(int i=0;i<end;i++)y+=score[i]*v[i*256+h/8*128+j];
    out[b+j]=y/red[0];
}
// Exact top 16 over the proposal's unary scores. First reduce independent
// vocabulary stripes, then merge only those survivors. Ties use lower id.
template<bool merge> G flashTop(Work *w){
    int t=blockIdx.y,j=threadIdx.x,part=blockIdx.x;
    float *logit=w->expert+t*V;
    int *ids=w->stripe+t*PART*16;
    static_assert(PART==256 && V % PART==0 && V/PART<=4*256 && V/PART>=16);
    __shared__ float vs[8];__shared__ int is[8],winner;
    // The local pass owns at most four entries per thread. In the merge
    // each thread owns one already sorted stripe, advancing only the winner.
    constexpr int span=V/PART;
    int cursor=0;
    float values[4];
    if(!merge){
        #pragma unroll
        for(int i=0;i<4;i++){
            int col=j+256*i;
            float v=col<span?logit[part*span+col]:-INFINITY;
            if(col<span&&!isfinite(v))atomicOr(&w->out.error,8u);
            values[i]=v;
        }
    }
    for(int z=0;z<16;z++){
        float a=-INFINITY;int id=V;
        if(merge){
            id=ids[j*16+cursor];
            if(id>=0&&id<V)a=logit[id];else atomicOr(&w->out.error,8u);
        }else{
            #pragma unroll
            for(int i=0;i<4;i++)if(values[i]>a){a=values[i];id=part*span+j+256*i;}
        }
        best(a,id);
        if(!(j%32)){vs[j/32]=a;is[j/32]=id;}
        __syncthreads();
        if(j<32){a=j<8?vs[j]:-INFINITY;id=j<8?is[j]:V;best(a,id);
            if(!j){winner=id;if(merge)w->shortlist[t*16+z]=id;else ids[part*16+z]=id;}}
        __syncthreads();
        if(merge)cursor+=winner/span==j;
        else{
            #pragma unroll
            for(int i=0;i<4;i++)if(winner==part*span+j+256*i)values[i]=-INFINITY;
        }
    }
}
template<bool selected> G flashWalk(Work *w,int root,int extra,const byte *prev,const byte *next){
    int j=threadIdx.x,k=j/32,lane=j%32;
    __shared__ float scores[16];__shared__ int last,previous_row;
    if(!j){last=root;previous_row=0;w->out.rows=extra+1;}__syncthreads();
    for(int t=0;t<extra;t++){
        int id=w->shortlist[t*16+k];
        if(id>=V||last>=V){atomicOr(&w->out.error,8u);id=0;}
        float z=0;
        int from=selected?previous_row:(last<V?last:0),to=selected?t*16+k:id;
        for(int i=lane;i<256;i+=32)z+=bf(prev,from*256+i)*w->act[t*256+i]*bf(next,to*256+i);
        for(int s=16;s;s/=2)z+=__shfl_xor_sync(~0u,z,s);
        if(!lane)scores[k]=z+w->expert[t*V+id];__syncthreads();
        if(!j){int m=0;for(int i=1;i<16;i++)if(scores[i]>scores[m])m=i;
            // Require a majority among conditional candidates beyond the first edge.
            if(t && w->out.rows==unsigned(extra+1)){
                float rest=0.f;
                for(int i=0;i<16;i++)if(i!=m)rest+=expf(scores[i]-scores[m]);
                if(rest>=1.f)w->out.rows=t+1;
            }
            if(selected)previous_row=1+t*16+m;
            last=w->shortlist[t*16+m];w->out.selected[t]=last;
            if(!isfinite(scores[m]))atomicOr(&w->out.error,8u);}
        __syncthreads();
    }
}
int gpu_dflash(Device *d,int root,int position,int extra,int *candidate){
    static_assert(X==8 && B*K*H>=(X-1)*V);
    auto *w=d->w;auto s=d->s;const byte *p=d->weight+d->bytes+8784;
    int start=d->input->pos,n=d->input->prefill?d->input->n:d->published;
    if((extra && !candidate)||extra<0||extra>=X||position>Q4_CUDA_CONTEXT-extra||root<0||root>=V||n<1||n>B||start+n!=position||position>=Q4_CUDA_CONTEXT||
       (start && d->draft_end!=start))return -1;
    CHECK(cudaMemsetAsync(&w->out,0,sizeof(Done),s));
    auto mm=[&](const byte *a,const float *x,float *y,int rows,int cols,int count){
        if(count>4)flashMM<8><<<dim3(rows/8,(count+7)/8),256,0,s>>>(a,x,y,rows,cols,count);
        else flashMM<4><<<rows/8,256,0,s>>>(a,x,y,rows,cols,count);
    };
    // Prior accepted target features only; rewrite the speculative K/V tail.
    const size_t omitted=d->stream_side?lookup_bytes:0;
    mm(p+(255328256-omitted),w->features,w->tmp,H,5*H,n);
    preNorm<H><<<n,256,0,s>>>(w->tmp,w->shared,p+(297271296-omitted));
    int rows=extra+1;
    if(extra){
        if(q4_input_draft(d->job->owner,root,d->input->draft))return -1;
        CHECK(cudaMemcpyAsync(w->in.draft,d->input->draft,sizeof(Q4TokenRowSeat),cudaMemcpyHostToDevice,s));
        flashInput<<<8*rows,256,0,s>>>(w);
    }
    for(int l=0;l<5;l++){
        const byte *a;
        if(d->stream_side){
            // TARGET is complete. Only the transient union prefix is free.
            CHECK(cudaStreamSynchronize(s));
            if(!read_side(d->side_fd,d->seats,side_layer,side_prefix+l*side_layer))return -1;
            a=d->device_seats;
        }else a=p+297275392+l*side_layer;
        float *k=w->draftK+l*DC*256,*v=w->draftV+l*DC*256;
        auto kv=[&](float *input,int pos,int cnt){
            mm(a+79732992,input,k+pos*256,256,H,cnt);
            mm(a+97559040,input,v+pos*256,256,H,cnt);
            flashRoPE<<<2*cnt,64,0,s>>>(k+pos*256,pos,a+79732736,2);
        };
        kv(w->shared,start,n);
        if(!extra)continue;
        auto before=[&](const byte *gain,const byte *proj,const byte *base){
            preNorm<H><<<rows,256,0,s>>>(w->state,w->norm,gain);
            mm(proj,w->norm,w->idx,512,H,rows);
            flashConv<<<8*rows,256,0,s>>>(w->norm,w->idx,base,w->mixed,0);
        };
        before(a+2113536,a+16384,a+0);
        kv(w->mixed,position,rows);
        mm(a+89170432,w->mixed,w->qkv,H,H,rows);
        flashRoPE<<<16*rows,64,0,s>>>(w->qkv,position,a+89170176,16);
        flashAttn<<<16*rows,128,0,s>>>(w->qkv,k,v,w->gated,position);
        mm(a+80781568,w->gated,w->branch,H,H,rows);
        flashConv<<<8*rows,256,0,s>>>(w->branch,w->idx,a+0,w->state,1);
        before(a+79728640,a+77631488,a+77615104);
        mm(a+27283456,w->mixed,w->gate,6144,H,rows);
        mm(a+52449280,w->mixed,w->other,6144,H,rows);
        activate<<<rows*24,256,0,s>>>(w);
        mm(a+2117632,w->gate,w->branch,H,6144,rows);
        flashConv<<<8*rows,256,0,s>>>(w->branch,w->idx,a+77615104,w->state,1);
    }
    if(!extra){CHECK(cudaGetLastError());d->draft_end=position;return 0;}
    preNorm<H><<<extra,256,0,s>>>(w->state+H,w->mixed,p+(d->stream_side?297275392-omitted:790313472));
    mm(p+0,w->mixed,w->act,256,H,extra);
    switch(extra){
        case 1:packedRows<1><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 2:packedRows<2><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 3:packedRows<3><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 4:packedRows<4><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 5:packedRows<5><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 6:packedRows<6><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        case 7:packedRows<7><<<V/8,256,0,s>>>(aff(d->book->head),w->mixed,w->expert,V,H);break;
        default:return -1;
    }
    flashTop<false><<<dim3(PART,extra),256,0,s>>>(w);
    flashTop<true><<<dim3(1,extra),256,0,s>>>(w);
    if(d->stream_side){
        // The fifth side layer is dead at this fence. Reuse its mapped
        // prefix for the shortlist and all predecessor/successor rows.
        constexpr size_t candidates=(X-1)*16, prev_off=512;
        constexpr size_t next_off=prev_off+(1+candidates)*row_bytes;
        static_assert(candidates*sizeof(int)<=prev_off && next_off+candidates*row_bytes<=side_layer);
        CHECK(cudaMemcpyAsync(d->seats,w->shortlist,extra*16*sizeof(int),cudaMemcpyDeviceToHost,s));
        CHECK(cudaStreamSynchronize(s));
        const int *ids=reinterpret_cast<const int *>(d->seats);
        if(!read_side(d->side_fd,d->seats+prev_off,row_bytes,markov_start+root*row_bytes))return -1;
        for(int i=0;i<extra*16;i++){
            if(unsigned(ids[i])>=V)return -1;
            size_t src=markov_start+ids[i]*row_bytes;
            if(!read_side(d->side_fd,d->seats+next_off+i*row_bytes,row_bytes,src+direction))return -1;
            if(i<(extra-1)*16 && !read_side(d->side_fd,d->seats+prev_off+(1+i)*row_bytes,row_bytes,src))return -1;
        }
        flashWalk<true><<<1,512,0,s>>>(w,root,extra,d->device_seats+prev_off,d->device_seats+next_off);
    }else flashWalk<false><<<1,512,0,s>>>(w,root,extra,p+1048576,p+128188416);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpyAsync(d->result,&w->out,sizeof(Done),cudaMemcpyDeviceToHost,s));
    CHECK(cudaStreamSynchronize(s));
    if(d->result->error)return -1;
    for(int i=0;i<extra;i++){
        int token=d->result->selected[i];
        if(token<0||token>=V)return -1;
        candidate[i]=token;
    }
    if(d->result->rows<2||d->result->rows>unsigned(extra+1))return -1;
    d->draft_end=position;return int(d->result->rows);
}

size_t gpu_mapped_bytes(Device *d){return d->seat_bytes+d->rolling+job_bytes;}
size_t gpu_scratch_bytes(int stream){return side_size(stream)+chunk_bytes+sizeof(Work)+sizeof(Device)+sizeof(Input)+sizeof(Done)+job_bytes;}
const SeatJob *gpu_jobs(Device *d){return d->job;}
int gpu_alloc(Device **out,byte **arena,size_t bytes,size_t total,void *owner,size_t seat_bytes,byte **seats,size_t stride,byte **dense,unsigned retained,size_t spill,int stream,int side_fd){
    *out=new Device{};auto d=*out;d->bytes=bytes;d->total=total;
    CHECK(cudaSetDevice(0));CHECK(cudaStreamCreateWithFlags(&d->s,cudaStreamNonBlocking));
    CHECK(cudaHostAlloc((void**)&d->seats,seat_bytes,cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer((void**)&d->device_seats,d->seats,0));
    CHECK(cudaHostAlloc((void**)&d->job,job_bytes,cudaHostAllocMapped));
    CHECK(cudaHostGetDevicePointer((void**)&d->device_job,d->job,0));
    memset(d->job,0,job_bytes);
    for(unsigned l=0;l<Q4_TEXT_LAYERS;l++){d->job[l].owner=owner;d->job[l].layer=l;}
    *seats=d->seats;d->seat_bytes=seat_bytes;d->retained=retained;d->rolling=2*stride;
    if(stride){
        CHECK(cudaHostAlloc((void**)&d->dense,d->rolling,cudaHostAllocMapped));
        byte *visible=nullptr;CHECK(cudaHostGetDevicePointer((void**)&visible,d->dense,0));
        if(visible!=d->dense)return -1;
        *dense=d->dense;
    }
    d->stream_side=stream;
    if(stream && spill<side_layer)return -1;
    CHECK(cudaMalloc(&d->weight,bytes+side_size(stream)));
    if(load_dflash(d, side_fd))return -1;
    CHECK(cudaMalloc(&d->live,total));CHECK(cudaMalloc(&d->w,sizeof(Work)));
    CHECK(cudaMallocHost(&d->input,sizeof(Input)));CHECK(cudaMallocHost(&d->result,sizeof(Done)));
    if(q4_input_draft(owner,248077,d->input->draft+1))return -1;
    CHECK(cudaMemcpy(d->w->in.draft+1,d->input->draft+1,sizeof(Q4TokenRowSeat),cudaMemcpyHostToDevice));
    *arena=d->weight;return 0;
}
static size_t uploaded;
int gpu_upload(byte *to,const byte *src,size_t n){CHECK(cudaMemcpy(to,src,n,cudaMemcpyHostToDevice));uploaded+=n;return 0;}
int gpu_prepare(Device *d,const Q4BinSourceBook *b,const Q4StatePlan *p,const Q4PleHashPlan *h,const SaltTextTokenProgram *program,size_t *nodes,size_t *allocated){
    if(!program->ready||uploaded!=d->bytes||p->context!=Q4_CUDA_CONTEXT||p->total_bytes!=d->total)return -1;
    d->book=b;d->p=p;auto w=d->w;auto s=d->s;
    for(void *a:{(void*)w,(void*)d->live,(void*)d->weight}){
        cudaPointerAttributes attr{};CHECK(cudaPointerGetAttributes(&attr,a));if(attr.type!=cudaMemoryTypeDevice||attr.device!=0)return -1;
    }
    CHECK(cudaMemcpy(&w->book,b,sizeof(*b),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(&w->plan,p,sizeof(*p),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(&w->hash,h,sizeof(*h),cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(&w->live,&d->live,sizeof(d->live),cudaMemcpyHostToDevice));
    for(int irow=0;irow<X;irow++){
        size_t prev=irow?*nodes:0;
        CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
        for(unsigned i=0;i<program->cell_count;i++)if(encode(d,program->cells[i],irow+1,true))return -1;
        CHECK(cudaStreamEndCapture(s,&d->capture[irow]));CHECK(cudaGraphGetNodes(d->capture[irow],nullptr,nodes));
        // Each four-way fork adds three edges, without extra nodes.
        size_t edges=0;
        CHECK(cudaGraphGetEdges(d->capture[irow],nullptr,nullptr,nullptr,&edges));
        if(edges!=*nodes-1+(3+4)*40)return -1;
        CHECK(cudaGraphInstantiate(&d->graph[irow],d->capture[irow],0));CHECK(cudaGraphUpload(d->graph[irow],s));CHECK(cudaStreamSynchronize(s));
        if(irow && prev!=*nodes)return -1;
    }
    *allocated=side_size(d->stream_side)+sizeof(Work)+d->bytes+d->total+d->seat_bytes+d->rolling+job_bytes;return 0;
}
int gpu_input(Device *d,const int *ids,int n,unsigned pos,int reset){
    if(!ids||n<1||n>B||pos>unsigned(Q4_CUDA_CONTEXT-n)||(!reset&&(n>X||!pos)))return -1;
    auto s=d->s;auto w=d->w;auto a=d->input;
    if(reset && pos==0){d->draft_end=0;d->bank=0;CHECK(cudaMemsetAsync(d->live,0,d->total,s));}
    int previous=pos?(a->prefill?a->n:d->published):0;
    if(q4_input_rows(d->job->owner,ids,n,previous,a->token,a->ple))return -1;
    CHECK(cudaMemcpyAsync(w->in.token,a->token,n*sizeof(a->token[0]),cudaMemcpyHostToDevice,s));
    CHECK(cudaMemcpyAsync(w->in.ple,a->ple,n*sizeof(a->ple[0]),cudaMemcpyHostToDevice,s));
    a->n=n;a->pos=pos;a->prefill=reset;a->bank=d->bank;
    for(int i=0;i<n;i++){if(ids[i]<0||ids[i]>=V)return -1;a->id[i]=ids[i];}
    CHECK(cudaMemcpyAsync(&w->in,a,(4+n)*sizeof(int),cudaMemcpyHostToDevice,s));
    CHECK(cudaMemsetAsync(&w->out,0,sizeof(Done),s));return 0;
}
int gpu_encode(Device *d,const SaltTextTokenCell *c,int n){return encode(d,*c,n);}
int gpu_complete(Device *d,int prefill,Done *result){
    if(!prefill){CHECK(cudaGraphLaunch(d->graph[d->input->n-1],d->s));}
    CHECK(cudaMemcpyAsync(d->result,&d->w->out,sizeof(Done),cudaMemcpyDeviceToHost,d->s));
    CHECK(cudaStreamSynchronize(d->s));*result=*d->result;return 0;
}
// Only candidate K/V and index rows outside the accepted prefix are invalid.
G invalidate(Work *w,int used){
    int l=4*blockIdx.y+3,r=w->in.pos+used+blockIdx.z,j=iX;
    ((float*)(w->live+w->plan.key_offset[l]))[r*512+j]=0;
    ((float*)(w->live+w->plan.value_offset[l]))[r*512+j]=0;
    if(j<128)((float*)(w->live+w->plan.index_key_offset[l]))[r*128+j]=0;
}
int gpu_publish(Device *d,int used){
    int n=d->input->prefill?1:d->input->n;
    if(used<1||used>n)return -1;
    if(used<n){
        invalidate<<<dim3(2,10,n-used),256,0,d->s>>>(d->w,used);
        CHECK(cudaGetLastError());CHECK(cudaStreamSynchronize(d->s));
    }
    d->published=used;
    d->bank=(d->input->bank+used)%(X+1);
    return 0;
}
int gpu_observe(Device *d,byte *dst,float *logits,int row){
    if(row<0||row>=d->published)return -1;
    int bank=(d->input->bank+row+1)%(X+1);
    CHECK(cudaMemcpy(dst,d->live,d->total,cudaMemcpyDeviceToHost));
    if(bank){
        for(int l=0;l<40;l++)if(l%4!=3){CHECK(cudaMemcpy(dst+d->p->matrix_offset[l],d->w->next[bank-1][l-l/4],LIN*sizeof(float),cudaMemcpyDeviceToHost));}
        CHECK(cudaMemcpy(dst+d->p->ple_conv_offset,d->w->altple[bank-1],sizeof(d->w->altple[0]),cudaMemcpyDeviceToHost));
    }
    // Earlier prefix views omit later accepted rows. Rejected rows must already
    // be zero on device, including when observing the final committed state.
    int after=d->published-row-1;
    if(after)for(int l=3;l<40;l+=4){
        int end=d->input->pos+row+1;
        memset(dst+d->p->key_offset[l]+end*2048,0,after*2048);
        memset(dst+d->p->value_offset[l]+end*2048,0,after*2048);
        memset(dst+d->p->index_key_offset[l]+end*512,0,after*512);
    }
    CHECK(cudaMemcpy(logits+row*V,d->w->logits+row*V,V*sizeof(float),cudaMemcpyDeviceToHost));return 0;
}
void gpu_close(Device *d){if(!d)return;cudaStreamSynchronize(d->s);
    for(int i=0;i<X;i++){
        if(d->graph[i])cudaGraphExecDestroy(d->graph[i]);
        if(d->capture[i])cudaGraphDestroy(d->capture[i]);
    }
    if(d->side_fd>=0)close(d->side_fd);
    if(d->dense)cudaFreeHost(d->dense);
    cudaFreeHost(d->job);cudaFreeHost(d->seats);
    cudaFree(d->live);cudaFree(d->w);cudaFree(d->weight);cudaFreeHost(d->input);cudaFreeHost(d->result);cudaStreamDestroy(d->s);delete d;}
