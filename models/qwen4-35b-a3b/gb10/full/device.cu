#include <cuda_runtime.h>
#include <cstdio>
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
constexpr int B=192,H=2048,W=8192,V=248320,K=8,F=512,LIN=128*128*32+3*W;
struct Input {int n,pos,bank,id[B];};
struct Work {
    Input in; Done out;
    Q4BinSourceBook book; Q4PleHashPlan hash; Q4StatePlan plan;
    float state[B*W],branches[B*W],norm[B*W],mixed[B*H],branch[B*H];
    float down[B*260],act[B*256],up[B*W],inj[B*4],gated[B*4096],logits[V];
    float tmp[B*W],z[B*4096],a[B*32],b[B*32],qkv[B*W];
    float key[B*512],value[B*512],idx[B*640];
    float scores[B*256],gate[B*K*F],other[B*K*F],expert[B*K*H],shared[B*H],sw[B];
    Q4RouterChoice route[B];
    float next[30][LIN]; unsigned altple[9*W+5];
    byte *live;
};
struct Device {
    Work *w; byte *live,*weight; size_t bytes,total; int bank;
    cudaStream_t s; cudaGraphExec_t graph; cudaGraph_t capture;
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
struct Aff {const byte *v,*s,*b;};
__host__ D Aff aff(const Q4BinAffine &x){return {x.values.data,x.scales.data,x.biases.data};}
D float val(Aff a,size_t i){return __fadd_rn(__fmul_rn(float((a.v[i>>1]>>((i&1)*4))&15),bf(a.s,i>>6)),bf(a.b,i>>6));}
// One warp owns a row, preserving the 32 CPU accumulation positions.
G proj(Aff a,const float *x,float *y,int rows,int cols,const Q4RouterChoice *choices,int down){
    int row=iX/32,lane=threadIdx.x%32,t=blockIdx.y;
    if(row>=rows)return;
    size_t base=size_t(row)*cols;
    if(choices){base+=size_t(choices[t/K].expert[t%K])*rows*cols;x+=(down?t:t/K)*cols;}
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
    if(choices){base+=size_t(choices[t/K].expert[t%K])*rows*cols;x+=(down?t:t/K)*cols;}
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
// Paired producers supply disjoint canonical products. No split-K sums.
G mixTile(Aff a,const float *x,float *y){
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
G embed(Work *w){int j=iX;w->mixed[j]=val(aff(w->book.embedding),size_t(w->in.id[j/H])*H+j%H);}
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
D unsigned *ple(Work *w,int bank){return bank?w->altple:(unsigned*)(w->live+w->plan.ple_conv_offset);}
G ngram(Work *w){
    int t=blockIdx.x,h=blockIdx.y,i=threadIdx.x;
    auto m=ple(w,w->in.bank)+9*W;
    unsigned eos=w->hash.eos_token,id=w->in.id[t];
    unsigned prev=t?w->in.id[t-1]:w->in.pos?m[3]:eos;
    unsigned prior=prev==eos?eos:t>1?w->in.id[t-2]:!w->in.pos?eos:t?m[3]:m[4];
    uint64_t u=id*w->hash.multiplier[0] ^ prev*w->hash.multiplier[1];
    if(h>=8)u^=prior*w->hash.multiplier[2];
    uint64_t mod=w->hash.table_rows[h],r=(u>>63)?(mod-((~u+1)%mod))%mod:u%mod;
    w->mixed[t*H+h*128+i]=val(aff(w->book.ple[h]),r*128+i);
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
G pleConv(Work *w){
    int j=iX,n=w->in.n,pos=w->in.pos;
    unsigned *old=ple(w,w->in.bank),*next=ple(w,1-w->in.bank);
    for(int t=0;t<n;t++){
        float sum=0;
        for(int k=0;k<4;k++){
            int r=t+3*k-9;
            float v=r<0?((float*)old)[(pos+r+9)%9*W+j]:w->norm[r*W+j];
            sum+=v*bf(w->book.trunk[1].ple.conv.data,j*4+k);
        }
        int at=t*W+j;w->state[at]=w->state[at]+(w->tmp[at]+silu(sum));
    }
    for(int k=0;k<9;k++){
        int t=n-1-(pos+n-1-k+9)%9;
        ((float*)next)[k*W+j]=t<0?((float*)old)[k*W+j]:w->norm[t*W+j];
    }
    if(!j){unsigned *m=next+9*W,eos=w->hash.eos_token;
        m[0]=(pos+n)%9;m[1]=pos+n;m[2]=0;m[3]=w->in.id[n-1];m[4]=m[3]==eos?eos:n>1?w->in.id[n-2]:pos?old[9*W+3]:eos;
        w->out.ple=1;
    }
}

D float *linear(Work *w,int l,int bank){return bank?w->next[l-l/4]:(float*)(w->live+w->plan.matrix_offset[l]);}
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
        float *dest=linear(w,l,1-w->in.bank)+128*128*32;
        for(int k=0;k<3;k++){
            int r=w->in.n+k-3;dest[k*W+j]=r<0?past[(r+3)*W+j]:w->qkv[r*W+j];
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
    float *past=linear(w,l,w->in.bank)+off,*dest=linear(w,l,1-w->in.bank)+off;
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
    }
    #pragma unroll
    for(int k=0;k<128;k++)dest[k*128]=m[k];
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
    __syncthreads();float y=0;for(int r=0;r<n;r++)y+=(scores[r]/den)*value[r*512+j];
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
    for(int i=j;i<V;i+=1024){float x=w->logits[i];if(!isfinite(x))atomicOr(&w->out.error,8u);if(x>v){v=x;id=i;}}
    best(v,id);if(!(j%32)){scores[j/32]=v;ids[j/32]=id;}__syncthreads();
    if(j<32){v=scores[j];id=ids[j];best(v,id);if(!j){w->out.selected=id;w->out.rows=w->in.n;w->out.position=w->in.pos+w->in.n;}}
}

static int encode(Device *d,const SaltTextTokenCell &c,int n,bool decode=false){
    auto *w=d->w;auto s=d->s;int l=c.layer;auto &b=*d->book;auto &x=b.trunk[l<0?0:l];
    auto mm=[&](const Q4BinAffine &a,const float *input,float *out,int cnt,int routed=0){
        int r=a.values.shape[a.values.rank-2],k=a.values.shape[a.values.rank-1]*8;
        if(decode && !routed && k==H && (r==1 || r==32)){
            shortTile<<<r,256,0,s>>>(aff(a),input,out);
            return;
        }
        if(decode && !routed && k==W && (r==260 || r==256)){
            mixTile<<<r,256,0,s>>>(aff(a),input,out);
            return;
        }
        if(decode && k%64==0){
            packedGroup<<<dim3((r+7)/8,cnt),256,0,s>>>(aff(a),input,out,r,k,routed?w->route:nullptr,routed==2);
            return;
        }
        proj<<<dim3((r+7)/8,cnt),256,0,s>>>(aff(a),input,out,r,k,routed?w->route:nullptr,routed==2);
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
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT:break;
    case SALT_TEXT_TOKEN_MODEL_OP:switch(c.unit){
        case Q4_TOKEN_HYPER_EXPAND:expand<<<n*32,256,0,s>>>(w);break;
        case Q4_TOKEN_PLE:
            ngram<<<dim3(n,16),128,0,s>>>(w);
            mm(x.ple.key,w->mixed,w->up,n);mm(x.ple.value,w->mixed,w->branch,n);
            pleGate<<<4*n,256,0,s>>>(w);rms<<<4*n,256,0,s>>>(w->tmp,w->norm,x.ple.norm_conv.data);
            pleConv<<<32,256,0,s>>>(w);break;
        case Q4_TOKEN_ATTENTION_MIX:mix(x.attention_hyper,w->state,n,260);break;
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
        case Q4_TOKEN_FINAL_MIX:mix(b.final_hyper,w->state+(n-1)*W,1,256);break;
        default:return -1;
    }break;
    case SALT_TEXT_TOKEN_ROUTER:{
        if(!decode){router<<<dim3(8,n),256,0,s>>>(w,x.router.data);break;}
        // All four branches consume finalized mixed. Top-k/census use only router results.
        cudaGraphNode_t parent,ends[4];
        if(tip(&parent))return -1;
        router<<<dim3(8,1),256,0,s>>>(w,x.router.data);
        top<<<1,32,0,s>>>(w);
        census<<<1,32,0,s>>>(w,l);
        if(tip(&ends[0]))return -1;
        const Q4BinAffine *p[]={&x.shared_gate,&x.shared_up,&x.shared_expert_gate};
        float *y[]={w->gate,w->other,w->sw};
        for(int j=0;j<3;j++){
            CHECK(cudaStreamUpdateCaptureDependencies(s,&parent,nullptr,1,cudaStreamSetCaptureDependencies));
            mm(*p[j],w->mixed,y[j],1);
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
    case SALT_TEXT_TOKEN_HEAD:mm(b.head,w->mixed,w->logits,1);break;
    case SALT_TEXT_TOKEN_FINALIZE:pick<<<1,1024,0,s>>>(w);break;
    default:return -1;
    }
    CHECK(cudaGetLastError());return 0;
}
size_t gpu_scratch_bytes(){return sizeof(Work)+sizeof(Device)+sizeof(Input)+sizeof(Done);}
int gpu_alloc(Device **out,byte **arena,size_t bytes,size_t total){
    *out=new Device{};auto d=*out;d->bytes=bytes;d->total=total;
    CHECK(cudaSetDevice(0));CHECK(cudaStreamCreateWithFlags(&d->s,cudaStreamNonBlocking));
    CHECK(cudaMalloc(&d->weight,bytes));CHECK(cudaMalloc(&d->live,total));CHECK(cudaMalloc(&d->w,sizeof(Work)));
    CHECK(cudaMallocHost(&d->input,sizeof(Input)));CHECK(cudaMallocHost(&d->result,sizeof(Done)));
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
    CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    for(unsigned i=0;i<program->cell_count;i++)if(encode(d,program->cells[i],1,true))return -1;
    CHECK(cudaStreamEndCapture(s,&d->capture));CHECK(cudaGraphGetNodes(d->capture,nullptr,nodes));
    // Each four-way fork adds three edges, without extra nodes.
    size_t edges=0;
    CHECK(cudaGraphGetEdges(d->capture,nullptr,nullptr,nullptr,&edges));
    if(edges!=*nodes-1+(3+4)*40)return -1;
    CHECK(cudaGraphInstantiate(&d->graph,d->capture,0));CHECK(cudaGraphUpload(d->graph,s));CHECK(cudaStreamSynchronize(s));
    *allocated=sizeof(Work)+d->bytes+d->total;return 0;
}
int gpu_input(Device *d,const int *ids,int n,unsigned pos,int reset){
    if(!ids||n<1||n>B||pos>unsigned(Q4_CUDA_CONTEXT-n)||(!reset&&n!=1))return -1;
    auto s=d->s;auto w=d->w;auto a=d->input;
    if(reset && pos==0){d->bank=0;CHECK(cudaMemsetAsync(d->live,0,d->total,s));}
    a->n=n;a->pos=pos;a->bank=d->bank;
    for(int i=0;i<n;i++){if(ids[i]<0||ids[i]>=V)return -1;a->id[i]=ids[i];}
    CHECK(cudaMemcpyAsync(&w->in,a,(3+n)*sizeof(int),cudaMemcpyHostToDevice,s));
    CHECK(cudaMemsetAsync(&w->out,0,sizeof(Done),s));return 0;
}
int gpu_encode(Device *d,const SaltTextTokenCell *c,int n){return encode(d,*c,n);}
int gpu_complete(Device *d,int prefill,Done *result){
    if(!prefill){CHECK(cudaGraphLaunch(d->graph,d->s));}
    CHECK(cudaMemcpyAsync(d->result,&d->w->out,sizeof(Done),cudaMemcpyDeviceToHost,d->s));
    CHECK(cudaStreamSynchronize(d->s));*result=*d->result;return 0;
}
void gpu_publish(Device *d){d->bank^=1;}
int gpu_observe(Device *d,byte *dst,float *logits){
    CHECK(cudaMemcpy(dst,d->live,d->total,cudaMemcpyDeviceToHost));
    if(d->bank){
        for(int l=0;l<40;l++)if(l%4!=3){CHECK(cudaMemcpy(dst+d->p->matrix_offset[l],d->w->next[l-l/4],LIN*sizeof(float),cudaMemcpyDeviceToHost));}
        CHECK(cudaMemcpy(dst+d->p->ple_conv_offset,d->w->altple,sizeof(d->w->altple),cudaMemcpyDeviceToHost));
    }
    CHECK(cudaMemcpy(logits,d->w->logits,V*sizeof(float),cudaMemcpyDeviceToHost));return 0;
}
void gpu_close(Device *d){if(!d)return;cudaStreamSynchronize(d->s);
    if(d->graph)cudaGraphExecDestroy(d->graph);
    if(d->capture)cudaGraphDestroy(d->capture);
    cudaFree(d->live);cudaFree(d->w);cudaFree(d->weight);cudaFreeHost(d->input);cudaFreeHost(d->result);cudaStreamDestroy(d->s);delete d;}
