/* Long-context Glimmer only. No device allocation or per-projection fence.
 * Use the language score workspace before the first language attention. */
namespace {
#define GL_IMAGE_EXP cuda_salt_expf
#include "vision_gelu.inc"
#undef GL_IMAGE_EXP

static int image_finish(Glimmer *g, int rc = 0) {
    cudaError_t launch = cudaGetLastError();
    cudaError_t done = cudaStreamSynchronize(stream_of(g));
    return rc || launch != cudaSuccess || done != cudaSuccess || g->cuda.status ? -1 : 0;
}

/* Match salt_bf16_matvec: eight independent lanes, then 2,4,1 (not the
 * 4,2,1 butterfly of an affine projection). BF16 operands, FP32 output. */
__global__ void image_bf16(const uint16_t *w, const float *x, float *out,
                            int batch, int rows, int cols, bool activate) {
    int r = blockIdx.x * 16 + threadIdx.x / 8, lane = threadIdx.x % 8;
    int t = blockIdx.y * 8;
    if (r >= rows) return;
    float acc[8] = {};
    for (int c = lane; c < cols; c += 8) {
        float a = __uint_as_float((unsigned)w[r * cols + c] << 16);
#pragma unroll
        for (int i = 0; i < 8; i++) if (t+i < batch)
            acc[i] = __fadd_rn(acc[i], __fmul_rn(a, x[(t+i)*cols+c]));
    }
    unsigned mask = 255u << (threadIdx.x & 24);
    for (int i = 0; i < 8 && t+i < batch; i++) {
        float a = acc[i];
        a = __fadd_rn(a, __shfl_xor_sync(mask,a,2,8));
        a = __fadd_rn(a, __shfl_xor_sync(mask,a,4,8));
        a = __fadd_rn(a, __shfl_xor_sync(mask,a,1,8));
        if (!lane) {
            a = __fadd_rn(a,0.f);
            out[(t+i)*rows+r] = activate ? gl_image_gelu(a) : a;
        }
    }
}

__global__ void image_norm(GlLongVision *v, float *out, int slot) {
    __shared__ float x[VI_D], mean, inv;
    int base = blockIdx.x * VI_D;
    for (int j=threadIdx.x; j<VI_D; j+=blockDim.x) x[j]=v->norm[base+j];
    __syncthreads();
    if (!threadIdx.x) {
        float sum=0.f, var=0.f;
        for (int j=0; j<VI_D; j++) sum=__fadd_rn(sum,x[j]);
        mean=__fdiv_rn(sum,float(VI_D));
        for (int j=0; j<VI_D; j++) {
            float d=__fsub_rn(x[j],mean);
            var=__fadd_rn(var,__fmul_rn(d,d));
        }
        inv=cuda_salt_rsqrtf(__fadd_rn(__fdiv_rn(var,float(VI_D)),1e-5f));
    }
    __syncthreads();
    for (int j=threadIdx.x; j<VI_D; j+=blockDim.x) {
        float z=__fmul_rn(__fsub_rn(x[j],mean),inv);
        out[base+j]=__fadd_rn(__fmul_rn(z,v->gain[slot][j]),v->shift[slot][j]);
    }
}

__global__ void image_residual(GlLongVision *v, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) v->norm[i]=__fadd_rn(v->norm[i],v->projected[i]);
}
__global__ void image_activation(float *x, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<count) x[i]=salt_cuda_b16(gl_image_gelu(x[i]));
}
__global__ void image_rotate(GlLongVision *v, int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=count) return;
    int j=i%(VI_DIM/2), t=i/(VI_D/2), at=i/(VI_DIM/2)*VI_DIM+j;
    float c=v->cosine[t][j], s=v->sine[t][j];
    for (int p=0;p<2;p++) {
        float *x=(p?v->gated:v->queries)+at;
        float a=x[0], b=x[VI_DIM/2];
        x[0]=__fsub_rn(__fmul_rn(a,c),__fmul_rn(b,s));
        x[VI_DIM/2]=__fadd_rn(__fmul_rn(b,c),__fmul_rn(a,s));
    }
}

struct ImageRect {
    int base, pitch, width, count;
    __device__ int row(int i) const { return base+i+(i/width)*(pitch-width); }
};
/* All eight queries use the same raster rectangle and head. Keep columns
 * ordered within QK and key positions ordered within AV, including edges. */
constexpr int image_tile=8, image_wave=512;
static_assert(image_wave * VI_HEADS * GL_IMAGE_ROWS <= sizeof(GlLong::scores)/sizeof(float));
__global__ void image_qk(GlLongVision *v, ImageRect r, int first, float *scores, float scale) {
    __shared__ float key[128][33], query[image_tile][32];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, head=blockIdx.y%VI_HEADS;
    int q=blockIdx.y/VI_HEADS*image_tile, k=blockIdx.x*128;
    float sums[image_tile]={};
    for (int base=0;base<VI_DIM;base+=32) {
        int col=head*VI_DIM+base+lane;
        for (int i=warp;i<image_tile;i+=4)
            query[i][lane]=first+q+i<r.count ? v->queries[r.row(first+q+i)*VI_D+col] : 0.f;
        for (int i=warp;i<128 && k+i<r.count;i+=4)
            key[i][lane]=v->gated[r.row(k+i)*VI_D+col];
        __syncthreads();
        if (k+threadIdx.x<r.count) {
#pragma unroll 8
            for (int j=0;j<32;j++) {
                float a=key[threadIdx.x][j];
#pragma unroll
                for (int i=0;i<image_tile;i++) sums[i]=__fadd_rn(sums[i],__fmul_rn(query[i][j],a));
            }
        }
        __syncthreads();
    }
    if (k+threadIdx.x<r.count) for (int i=0;i<image_tile && first+q+i<r.count;i++)
        scores[((q+i)*VI_HEADS+head)*r.count+k+threadIdx.x]=__fmul_rn(sums[i],scale);
}
__global__ void image_av(GlLongVision *v, ImageRect r, int first, const float *scores) {
    int head=blockIdx.x%VI_HEADS, q=blockIdx.x/VI_HEADS*image_tile;
    int col=head*VI_DIM+threadIdx.x;
    float sum[image_tile]={};
    for (int j=0;j<r.count;j++) {
        float a=v->attention[r.row(j)*VI_D+col];
#pragma unroll
        for (int i=0;i<image_tile;i++) if (first+q+i<r.count)
            sum[i]=__fadd_rn(sum[i],__fmul_rn(scores[((q+i)*VI_HEADS+head)*r.count+j],a));
    }
    for (int i=0;i<image_tile && first+q+i<r.count;i++)
        v->up[r.row(first+q+i)*VI_D+col]=sum[i];
}
static void image_attention_run(Glimmer *g, int n, float scale) {
    auto *v=&gl_long(g)->view.image;
    auto s=stream_of(g);
    int h=g->vision.height, w=g->vision.width, layer=g->vision.completed;
    int side=layer%4==3 || layer==VI_LAYERS-1 ? int(GL_IMAGE_SIDE) : int(VI_SIDE);
    image_rotate<<<(n*(VI_D/2)+255)/256,256,0,s>>>(v,n*(VI_D/2));
    for (int y=0;y<h;y+=side) for (int x=0;x<w;x+=side) {
        int width=w-x<side?w-x:side, height=h-y<side?h-y:side;
        ImageRect r={y*w+x,w,width,width*height};
        CudaPrefillAttention a={};
        /* Only the shared softmax leaf is used. Saturate its window from
         * row zero: every image query sees all positions in this rectangle. */
        a.source=r.count-1; a.window=a.stride=r.count; a.heads=VI_HEADS;
        a.status=&g->cuda.status; a.scores=(float *)gl_long(g)->scores;
        int bytes=r.count<=8192 ? r.count*int(sizeof(float)) : 0;
        for (int t=0;t<r.count;t+=image_wave) {
            int rows=r.count-t<image_wave?r.count-t:image_wave;
            int groups=(rows+image_tile-1)/image_tile*VI_HEADS;
            image_qk<<<dim3((r.count+127)/128,groups),128,0,s>>>(v,r,t,a.scores,scale);
            cuda_prefill_probabilities<<<rows*VI_HEADS,128,bytes,s>>>(a,bytes!=0);
            image_av<<<groups,VI_DIM,0,s>>>(v,r,t,a.scores);
        }
    }
}
} // namespace

extern "C" int gl_cuda_image_bf16(Glimmer *g, const float *x, float *out, int batch,
                                  int rows, int cols, int activate) {
    image_bf16<<<dim3((rows+15)/16,(batch+7)/8),128,0,stream_of(g)>>>(
        g->phase.image.weight,x,out,batch,rows,cols,activate!=0);
    return image_finish(g);
}
extern "C" int gl_cuda_image_norm(Glimmer *g, int n) {
    auto *v=&gl_long(g)->view.image;
    image_norm<<<n,128,0,stream_of(g)>>>(v,v->norm,0);
    return image_finish(g);
}
extern "C" int gl_cuda_image_block(Glimmer *g, int n, float scale) {
    auto *v=&gl_long(g)->view.image;
    auto s=stream_of(g);
    auto project=[&](int i) {
        return salt_fractional_cuda(s,g->bank,(unsigned char *)g,v->projection[i]);
    };
    image_norm<<<n,128,0,s>>>(v,v->projected,0);
    if (project(0) || project(1) || project(2)) return image_finish(g,-1);
    image_attention_run(g,n,scale);
    if (project(3)) return image_finish(g,-1);
    image_residual<<<(n*VI_D+255)/256,256,0,s>>>(v,n*VI_D);
    image_norm<<<n,128,0,s>>>(v,v->projected,1);
    if (project(4)) return image_finish(g,-1);
    image_activation<<<(n*VI_F+255)/256,256,0,s>>>(v->mlp,n*VI_F);
    if (project(5)) return image_finish(g,-1);
    image_residual<<<(n*VI_D+255)/256,256,0,s>>>(v,n*VI_D);
    return image_finish(g);
}
