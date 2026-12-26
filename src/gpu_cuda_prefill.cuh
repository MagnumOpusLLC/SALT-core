#ifndef SALT_GPU_CUDA_PREFILL_CUH
#define SALT_GPU_CUDA_PREFILL_CUH

/* Linear causal prefill only. One task is a (row, query head). Consecutive
 * groups of H tasks share a KV head; each output has its own ordered sum.
 * Waves reuse the program's existing score seats on the same stream. */
struct CudaPrefillAttention {
    const float *queries, *keys, *values, *new_keys, *new_values;
    float *scores, *output;
    int *status;
    uint32_t source, heads, group, dim, window, kv_width, mode, capacity;
    uint32_t stride, first_task;
    float scale;
};

__device__ static uint32_t cuda_prefill_count(const CudaPrefillAttention &a,
                                             uint32_t row) {
    uint32_t end = a.source + row + 1u;
    return a.window && end > a.window ? a.window : end;
}

__device__ static const float *cuda_prefill_kv(const CudaPrefillAttention &a,
        const float *history, const float *frontier, uint32_t position) {
    /* begin_depth assigns depths[r]=r and parent[r]=r-1. A branched
     * frontier is never admitted here. Only committed rows can wrap. */
    return position < a.source
        ? cuda_text_committed_row(history, position, a.source, a.kv_width,
                                  a.mode, a.capacity)
        : frontier + (size_t)(position - a.source) * a.kv_width;
}

template<unsigned H>
__global__ static void cuda_prefill_qk(CudaPrefillAttention a) {
    __shared__ float tile[128][33];
    const uint32_t local = blockIdx.y * H, task = a.first_task + local;
    const uint32_t row = task / a.heads, kv = task % a.heads / a.group;
    const uint32_t count = cuda_prefill_count(a, row);
    const uint32_t start = blockIdx.x * 128u;
    if (start >= count) return;
    const uint32_t first = a.source + row + 1u - count;
    const uint32_t tid = threadIdx.x, lane = tid % 32u;
    const float *q = a.queries + (size_t)task * a.dim;
    float sum[H] = {};
    for (uint32_t base = 0; base < a.dim; base += 32u) {
        /* The warp reads consecutive columns; padding makes the subsequent
         * per-key column walk conflict free. Tail lanes join both fences. */
        for (uint32_t k = tid / 32u; k < 128u; k += 4u) {
            if (start + k >= count) break;
            const float *key = cuda_prefill_kv(a, a.keys, a.new_keys, first + start + k);
            if (!key) cuda_text_fail(a.status);
            tile[k][lane] = key ? key[kv * a.dim + base + lane] : 0.0f;
        }
        __syncthreads();
        if (start + tid < count) {
#pragma unroll
            for (unsigned c = 0; c < 32; c++) {
                float key = tile[tid][c];
#pragma unroll
                for (unsigned h = 0; h < H; h++)
                    sum[h] = __fadd_rn(sum[h], __fmul_rn(q[h * a.dim + base + c], key));
            }
        }
        __syncthreads();
    }
    if (start + tid < count)
        for (unsigned h = 0; h < H; h++)
            a.scores[(size_t)(local + h) * a.stride + start + tid] =
                __fmul_rn(sum[h], a.scale);
}

/* One division per position, not one per output column. The max and
 * denominator consume the original sequence in ascending position order. */
__global__ static void cuda_prefill_probabilities(CudaPrefillAttention a,
                                                  bool use_shared) {
    extern __shared__ float plane[];
    __shared__ float maximum, denominator;
    const uint32_t local = blockIdx.x, row = (a.first_task + local) / a.heads;
    const uint32_t count = cuda_prefill_count(a, row);
    float *out = a.scores + (size_t)local * a.stride;
    float *scores = use_shared ? plane : out;
    if (use_shared)
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) scores[i] = out[i];
    __syncthreads();
    if (!threadIdx.x) {
        float peak = -1.0f / 0.0f;
        for (uint32_t i = 0; i < count; i++)
            if (scores[i] > peak) peak = scores[i];
        maximum = peak;
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        scores[i] = cuda_salt_expf(__fadd_rn(scores[i], -maximum));
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < count; i++) sum = __fadd_rn(sum, scores[i]);
        denominator = sum;
        if (!(sum > 0.0f) || !isfinite(sum)) cuda_text_fail(a.status);
    }
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x)
        out[i] = __fdiv_rn(scores[i], denominator);
}

template<unsigned H>
__global__ static void cuda_prefill_av(CudaPrefillAttention a) {
    const uint32_t local = blockIdx.y * H, task = a.first_task + local;
    const uint32_t row = task / a.heads, kv = task % a.heads / a.group;
    const uint32_t count = cuda_prefill_count(a, row);
    const uint32_t first = a.source + row + 1u - count;
    const uint32_t col = blockIdx.x * 128u + threadIdx.x;
    float sum[H] = {};
#pragma unroll 4
    for (uint32_t i = 0; i < count; i++) {
        const float *values = cuda_prefill_kv(a, a.values, a.new_values, first + i);
        if (!values) { cuda_text_fail(a.status); return; }
        const float v = values[kv * a.dim + col];
#pragma unroll
        for (unsigned h = 0; h < H; h++) {
            float p = a.scores[(size_t)(local + h) * a.stride + i];
            sum[h] = __fadd_rn(sum[h], __fmul_rn(p, v));
        }
    }
    for (unsigned h = 0; h < H; h++) {
        a.output[(size_t)(task + h) * a.dim + col] = sum[h];
        if (!isfinite(sum[h])) cuda_text_fail(a.status);
    }
}

/* Long contiguous absolute history only. Reuse the caller's score seats;
 * each wave consists of whole query rows. Neither queries nor K/V are
 * permuted. Tiling changes the owner of a dot, never its reduction order. */
template<unsigned Rows, unsigned H>
__global__ static void cuda_prefill_rows_qk(CudaPrefillAttention a, unsigned n,
                                           unsigned origin = 0, unsigned pitch = 0) {
    __shared__ float keys[128][33];
    __shared__ float queries[Rows * H][32];
    const unsigned h0 = blockIdx.y * H, head = h0 / a.group;
    const unsigned row = blockIdx.z * Rows;
    const unsigned key = origin + blockIdx.x * 128, tid = threadIdx.x;
    const unsigned first = a.first_task / a.heads + row;
    const unsigned live = min(Rows, n - row), limit = a.source + first + live;
    if (key >= limit) return;
    float acc[Rows * H] = {};
    for (unsigned base = 0; base < a.dim; base += 32) {
        unsigned col = base + (tid & 31u);
        for (unsigned j = tid / 32; j < Rows * H; j += 4) {
            unsigned t = (first + j / H) * (pitch ? pitch : a.heads) + h0 + j % H;
            queries[j][tid & 31u] = j / H < live ? a.queries[(size_t)t*a.dim+col] : 0.f;
        }
        for (unsigned j = tid / 32; j < 128 && key+j < limit; j += 4)
            keys[j][tid & 31u] = a.keys[(size_t)(key+j)*a.kv_width + head*a.dim + col];
        __syncthreads();
        if (key + tid < limit) {
#pragma unroll 4
            for (unsigned c = 0; c < 32; ++c) {
                float k = keys[tid][c];
#pragma unroll
                for (unsigned j = 0; j < Rows*H; ++j)
                    acc[j] = __fadd_rn(acc[j], __fmul_rn(queries[j][c], k));
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned j = 0; j < Rows*H; ++j) {
        unsigned t = (row + j/H)*a.heads + h0 + j%H;
        if (j/H < live && key+tid <= a.source+first+j/H)
            a.scores[(size_t)t*a.stride + (key-origin)+tid] = __fmul_rn(acc[j],a.scale);
    }
}

/* Parallel selection, including the original first-equal rule. Producers
 * stage exponentials in position order. One lane consumes each tile without
 * resetting, combining partial sums, or changing the division into a multiply. */
enum class CudaProbPass { Complete, Peak, Sum, Divide, Numerator, TilePeak };

template<CudaProbPass Pass = CudaProbPass::Complete, bool Overlap=false, bool Prefetch=false>
__global__ static void cuda_prefill_rows_prob(CudaPrefillAttention a,
        unsigned origin = 0, float *peaks = nullptr, float *sums = nullptr) {
    static_assert(!Overlap || Pass==CudaProbPass::TilePeak, "overlap needs absolute tile peaks");
    static_assert(!Prefetch || Overlap, "prefetched tiles need a separate consumer");
    constexpr unsigned N=Prefetch ? 128 : (Overlap ? 192 : 256);
    constexpr unsigned Tile=Prefetch ? 576 : (Overlap ? 640 : 1024);
    __shared__ float values[Overlap ? 2*Tile : Tile], maximum, denominator;
    __shared__ unsigned pos[N];
    unsigned t = threadIdx.x;
    unsigned count = a.source + (a.first_task + blockIdx.x) / a.heads + 1;
    if (count<=origin) return;
    count=min(count-origin,a.stride);
    float *p = a.scores + (size_t)blockIdx.x*a.stride;
    if (Pass == CudaProbPass::Divide) {
        float peak=peaks[blockIdx.x], divisor=sums[blockIdx.x];
        for (unsigned i=t;i<count;i+=N)
            p[i]=__fdiv_rn(cuda_salt_expf(__fadd_rn(p[i],-peak)),divisor);
        return;
    }
    if (Pass != CudaProbPass::Sum) {
        float peak = -1.f/0.f;
        // The matrix producer has already compared each rounded dot.
        // Only the peak scan shrinks: exp, sum and AV still see every key.
        unsigned length=Pass==CudaProbPass::TilePeak ? (count+127)/128 : count;
        const float *source=Pass==CudaProbPass::TilePeak
            ? peaks+(size_t)blockIdx.x*((a.stride+127)/128) : p;
        unsigned at = length;
        for (unsigned i=t; i<length; i+=N) {
            float x=source[i];
            if (x>peak) { peak=x; at=i; }
        }
        values[t]=peak; pos[t]=at;
        __syncthreads();
        for (unsigned width=Prefetch ? 64 : 128; width; width/=2) {
            if (t<width && (!Overlap || t+width<N) && (values[t+width]>values[t] ||
                    (values[t+width]==values[t] && pos[t+width]<pos[t]))) {
                values[t]=values[t+width]; pos[t]=pos[t+width];
            }
            __syncthreads();
        }
        if (Pass == CudaProbPass::Peak) {
            // Descending stripes. Earlier equal extrema win. A causal tail
            // initializes its own first live stripe, not the panel's last.
            if (!t && (origin+count==a.source+blockIdx.x/a.heads+1 ||
                       values[0]>=peaks[blockIdx.x])) peaks[blockIdx.x]=values[0];
            return;
        }
        if (!t) maximum=values[0];
    } else if (!t) maximum=peaks[blockIdx.x];
    __syncthreads();
    float sum=(Pass==CudaProbPass::Sum && origin && !t) ? sums[blockIdx.x] : 0.f;
    // In the overlapped variant warp zero folds the previous stripe in
    // key order while the remaining warps publish the next one. The same
    // barrier retires readers before their bank can be reused. A final
    // producer-free iteration drains the tail; no partial sums are merged.
    constexpr unsigned Lead=Overlap ? Tile : 0, First=Overlap ? 32 : 0;
    for (unsigned base=0; base<count+Lead; base+=Tile) {
        unsigned bank=Overlap ? (base/Tile)%2 : 0;
        if (base<count && (!Overlap || t>=32)) {
            unsigned size=min(Tile,count-base);
            if (Prefetch) {
                // Independent reads into registers before the exp chain. Only
                // the last stripe can be short. The consumer order is unchanged.
                constexpr unsigned Items=Tile/(N-First);
                static_assert(Tile%(N-First)==0, "whole producer strips");
                float data[Items];
#pragma unroll
                for (unsigned j=0;j<Items;j++) {
                    unsigned i=t-First+j*(N-First);
                    if (i<size) data[j]=p[base+i];
                }
#pragma unroll
                for (unsigned j=0;j<Items;j++) {
                    unsigned i=t-First+j*(N-First);
                    if (i<size) {
                        float v=cuda_salt_expf(__fadd_rn(data[j],-maximum));
                        values[bank*Tile+i]=v;
                        p[base+i]=v;
                    }
                }
            } else for (unsigned i=t-First;i<size;i+=N-First) {
                float v=cuda_salt_expf(__fadd_rn(p[base+i],-maximum));
                values[bank*Tile+i]=v;
                if (Pass==CudaProbPass::Complete || Pass==CudaProbPass::Numerator ||
                    Pass==CudaProbPass::TilePeak) p[base+i]=v;
            }
        }
        if (!Overlap) __syncthreads();
        if (!t && (!Overlap || base!=0)) {
            unsigned size=min(Tile,count-(base-Lead));
            unsigned offset=Overlap ? (1-bank)*Tile : 0;
#pragma unroll 16
            for (unsigned i=0;i<size;++i) sum=__fadd_rn(sum,values[offset+i]);
        }
        __syncthreads();
    }
    if (Pass==CudaProbPass::Sum || Pass==CudaProbPass::Numerator || Pass==CudaProbPass::TilePeak) {
        if (!t) {
            sums[blockIdx.x]=sum;
            if (origin+count==a.source+blockIdx.x/a.heads+1 &&
                (!(sum>0.f) || !isfinite(sum))) cuda_text_fail(a.status);
        }
        return;
    }
    if (!t) {
        denominator=sum;
        if (!(sum>0.f) || !isfinite(sum)) cuda_text_fail(a.status);
    }
    __syncthreads();
    for (unsigned i=t;i<count;i+=N) p[i]=__fdiv_rn(p[i],denominator);
}

/* A warp consumes 32 columns of one query. Across eight warps, read
 * consecutive probabilities and stage a single 64x32 value stripe. Load
 * the next stripe before consuming the previous one. Keep the accumulated
 * output in registers for the entire prefix; never reduce partial sums. */
template<unsigned Rows>
__global__ static void cuda_prefill_rows_av(CudaPrefillAttention a, unsigned n) {
    constexpr unsigned Stripe=64;
    __shared__ float values[Stripe][32], prob[Rows][Stripe];
    unsigned lane=threadIdx.x%32, warp=threadIdx.x/32;
    unsigned row=blockIdx.z*Rows, h=blockIdx.y;
    unsigned col=blockIdx.x*32+lane;
    unsigned first=a.first_task/a.heads+row, live=min(Rows,n-row);
    unsigned count=a.source+first+warp+1;
    const float *v=a.values+(h/a.group)*a.dim+col;
    const float *p=a.scores+(size_t)((row+(warp<live?warp:0))*a.heads+h)*a.stride;
    unsigned full=(a.source+first+1)/Stripe*Stripe;
    float sum=0.f;
    for (unsigned base=0;base<=full;base+=Stripe) {
        float vv[Stripe/Rows], pp[Stripe/32];
        if (base<full) {
#pragma unroll
            for (unsigned i=0;i<Stripe/Rows;i++) vv[i]=v[(size_t)(base+warp+i*Rows)*a.kv_width];
#pragma unroll
            for (unsigned i=0;i<Stripe/32;i++) pp[i]=p[base+lane+i*32];
        }
        if (base) {
#pragma unroll
            for (unsigned i=0;i<Stripe;i++)
                sum=__fadd_rn(sum,__fmul_rn(prob[warp][i],values[i][lane]));
            __syncthreads();
        }
        if (base<full) {
#pragma unroll
            for (unsigned i=0;i<Stripe/Rows;i++) values[warp+i*Rows][lane]=vv[i];
#pragma unroll
            for (unsigned i=0;i<Stripe/32;i++) prob[warp][lane+i*32]=pp[i];
            __syncthreads();
        }
    }
    if (warp<live) {
        for (unsigned k=full;k<count;k++) sum=__fadd_rn(sum,__fmul_rn(p[k],v[(size_t)k*a.kv_width]));
        a.output[((size_t)(first+warp)*a.heads+h)*a.dim+col]=sum;
        if (!isfinite(sum)) cuda_text_fail(a.status);
    }
}

template<unsigned H>
static int cuda_prefill_absolute_rows(CudaPrefillAttention a, uint32_t rows,
        size_t workspace_floats, cudaStream_t stream, uint32_t *launches) {
    if (!rows || !a.heads || !a.group || a.heads%a.group || a.group%H || !a.dim ||
        a.dim%32 || a.window || a.mode!=SALT_TEXT_KV_PRIVATE_ABSOLUTE ||
        a.kv_width!=(size_t)(a.heads/a.group)*a.dim || a.source>a.capacity ||
        rows>a.capacity-a.source || a.stride<a.source+rows || !a.scores ||
        !a.keys || !a.values || !a.queries || !a.output || !a.status ||
        a.new_keys!=a.keys+(size_t)a.source*a.kv_width ||
        a.new_values!=a.values+(size_t)a.source*a.kv_width ||
        rows>65535 || a.heads>65535 || !launches) return -1;
    size_t room=workspace_floats/a.stride/a.heads;
    if (!room) return -1;
    unsigned wave=room>=rows ? rows : (unsigned)room;
    if (wave<rows && wave>=8) wave-=wave%8;
    *launches=0;
    for (unsigned first=0;first<rows;first+=wave) {
        unsigned n=min(wave,rows-first);
        a.first_task=first*a.heads;
        dim3 qk((a.source+first+n+127u)/128u,a.heads/H,(n+7)/8);
        dim3 av(a.dim/32,a.heads,(n+7)/8);
        cuda_prefill_rows_qk<8,H><<<qk,128,0,stream>>>(a,n);
        cuda_prefill_rows_prob<<<n*a.heads,256,0,stream>>>(a);
        cuda_prefill_rows_av<8><<<av,256,0,stream>>>(a,n);
        if (cudaPeekAtLastError()!=cudaSuccess) return -1;
        *launches+=3;
    }
    return 0;
}

/* Each of eight warps owns two heads. Stage a single value stripe
 * across the full GQA group; prefetch its successor into registers.
 * Resume the ordered column fold at the exact preceding stripe result. */
template<unsigned Group>
__global__ static void cuda_prefill_group_av(CudaPrefillAttention a, unsigned origin,
                                             unsigned pitch) {
    constexpr unsigned Width=64, Warps=8, Heads=Group/Warps;
    static_assert(Group%Warps==0,"whole warps");
    __shared__ float v[Width][32], p[Group][Width];
    unsigned row=blockIdx.z, warp=threadIdx.x/32, lane=threadIdx.x%32;
    unsigned col=blockIdx.x*32+lane;
    unsigned end=a.source+row+1;
    if (origin>=end) return;
    unsigned count=min(end-origin,a.stride), full=count/Width*Width;
    const float *value=a.values+(size_t)origin*a.kv_width+blockIdx.y*a.dim+col;
    unsigned first=row*pitch+blockIdx.y*Group+warp;
    unsigned score=row*a.heads+blockIdx.y*Group+warp;
    const float *weight=a.scores+(size_t)score*a.stride;
    float sum[Heads];
#pragma unroll
    for (unsigned j=0;j<Heads;j++)
        sum[j]=origin ? a.output[(size_t)(first+j*Warps)*a.dim+col] : 0.f;
    for (size_t base=0;base<=full;base+=Width) {
        float vv[Width/Warps], pp[Heads][Width/32];
        if (base<full) {
            // CUDA 13.0 sm_121 lowered the uniform pointer induction to a
            // low-word ULEA even with a size_t counter. Add the byte offset
            // to the original lane address with carry, once per stripe.
            const float *stripe;
            asm volatile("add.u64 %0, %1, %2;" : "=l"(stripe)
                         : "l"(value), "l"(base*a.kv_width*sizeof(float)));
#pragma unroll
            for (unsigned i=0;i<Width/Warps;i++) vv[i]=stripe[(size_t)(warp+i*Warps)*a.kv_width];
#pragma unroll
            for (unsigned j=0;j<Heads;j++)
#pragma unroll
                for (unsigned i=0;i<Width/32;i++) pp[j][i]=weight[(size_t)j*Warps*a.stride+base+lane+i*32];
        }
        if (base) {
#pragma unroll
            for (unsigned i=0;i<Width;i++) {
                float x=v[i][lane];
#pragma unroll
                for (unsigned j=0;j<Heads;j++)
                    sum[j]=__fadd_rn(sum[j],__fmul_rn(p[warp+j*Warps][i],x));
            }
            __syncthreads();
        }
        if (base<full) {
#pragma unroll
            for (unsigned i=0;i<Width/Warps;i++) v[warp+i*Warps][lane]=vv[i];
#pragma unroll
            for (unsigned j=0;j<Heads;j++)
#pragma unroll
                for (unsigned i=0;i<Width/32;i++) p[warp+j*Warps][lane+i*32]=pp[j][i];
            __syncthreads();
        }
    }
#pragma unroll
    for (unsigned j=0;j<Heads;j++) {
        for (size_t k=full;k<count;k++)
            sum[j]=__fadd_rn(sum[j],__fmul_rn(weight[(size_t)j*Warps*a.stride+k],value[(size_t)k*a.kv_width]));
        a.output[(size_t)(first+j*Warps)*a.dim+col]=sum[j];
        if (!isfinite(sum[j])) cuda_text_fail(a.status);
    }
}

/* Column-ordered outer products. The grid's fast axis enumerates every
 * independent query tile for the same keys before advancing the history.
 * The 16-column transpose is padded by two to separate the half-warps. */
template<unsigned Group, unsigned Rows, bool PublishPeak=false, bool AsyncQK=false>
__global__ static void cuda_prefill_qk_outer(CudaPrefillAttention a, unsigned n,
                                             unsigned pitch, float *tile_peaks=nullptr) {
    constexpr unsigned K=128, T=Rows*Group, M=K/16, N=T/16;
    static_assert(T%16==0,"whole query fragments");
    unsigned key=blockIdx.y*K, row=blockIdx.x*Rows, group=blockIdx.z;
    unsigned tid=threadIdx.x, x=tid%16, y=tid/16;
    unsigned live=min(Rows,n-row), limit=a.source+row+live;
    if (key>=limit) return;
    float acc[N][M]={};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (AsyncQK) {
        // Two shared banks of eight features. Each lane copies a float pair;
        // two pad words spread the half-warp reads across memory banks.
        constexpr unsigned Chunk=8, Copies=(K+T)*Chunk/512;
        static_assert(!AsyncQK || (K+T)*Chunk%512==0, "whole copy rounds");
        __shared__ __align__(8) float panel[2][K+T][Chunk+2];
        for (unsigned d=0,bank=0;d<=a.dim;d+=Chunk,bank^=1) {
            if (d<a.dim) {
#pragma unroll
                for (unsigned j=0;j<Copies;j++) {
                    unsigned i=2*(tid+256*j), line=i/Chunk, col=i%Chunk;
                    unsigned dst=__cvta_generic_to_shared(&panel[bank][line][col]);
                    bool is_key=line<K;
                    unsigned ix=is_key ? key+line :
                        (row+(line-K)/Group)*pitch+group*Group+(line-K)%Group;
                    bool valid=is_key ? ix<limit : (line-K)/Group<live;
                    const float *src=is_key ?
                        a.keys+(size_t)(valid?ix:0)*a.kv_width+group*a.dim :
                        a.queries+(size_t)(valid?ix:0)*a.dim;
                    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;"
                                 :: "r"(dst), "l"(src+d+col), "r"(valid?8:0) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
            }
            if (!d) continue;
            // Leave the newest group in flight. Drain it on the last pass.
            if (d<a.dim) asm volatile("cp.async.wait_group 1;" ::: "memory");
            else asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncthreads();
#pragma unroll
            for (unsigned c=0;c<Chunk;c++) {
                float v[M];
#pragma unroll
                for (unsigned i=0;i<M;i++) v[i]=panel[1-bank][x+i*16][c];
#pragma unroll
                for (unsigned j=0;j<N;j++) {
                    float q=panel[1-bank][K+y+j*16][c];
#pragma unroll
                    for (unsigned i=0;i<M;i++) acc[j][i]=__fadd_rn(acc[j][i],__fmul_rn(q,v[i]));
                }
            }
            __syncthreads(); // Retire all readers before the next copy.
        }
    } else
#endif
    {
        __shared__ float keys[16][K+2], queries[16][T+2];
        for (unsigned d=0;d<a.dim;d+=16) {
#pragma unroll
            for (unsigned i=0;i<M;i++) {
                unsigned k=key+y+i*16;
                keys[x][y+i*16]=k<limit ? a.keys[(size_t)k*a.kv_width+group*a.dim+d+x] : 0.f;
            }
#pragma unroll
            for (unsigned j=0;j<N;j++) {
                unsigned t=y+j*16, r=t/Group;
                unsigned h=(row+r)*pitch+group*Group+t%Group;
                queries[x][t]=r<live ? a.queries[(size_t)h*a.dim+d+x] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (unsigned c=0;c<16;c++) {
                float v[M];
#pragma unroll
                for (unsigned i=0;i<M;i++) v[i]=keys[c][x+i*16];
#pragma unroll
                for (unsigned j=0;j<N;j++) {
                    float q=queries[c][y+j*16];
#pragma unroll
                    for (unsigned i=0;i<M;i++) acc[j][i]=__fadd_rn(acc[j][i],__fmul_rn(q,v[i]));
                }
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (unsigned j=0;j<N;j++) {
        unsigned t=y+j*16, r=row+t/Group, task=r*a.heads+group*Group+t%Group;
        float peak=-1.f/0.f;
        unsigned at=K;
#pragma unroll
        for (unsigned i=0;i<M;i++) {
            unsigned offset=x+i*16, k=key+offset;
            if (r<n && k<=a.source+r) {
                float score=__fmul_rn(acc[j][i],a.scale);
                a.scores[(size_t)task*a.stride+k]=score;
                if (PublishPeak && score>peak) { peak=score; at=offset; }
            }
        }
        if (PublishPeak) {
            // One half-warp owns all 128 positions for this query. Carry
            // the earliest index as well, including ties between +/- zero.
#pragma unroll
            for (unsigned d=8;d;d/=2) {
                float other=__shfl_down_sync(0xffffffffu,peak,d,16);
                unsigned pos=__shfl_down_sync(0xffffffffu,at,d,16);
                if (other>peak || (other==peak && pos<at)) { peak=other; at=pos; }
            }
            if (!x && r<n && key<=a.source+r)
                tile_peaks[(size_t)task*gridDim.y+blockIdx.y]=peak;
        }
    }
}

/* Each value stripe feeds a whole group of heads. A column owner carries
 * an independent sum per head. With deferred division, stage the original
 * rounded probability once per column tile, not once per output element. */
template<unsigned Heads, unsigned Cols, unsigned Warps, unsigned Width,
         bool Deferred=false, unsigned Rows=1, bool Fragments=false>
__global__ static void cuda_prefill_av_panel(CudaPrefillAttention a, unsigned pitch,
                                             const float *sums=nullptr) {
    constexpr unsigned Threads=Warps*32, Step=Threads/Cols, N=Heads/Step;
    static_assert(Heads%Step==0 && Width%32==0 && Width%Step==0,"whole tiles");
    // A paired block handles half the heads of each of two adjacent rows.
    // They share V, but not the causal endpoint, divisor, or output stride.
    static_assert(Rows==1 || (Rows==2 && Heads%2==0 && Cols%2==0 && Width%(2*Step)==0),
                  "whole row pairs");
    constexpr unsigned H=Heads/Rows, Unroll=Rows==1 ? Width : 8;
    __shared__ float v[Width][Cols];
    __shared__ __align__(16) float p[Heads][Width];
    unsigned row=blockIdx.z*Rows, h=blockIdx.y*H, t=threadIdx.x;
    unsigned col=blockIdx.x*Cols+t%Cols, count=a.source+row+1;
    const float *value=a.values+(h/a.group)*a.dim+col;
    const float *weight=a.scores+(size_t)(row*a.heads+h)*a.stride;
    constexpr unsigned Loads=Heads*Width/Threads;
    static_assert(Heads*Width%Threads==0 && Threads%Cols==0,"integral work");
    float divisor[Loads];
    if (Deferred) {
#pragma unroll
        for (unsigned i=0;i<Loads;i++) {
            unsigned z=(t+i*Threads)/Width;
            divisor[i]=sums[(row+z/H)*a.heads+h+z%H];
        }
    }
    unsigned full=count/Width*Width;
    float sum[N]={};
    for (unsigned base=0;base<=full;base+=Width) {
        float val[Width/Step], prob[Heads*Width/Threads];
        if (base<full) {
            if (Rows==2) {
                // Keep the full byte carry when the view crosses a 4 GiB boundary.
                const float *stripe;
                asm volatile("add.u64 %0, %1, %2;" : "=l"(stripe)
                             : "l"(value-t%Cols), "l"((size_t)base*a.kv_width*sizeof(float)));
#pragma unroll
                for (unsigned i=0;i<Width/(2*Step);i++) {
                    unsigned u=2*(t+i*Threads);
                    float2 x=__ldg((const float2 *)(stripe+(u/Cols)*a.kv_width+u%Cols));
                    val[2*i]=x.x; val[2*i+1]=x.y;
                }
            } else {
#pragma unroll
                for (unsigned i=0;i<Width/Step;i++) val[i]=value[(size_t)(base+t/Cols+i*Step)*a.kv_width];
            }
#pragma unroll
            for (unsigned i=0;i<Heads*Width/Threads;i++) {
                unsigned u=t+i*Threads, z=u/Width;
                prob[i]=weight[(size_t)((z/H)*a.heads+z%H)*a.stride+base+u%Width];
            }
        }
        if (base) {
            if (Fragments) {
                // Group four consecutive probabilities per shared-memory read.
                // One owner still consumes every key in order for each output.
#pragma unroll 2
                for (unsigned k=0;k<Width;k+=4) {
                    float4 f[N];
#pragma unroll
                    for (unsigned j=0;j<N;j++)
                        f[j]=*reinterpret_cast<const float4 *>(&p[t/Cols+j*Step][k]);
                    float x[4];
#pragma unroll
                    for (unsigned i=0;i<4;i++) x[i]=v[k+i][t%Cols];
#pragma unroll
                    for (unsigned j=0;j<N;j++) {
                        sum[j]=__fadd_rn(sum[j],__fmul_rn(f[j].x,x[0]));
                        sum[j]=__fadd_rn(sum[j],__fmul_rn(f[j].y,x[1]));
                        sum[j]=__fadd_rn(sum[j],__fmul_rn(f[j].z,x[2]));
                        sum[j]=__fadd_rn(sum[j],__fmul_rn(f[j].w,x[3]));
                    }
                }
            } else {
#pragma unroll Unroll
                for (unsigned k=0;k<Width;k++) {
                    float x=v[k][t%Cols];
#pragma unroll
                    for (unsigned j=0;j<N;j++) sum[j]=__fadd_rn(sum[j],__fmul_rn(p[t/Cols+j*Step][k],x));
                }
            }
            __syncthreads();
        }
        if (base<full) {
#pragma unroll
            for (unsigned i=0;i<Width/Step;i++) {
                unsigned u=Rows==2 ? 2*(t+(i/2)*Threads)+i%2 : t+i*Threads;
                v[u/Cols][u%Cols]=val[i];
            }
#pragma unroll
            for (unsigned i=0;i<Heads*Width/Threads;i++) {
                unsigned u=t+i*Threads;
                p[u/Width][u%Width]=Deferred ? __fdiv_rn(prob[i],divisor[i]) : prob[i];
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (unsigned j=0;j<N;j++) {
        unsigned z=t/Cols+j*Step, hrel=(z/H)*a.heads+z%H;
        for (unsigned k=full;k<count+z/H;k++) {
            float w=weight[(size_t)hrel*a.stride+k];
            if (Deferred) w=__fdiv_rn(w,sums[row*a.heads+h+hrel]);
            sum[j]=__fadd_rn(sum[j],__fmul_rn(w,value[(size_t)k*a.kv_width]));
        }
        a.output[(size_t)((row+z/H)*pitch+h+z%H)*a.dim+col]=sum[j];
        if (!isfinite(sum[j])) cuda_text_fail(a.status);
    }
}

/* Absolute causal PREFILL. Fixed key stripes, never a context-sized query
 * batch limit. Peak, denominator and AV all see the same rounded dots.
 * Where the prefix fits one stripe, retain it through normalization. */
template<unsigned Group, bool Matrix, unsigned AvWidth, unsigned QRows, bool Overlap, bool PairRows, bool Fragments, bool AsyncQK>
static int cuda_prefill_group_tile(CudaPrefillAttention a, uint32_t rows,
        size_t workspace_floats, cudaStream_t stream, uint32_t *launches, unsigned pitch,
        float *denominators, size_t scratch_floats) {
    if (!rows || rows>65535 || !a.heads || a.heads>65535 || a.group!=Group ||
        a.heads%Group || !a.dim || a.dim%32 || a.window ||
        a.mode!=SALT_TEXT_KV_PRIVATE_ABSOLUTE || a.kv_width!=(size_t)(pitch/Group)*a.dim ||
        a.source>a.capacity || rows>a.capacity-a.source || a.stride<a.source+rows ||
        !a.keys || !a.values || !a.queries || !a.output || !a.status || !a.scores || !launches ||
        a.new_keys!=a.keys+(size_t)a.source*a.kv_width ||
        a.new_values!=a.values+(size_t)a.source*a.kv_width) return -1;
    constexpr unsigned Rows=2;
    unsigned end=a.source+rows, tasks=rows*a.heads;
    size_t room=workspace_floats/tasks;
    if (room<130 || (denominators && scratch_floats<tasks)) return -1;
    bool single=end<=room;
    unsigned width=single ? end : (unsigned)((room-2)/128*128);
    a.first_task=0; a.stride=width;
    if (Fragments && single) {
        // Use only spare score words. At a tight capacity boundary keep
        // the original base, never shorten the panel or change the pitch.
        const size_t skip=((128-((uintptr_t)a.scores%128))%128)/sizeof(float);
        if (skip<=workspace_floats-(size_t)tasks*width) a.scores+=skip;
    }
    float *peak=single ? nullptr : a.scores+(size_t)tasks*width;
    float *sum=single ? nullptr : peak+tasks;
    dim3 av(a.dim/32,a.heads/Group,rows);
    // The complete history fits this panel. Preserve physical pitch across
    // independently scheduled KV groups. Smaller tails and constrained
    // scratch keep the striped implementation below.
    if (Matrix && Group==16 && single && rows>=8 && end<=65535u*128u) {
        static_assert(QRows>0 && QRows<=16, "whole query fragments");
        dim3 grid((rows+QRows-1)/QRows,(end+127)/128,a.heads/Group);
        // One stream reuses the two planes only once AV has retired.
        if (denominators && scratch_floats >= (size_t)tasks*(1u+grid.y)) {
            float *tiles=denominators+tasks;
            if (AsyncQK && ((uintptr_t)a.queries | (uintptr_t)a.keys)%alignof(float2)==0)
                cuda_prefill_qk_outer<16,QRows,true,AsyncQK><<<grid,256,0,stream>>>(a,rows,pitch,tiles);
            else
                cuda_prefill_qk_outer<16,QRows,true><<<grid,256,0,stream>>>(a,rows,pitch,tiles);
            constexpr unsigned Threads=PairRows ? 128 : (Overlap ? 192 : 256);
            cuda_prefill_rows_prob<CudaProbPass::TilePeak,Overlap,PairRows><<<tasks,Threads,0,stream>>>(
                a,0,tiles,denominators);
        } else {
            cuda_prefill_qk_outer<16,QRows><<<grid,256,0,stream>>>(a,rows,pitch);
            if (denominators)
                cuda_prefill_rows_prob<CudaProbPass::Numerator><<<tasks,256,0,stream>>>(
                    a,0,nullptr,denominators);
            else cuda_prefill_rows_prob<><<<tasks,256,0,stream>>>(a);
        }
        // Charge one shared V tile to two query rows where both are live.
        // An odd panel or an unaligned view retains the scalar loader.
        if (PairRows && denominators && rows%2==0 && a.kv_width%2==0 &&
            (uintptr_t)a.values%alignof(float2)==0) {
            dim3 pairs(a.dim/32,a.heads/8,rows/2);
            cuda_prefill_av_panel<16,32,4,96,true,2,Fragments><<<pairs,128,0,stream>>>(a,pitch,denominators);
        } else if (denominators)
            cuda_prefill_av_panel<16,32,4,AvWidth,true><<<av,128,0,stream>>>(a,pitch,denominators);
        else cuda_prefill_av_panel<16,32,4,32><<<av,128,0,stream>>>(a,pitch);
        *launches=3;
        return cudaPeekAtLastError()==cudaSuccess ? 0 : -1;
    }
    *launches=0;
    for (unsigned pass=single ? 2 : 0;pass<3;pass++) {
        unsigned stripes=(end-1)/width+1;
        for (unsigned k=0;k<stripes;k++) {
            unsigned origin=(pass ? k : stripes-1-k)*width;
            unsigned span=min(end-origin,width);
            // Peak is order-independent with explicit tie selection. End its
            // reverse walk on stripe zero and consume those dots again for
            // the first denominator stripe. Neither ordered fold reverses.
            if (pass!=1 || k) {
                dim3 qk((span+127)/128,a.heads/Group,(rows+Rows-1)/Rows);
                cuda_prefill_rows_qk<Rows,Group><<<qk,128,0,stream>>>(a,rows,origin,pitch);
                ++*launches;
            }
            if (single) cuda_prefill_rows_prob<><<<tasks,256,0,stream>>>(a);
            else if (!pass) cuda_prefill_rows_prob<CudaProbPass::Peak><<<tasks,256,0,stream>>>(a,origin,peak,sum);
            else if (pass==1) cuda_prefill_rows_prob<CudaProbPass::Sum><<<tasks,256,0,stream>>>(a,origin,peak,sum);
            else cuda_prefill_rows_prob<CudaProbPass::Divide><<<tasks,256,0,stream>>>(a,origin,peak,sum);
            if (pass==2) cuda_prefill_group_av<Group><<<av,256,0,stream>>>(a,origin,pitch);
            if (cudaPeekAtLastError()!=cudaSuccess) return -1;
            *launches+=pass==2 ? 2 : 1;
        }
    }
    return 0;
}

/* The caller selects query and AV tiles for the active history. A panel
 * that fits reuses the dots across both reductions. Smaller workspaces
 * stream through the same bounded key stripe. */
template<unsigned Group, unsigned Panel, bool Matrix=false, unsigned AvWidth=32,
         unsigned QRows=8, bool Overlap=false, bool PairRows=false,
         bool Fragments=false, bool AsyncQK=false>
static int cuda_prefill_grouped(CudaPrefillAttention a, uint32_t rows,
        size_t workspace_floats, cudaStream_t stream, uint32_t *launches,
        float *denominators=nullptr, size_t scratch_floats=0) {
    static_assert(Panel>0 && Panel<=65535,"query panel");
    if (!launches || !rows || rows>65535 || !a.keys || !a.values || !a.new_keys || !a.new_values ||
        !a.queries || !a.output || !a.heads || a.heads>65535 || a.heads%Group ||
        a.source>a.capacity || rows>a.capacity-a.source || a.stride<a.source+rows ||
        a.new_keys!=a.keys+(size_t)a.source*a.kv_width ||
        a.new_values!=a.values+(size_t)a.source*a.kv_width) return -1;
    *launches=0;
    for (unsigned off=0;off<rows;) {
        unsigned n=min(Panel,rows-off);
        // A full KV group shares one time axis. When multiple groups would
        // spill the panel, serialize independent groups, never queries or
        // partial sums. Keep physical row strides and final output addresses.
        unsigned width=workspace_floats/n/a.heads >= a.source+n ? a.heads : Group;
        for (unsigned head=0;head<a.heads;head+=width) {
            CudaPrefillAttention view=a;
            view.heads=width;
            view.queries+=(size_t)head*a.dim;
            view.output+=(size_t)head*a.dim;
            size_t col=(size_t)(head/Group)*a.dim;
            view.keys+=col; view.values+=col;
            view.new_keys+=col; view.new_values+=col;
            unsigned issued=0;
            if (cuda_prefill_group_tile<Group,Matrix,AvWidth,QRows,Overlap,PairRows,Fragments,AsyncQK>(view,n,workspace_floats,stream,
                    &issued,a.heads,denominators,scratch_floats)) return -1;
            *launches+=issued;
        }
        a.source+=n;
        a.new_keys+=(size_t)n*a.kv_width;
        a.new_values+=(size_t)n*a.kv_width;
        a.queries+=(size_t)n*a.heads*a.dim;
        a.output+=(size_t)n*a.heads*a.dim;
        off+=n;
    }
    return 0;
}

template<unsigned H>
static int cuda_prefill_tiles(CudaPrefillAttention a, uint32_t rows,
        size_t workspace_floats, cudaStream_t stream, uint32_t *launches) {
    if (!rows || !a.heads || !a.group || a.heads % a.group || a.group % H ||
        !a.dim || a.dim % 128u || !a.stride || !a.scores ||
        rows > UINT32_MAX / a.heads || rows > UINT32_MAX - a.source ||
        (a.stride < a.source + rows && (!a.window || a.stride < a.window))) return -1;
    const uint32_t tasks = rows * a.heads;
    const size_t capacity = workspace_floats / a.stride;
    const uint32_t wave = (uint32_t)(capacity < tasks ? capacity : tasks) / H * H;
    if (!wave || wave / H > 65535u) return -1;
    /* Use the portable 48 KiB limit, leaving room for the two scalars. */
    const size_t bytes = a.stride * sizeof(float);
    const size_t smem = bytes <= 48u * 1024u - 16u ? bytes : 0;
    *launches = 0;
    for (a.first_task = 0; a.first_task < tasks;) {
        uint32_t n = tasks - a.first_task;
        if (n > wave) n = wave;
        dim3 qk((a.stride + 127u) / 128u, n / H), av(a.dim / 128u, n / H);
        cuda_prefill_qk<H><<<qk, 128, 0, stream>>>(a);
        cuda_prefill_probabilities<<<n, 256, smem, stream>>>(a, smem != 0);
        cuda_prefill_av<H><<<av, 128, 0, stream>>>(a);
        if (cudaPeekAtLastError() != cudaSuccess) return -1;
        *launches += 3u;
        a.first_task += n;
    }
    return 0;
}
#endif
