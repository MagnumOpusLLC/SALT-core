/* GB10 realization of the C token program. The graph captures addresses,
 * not positions. Its stream callbacks own the same C rotation transitions
 * as the ordinary executor; no callback makes a CUDA call. */
#include "glimmer.h"
#include "salt/manifest.h"
#include "gpu_cuda_text_kv.cuh"
#include "glimmer_leaves.cuh"
#ifdef GL_CUDA_FFN_PAIR
#include "fractional_cuda_pair.cuh"
#include "silu_cuda.cuh"
#endif
#include "gpu_cuda_prefill.cuh"
#ifdef GL_CUDA_FFN_DP4A
#include "fractional_cuda_dp4a.cuh"
#endif
#if defined(GL_CUDA_FFN_STAGES) || defined(GL_CUDA_PREFILL_PROJECTIONS)
#include "fractional_cuda_wide.cuh"
#endif
#ifdef GL_BF16_ATTENTION
#include "attention_bf16.cuh"
#endif

namespace {
#define GL_CHECK(call) do { if ((call) != cudaSuccess) return -1; } while (0)
using Edge = decltype(Glimmer::cuda)::GlEdge;
static cudaStream_t stream_of(Glimmer *g) { return (cudaStream_t)g->device.queue; }

#ifndef GL_RESIDENT
/* No CUDA API, allocation, or transfer on the rotation thread. At the
 * boundary, all users of the preceding bank have already completed. */
static void CUDART_CB boundary(void *arg) {
    Edge *e = (Edge *)arg;
    Glimmer *g = (Glimmer *)e->owner;
    auto &c = g->cuda;
    if (c.host_error) return;
    GlRotation *r = &g->rotation;
    int phase = r->phase, layer = e->layer;
    int parts = phase == 2 ? 1 : r->target_parts;
    int count = phase == 2 ? int(DF_LAYERS) : LAYERS * parts;
    GlTraffic &t = phase == 2 ? r->draft_traffic : r->traffic[phase];
    if (layer && gl_rotation_leave(r, layer - 1)) c.host_error = 1;
    if (layer && !c.host_error) {
        t.layer_ns += r->compute_end - r->compute_begin;
        if (layer % parts == 0) c.visits[phase]++;
    }
    if (layer < count && !c.host_error &&
        (gl_rotation_enter(r, layer, phase) || gl_memory(g, nullptr))) c.host_error = 1;
    if (c.host_error) {
        /* No new generation can start after a failed walk. Drain any
         * outstanding writes before the remainder of this graph retires. */
        gl_rotation_close(r);
    }
}

static void CUDART_CB head_start(void *arg) {
    ((Glimmer *)arg)->cuda.head_begin = salt_manifest_now_ns();
}
static void CUDART_CB head_done(void *arg) {
    Glimmer *g = (Glimmer *)arg;
    g->rotation.traffic[g->rotation.phase].head_ns += salt_manifest_now_ns()-g->cuda.head_begin;
}
#endif

static int fence(Glimmer *g, int phase) {
    GL_CHECK(cudaStreamSynchronize(stream_of(g)));
    g->cuda.waits[phase]++;
    return g->cuda.host_error || g->cuda.status ? -1 : 0;
}

static void norm(Glimmer *g, const float *x, float *y, int rows, const float *gain) {
    cuda_text_rmsnorm_ledger_rows<<<rows,256,H*sizeof(float),stream_of(g)>>>(
        x,H,(const unsigned char *)gain,SALT_TENSOR_ENCODING_F32,y,H,rows,H,
        1e-5f,gain != nullptr,&g->cuda.status);
}

static void residual_rows(Glimmer *g, const float *skip, float *y, int rows, const float *gain) {
    cuda_text_residual_postnorm_ledger_rows<<<rows,256,H*sizeof(float),stream_of(g)>>>(
        skip,g->projected,(const unsigned char *)gain,SALT_TENSOR_ENCODING_F32,
        y,rows,H,1e-8f,&g->cuda.status);
}

/* Qwen's row/head layout, with Glimmer's exact scale and local-only RoPE.
 * One lane consumes the original ascending square terms. */
__global__ static void transform_heads(Glimmer *g, float *x, int heads, int start,
        int capacity, const float *gain, bool query, bool rope, bool absolute_kv) {
    int t = blockIdx.x / heads, j = threadIdx.x;
    int pos = (start < 0 ? g->position : start) + t;
    int row = absolute_kv ? pos % capacity : t;
    x += (row * heads + blockIdx.x % heads) * DIM;
    __shared__ float a[DIM], inv;
    float v = x[j];
    a[j] = __fmul_rn(v,v);
    __syncthreads();
    if (!j) {
        float s = 0;
        #pragma unroll 8
        for (int i = 0; i < DIM; i++) s = __fadd_rn(s,a[i]);
        inv = cuda_salt_rsqrtf(__fadd_rn(__fdiv_rn(s,(float)DIM),1e-5f));
    }
    __syncthreads();
    v = __fmul_rn(v,inv);
    if (gain) v = __fmul_rn(v,gain[j]);
    if (query) v = __fmul_rn(v,3.87f);
    a[j] = v;
    __syncthreads();
    if (rope) {
        int k = j % (DIM/2);
#ifdef GL_LONG_CUDA
        float c = pos < CONTEXT ? g->cosine[pos][k] : gl_long(g)->cosine[pos-CONTEXT][k];
        float s = pos < CONTEXT ? g->sine[pos][k] : gl_long(g)->sine[pos-CONTEXT][k];
#else
        float c = g->cosine[pos][k], s = g->sine[pos][k];
#endif
        v = j < DIM/2 ? v*c - a[j+DIM/2]*s : v*c + a[j-DIM/2]*s;
    }
    x[j] = v;
}

/* Only the trained proposal attends to the entire mask block. Target
 * queries see exactly [first, position+t]. No score or KV copy-back. */
__device__ static inline float kv_value(float v) { return v; }
#ifdef GL_INT4
__device__ static inline float kv_value(uint16_t v) { return __uint_as_float((unsigned)v<<16); }
#endif

template<bool Draft, class Storage>
__global__ static void attend_rows(Glimmer *g, const Storage *keys, const Storage *values,
                                  int capacity, int rows, float scale) {
    constexpr int width = Draft ? DF_KV : KV;
    int t = blockIdx.x / HEADS, h = blockIdx.x % HEADS, j = threadIdx.x;
    int kv = h / (Q / width) * DIM;
    int end = g->position + (Draft ? rows : t + 1);
    int first = Draft ? max(0,g->position - WINDOW + 1) :
                (capacity == RING ? max(0,end - WINDOW) : 0);
    int n = end - first;
    __shared__ float q[DIM], short_scores[CONTEXT], peak, den;
    float *scores = short_scores;
#if defined(GL_LONG_CUDA) && !defined(GL_BF16_ATTENTION)
    if (!Draft && n > CONTEXT) scores = gl_long(g)->scores[blockIdx.x];
#endif
    q[j] = g->queries[blockIdx.x * DIM + j];
    __syncthreads();
    for (int r = j; r < n; r += DIM) {
        const Storage *key = keys + ((first+r) % capacity) * width + kv;
        float s = 0;
        #pragma unroll 8
        for (int k = 0; k < DIM; k++) s = __fadd_rn(s,__fmul_rn(q[k],kv_value(key[k])));
        scores[r] = __fmul_rn(s,scale);
    }
    __syncthreads();
    if (!j) {
        float m = -INFINITY;
        for (int r = 0; r < n; r++) if (scores[r] > m) m = scores[r];
        peak = m;
    }
    __syncthreads();
    for (int r = j; r < n; r += DIM) scores[r] = cuda_salt_expf(scores[r]-peak);
    __syncthreads();
    if (!j) {
        float s = 0;
        #pragma unroll 8
        for (int r = 0; r < n; r++) s = __fadd_rn(s,scores[r]);
        if (!(s > 0) || !isfinite(s)) cuda_text_fail(&g->cuda.status);
        den = s;
    }
    __syncthreads();
    for (int r = j; r < n; r += DIM) scores[r] = __fdiv_rn(scores[r],den);
    __syncthreads();
    float y = 0;
    for (int r = 0; r < n; r++)
        y = __fadd_rn(y,__fmul_rn(scores[r],kv_value(values[((first+r)%capacity)*width+kv+j])));
    g->attention[blockIdx.x * DIM + j] = y;
}

__global__ static void gate_values(float *x, const float *gate, const float *up, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float y = __fdiv_rn(x[i],__fadd_rn(1.f,cuda_salt_expf(-gate[i])));
    x[i] = up ? __fmul_rn(y,up[i]) : y;
}

__global__ static void tap_rows(Glimmer *g, const float *x, int tap, int tile, bool decode) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int r = (decode ? g->position : tile) + i/H - g->draft->context_end;
    if (r >= 0 && r < WINDOW-1) g->draft->features[r*DF_INPUT + tap*H + i%H] = x[i];
    if (r >= WINDOW-1) cuda_text_fail(&g->cuda.status);
}

__global__ static void scale_rows(float *x, int n) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < n) x[i] = __fmul_rn(x[i],0.19611613513818404f);
}

__device__ static void best(float &v, int &id) {
    for (int k = 16; k; k >>= 1) {
        float x = __shfl_xor_sync(~0u,v,k);
        int y = __shfl_xor_sync(~0u,id,k);
        if (x > v || (x == v && y < id)) { v = x; id = y; }
    }
}

__global__ static void pick(Glimmer *g, const float *x, int *ids) {
    __shared__ float scores[32];
    __shared__ int tokens[32];
    int j = threadIdx.x, id = VOCAB;
    float v = -INFINITY;
    for (int i = j; i < VOCAB; i += blockDim.x) {
        float a = x[blockIdx.x*VOCAB+i];
        if (!isfinite(a)) cuda_text_fail(&g->cuda.status);
        if (a > v) { id = i; v = a; }
    }
    best(v,id);
    if (!(j%32)) { scores[j/32] = v; tokens[j/32] = id; }
    __syncthreads();
    if (j < 32) {
        v = scores[j]; id = tokens[j]; best(v,id);
        if (!j) ids[blockIdx.x] = id;
    }
}

#ifdef GL_INT4
/* Quantize once before the projection fork. Each warp sums one complete
 * integer group; only the maximum is shared between warps. */
__global__ static void pack_rows(Glimmer *g, const float *x, int cols) {
    int t = blockIdx.x, j = threadIdx.x, lane = j%32;
    x += t*cols;
    __shared__ unsigned maxima[8];
    __shared__ float scale;
    unsigned peak = 0;
    for (int i=j; i<cols; i+=256) {
        float a=x[i];
        if (!isfinite(a)) cuda_text_fail(&g->cuda.status);
        peak=max(peak,__float_as_uint(fabsf(a)));
    }
    peak=__reduce_max_sync(~0u,peak);
    if (!lane) maxima[j/32]=peak;
    __syncthreads();
    if (!j) {
        for (int i=0;i<8;i++) peak=max(peak,maxima[i]);
        scale=salt_codec::step(__uint_as_float(peak),127);
        if (!isfinite(scale)) cuda_text_fail(&g->cuda.status);
        g->scales[t]=scale;
    }
    __syncthreads();
    for (int group=j/32; group<cols/256; group+=8) {
        int sum=0;
        #pragma unroll
        for (int c=0;c<256;c+=32) {
            int i=group*256+c+lane;
            int q=salt_codec::quant(__fdiv_rn(x[i],scale),-127,127);
            g->codes[t*cols+i]=(int8_t)q;
            sum+=q;
        }
        sum=__reduce_add_sync(~0u,sum);
        if (!lane) g->sums[t*(cols/256)+group]=sum;
    }
}

/* The compact seats are authoritative. Rehydrate only the causal span
 * into the existing single-layer view. Capture never freezes position. */
template<bool Local>
__global__ static void stage_cached(Glimmer *g, int layer, int tile, int rows,
                                    bool same_layer = false) {
    int start=tile<0 ? g->position : tile;
    // Only the first attention tile of a layer visit shares its work plane
    // with a predecessor layer. Split decode reads compact KV in the tile.
    int first=Local ? max(0,start-WINDOW+1) : (same_layer && tile>=0 ? start : 0);
#ifdef GL_BF_SPLIT
    if (!Local && tile<0) first=start;
#endif
    int side=blockIdx.y;
    float *work=side ? g->values : g->keys;
#if defined(GL_LONG_CUDA) && !defined(GL_BF16_ATTENTION)
    if (!Local) work=side ? gl_long(g)->view.global.values : gl_long(g)->view.global.keys;
#endif
    auto &cache=g->cached[side];
    constexpr int stride=Local ? KV : KV/32;
    for (int i=first*stride+blockIdx.x*blockDim.x+threadIdx.x;
         i<(start+rows)*stride; i+=gridDim.x*blockDim.x) {
        if (Local) {
            int at=i%(RING*KV);
            auto &v=cache.local[layer-layer/4][at];
            if (i>=start*KV) v=__float_as_uint(salt_cuda_b16(work[at]))>>16;
            work[at]=__uint_as_float((unsigned)v<<16);
        } else {
#ifdef GL_LONG_CUDA
            auto &v = i < CONTEXT*stride ? cache.global[layer/4][i] :
                gl_long(g)->history[side][layer/4][i-CONTEXT*stride];
#else
            auto &v=cache.global[layer/4][i];
#endif
#ifdef GL_BF16_ATTENTION
            // Only new K/V projections occupy the short input plane. The
            // immutable history is decoded once per layer visit, to BF16.
            int input=i-start*stride;
#else
            int input=i;
#endif
            if (i>=start*stride && salt_codec::salt_fractional_store32(work+32*input,&v)) {
                cuda_text_fail(&g->cuda.status);
                return;
            }
#ifdef GL_BF16_ATTENTION
#ifdef GL_BF_SPLIT
            if (tile<0) continue;
#endif
            auto &view=gl_long(g)->view.global;
            uint16_t *dst=(side ? view.values : view.keys)+32*i;
            float decoded[32];
            salt_codec::salt_fractional_load32(&v,decoded);
#pragma unroll
            for (int j=0;j<32;j+=2) {
                unsigned bits=gl_bf::pair(decoded[j],decoded[j+1]);
                dst[j]=(uint16_t)bits;
                dst[j+1]=(uint16_t)(bits>>16);
            }
#else
            salt_codec::salt_fractional_load32(&v,work+32*i);
#endif
        }
    }
}

__global__ static void draft_cache(Glimmer *g, int layer, int start) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    auto &d=*g->draft;
    /* DFlash sees at most WINDOW-1 history rows plus the proposed block. */
    int at = (start*DF_KV+i) % (CONTEXT*DF_KV);
    d.keys[layer][at]=__float_as_uint(salt_cuda_b16(g->mlp[i]))>>16;
    d.values[layer][at]=__float_as_uint(salt_cuda_b16(g->up[i]))>>16;
}
#endif

#ifndef GL_INT4
/* Geometry and opt-in measurements only. The shared projection family
 * owns tiling and kernels. Capture resolves the active width at startup. */
#ifndef GL_Q4_BANDS
#define GL_Q4_BANDS 1
#endif
static constexpr SaltQ4Policy target_q4 = {
    SALT_Q4_PANEL,
#ifdef GL_FFN_DOWN
    F, H,
#else
    0, 0,
#endif
#ifdef GL_FFN_PANEL2
    F, H,
#else
    0, 0,
#endif
#ifdef GL_PACKED
    SALT_Q4_PACKED8
#elif defined(GL_BATCH64)
    SALT_Q4_BATCH64
#else
    SALT_Q4_TILE8
#endif
};

#endif

static int mm(Glimmer *g, const Matrix &m, const float *x, float *y,
              int rows, int dynamic_capacity = 0, bool draft = false) {
    GlProjection p;
    if (gl_projection(g,&m,x,y,rows,draft,&p)) return -1;
    auto s = stream_of(g);
#if defined(GL_RESIDENT) && !defined(GL_INT4)
    auto bank = (const unsigned char *)m.v;
#else
    auto bank = m.view ? (const unsigned char *)m.view->mapped : (const unsigned char *)g->device.weights;
#endif
    auto w = (unsigned char *)g->device.work;
    const int *pos = dynamic_capacity ? &g->position : nullptr;
#ifdef GL_INT4
    if (draft) {
        p.a16 = SALT_TENSOR_ENCODING_FRACTIONAL_Q4;
        p.input = (uint32_t)((const unsigned char *)x - w);
        g->gpu_draft++;
    }
#ifdef GL_CUDA_I8_VECTOR
    constexpr bool vector_x8 = true;
#else
    constexpr bool vector_x8 = false;
#endif
#ifdef GL_CUDA_FFN_DP4A
    // encoding is nonzero only during target graph construction. Keep the
    // shared pack, projection fork, activation and next pack in that graph.
    if (g->cuda.encoding && !draft && !pos && p.batch>=3 && p.batch<=8 &&
        ((p.rows==F && p.cols==H) || (p.rows==H && p.cols==F))) {
        if (salt_dp4a::narrow(s,bank,w,p)) return -1;
    } else
#endif
#ifdef GL_CUDA_PREFILL_PROJECTIONS
    // PREFILL already supplies the absolute destination, including any local
    // K/V ring offset. Keep the narrow K/V grid at 64 even on full chunks.
    if (!g->cuda.encoding && !draft && !pos &&
        ((p.cols==H && (p.rows==Q || p.rows==KV)) || (p.cols==Q && p.rows==H)) &&
        salt_i8_wide::eligible(bank,w,p)) {
        int rc=p.rows==KV ? salt_i8_wide::run<false>(s,bank,w,p) :
                            salt_i8_wide::run<true>(s,bank,w,p);
        if (rc) return -1;
    } else
#endif
#ifdef GL_CUDA_FFN_STAGES
    if (!draft && !pos && ((p.rows==F && p.cols==H) || (p.rows==H && p.cols==F)) &&
        salt_i8_wide::eligible(bank,w,p)) {
#ifdef GL_CUDA_FFN_TILE128
        constexpr bool large_tile=true;
#else
        constexpr bool large_tile=false;
#endif
        if (salt_i8_wide::run<large_tile>(s,bank,w,p)) return -1;
    } else
#endif
    if (salt_fractional_cuda<true,vector_x8>(s,bank,w,p,pos,dynamic_capacity)) return -1;
#else
    if (salt_cuda_q4::project_view<target_q4.narrow_cols, GL_Q4_BANDS>(
            draft ? salt_cuda_q4::panel : target_q4, s, bank, p.values, p.scales,
            p.biases, w, g->device.work_bytes, p.input, p.output,
            p.rows, p.cols, p.batch, pos, dynamic_capacity)) return -1;
#endif
    if (draft) g->draft->stats.projections++;
    else if (g->cuda.encoding) g->cuda.projections[g->cuda.encoding-1]++;
    else g->device.completed[0]++;
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

static int tip(cudaStream_t s, cudaGraphNode_t *node) {
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t *deps = nullptr;
    size_t count = 0;
    GL_CHECK(cudaStreamGetCaptureInfo(s,&status,nullptr,nullptr,&deps,nullptr,&count));
    if (status != cudaStreamCaptureStatusActive || count != 1 || !deps) return -1;
    *node = deps[0];
    return 0;
}

/* Capture each reader of the same normalized input with its true parent.
 * Q/K/V/gate and gate/up each have disjoint, startup-bound destinations. */
static int group(Glimmer *g, int rows, bool capture, int count, const Matrix **m,
                 float **y, int capacity) {
    cudaGraphNode_t parent, ends[4];
    auto s = stream_of(g);
#ifdef GL_INT4
    pack_rows<<<rows,256,0,s>>>(g,g->norm,H);
#endif
    if (capture && tip(s,&parent)) return -1;
    for (int k = 0; k < count; k++) {
        if (capture && k) GL_CHECK(cudaStreamUpdateCaptureDependencies(
            s,&parent,nullptr,1,cudaStreamSetCaptureDependencies));
        int cap = capture && count == 4 && (k == 1 || k == 2) ? capacity : 0;
        if (mm(g,*m[k],g->norm,y[k],rows,cap) || (capture && tip(s,&ends[k]))) return -1;
    }
    if (capture) {
        GL_CHECK(cudaStreamUpdateCaptureDependencies(s,ends,nullptr,count,cudaStreamSetCaptureDependencies));
        g->cuda.forks[rows-1]++;
    }
    return 0;
}

#if defined(GL_LONG_CUDA) && !defined(GL_BF16_ATTENTION)
/* The first batch fits one full-row wave. For the rest of the first
 * chunk use the matrix tile without the extra peak reduction. Beyond the
 * chunk, avoid a whole score read by publishing one maximum per key tile. */
static int global_prefill(Glimmer *g, CudaPrefillAttention a, unsigned rows,
                          size_t workspace, cudaStream_t s, uint32_t *launches) {
    constexpr unsigned Group=Q/KV, Panel=16, Wide=24;
    static_assert(MAX_BATCH*F >= Wide*HEADS*(1+(GL_POSITIONS+127)/128),
                  "PREFILL denominator and tile peak seats");
    if (a.stride<=MAX_BATCH)
        return cuda_prefill_absolute_rows<4>(a,rows,workspace,s,launches);
    if (a.stride<=CONTEXT)
        return cuda_prefill_grouped<Group,Panel,true>(a,rows,workspace,s,launches);
    // Size from the last causal row in this batch, never allocated CTX.
    // Keep one pass per panel. When the two KV groups no longer fit
    // together, amortize each AV barrier over twice as many positions.
    // The FFN plane remains idle through the last AV consumer.
    const size_t seats=workspace/a.stride;
    if (seats<Panel*HEADS) {
        // Keep the 24-row score panel. Stage the next eight Q/K columns
        // while each 12-row tile consumes the previous columns in order.
        if (seats>=Wide*Group)
            return cuda_prefill_grouped<Group,Wide,true,64,12,true,true,true,true>(
                a,rows,workspace,s,launches,g->mlp,MAX_BATCH*F);
        return cuda_prefill_grouped<Group,Panel,true,64>(a,rows,workspace,s,launches,
                                                         g->mlp,MAX_BATCH*F);
    }
    // A wider two-group panel pays only on shorter histories on GB10.
    if (a.stride<=65536 && seats>=Wide*HEADS)
        return cuda_prefill_grouped<Group,Wide,true>(a,rows,workspace,s,launches,
                                                     g->mlp,MAX_BATCH*F);
    return cuda_prefill_grouped<Group,Panel,true>(a,rows,workspace,s,launches,
                                                  g->mlp,MAX_BATCH*F);
}
#endif

static bool paired_ffn(int rows) {
#ifdef GL_CUDA_FFN_PAIR
    return rows==8;
#else
    (void)rows;
    return false;
#endif
}

static int encode(Glimmer *g, const SaltTextTokenCell &cell, int n, int tile, bool decode) {
    auto s = stream_of(g);
    int i = cell.layer;
#ifdef GL_INT4
    /* Account the actual encoded cells. Capture is not an execution. */
    if (cell.kind == SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE) {
        bool local = g->layers[i].capacity == RING;
        if (decode) {
            auto &c = g->cuda.captured[n-1];
            (local ? c.local : c.global) += n;
        } else {
            (local ? g->local_rows : g->global_rows) += n;
            if (!g->tile) g->visited++;
        }
    }
    if (cell.kind == SALT_TEXT_TOKEN_QKV || cell.kind == SALT_TEXT_TOKEN_O_PROJECTION ||
        cell.kind == SALT_TEXT_TOKEN_DENSE_GATE_UP || cell.kind == SALT_TEXT_TOKEN_DENSE_DOWN ||
        cell.kind == SALT_TEXT_TOKEN_HEAD) {
        if (decode) g->cuda.captured[n-1].quantized += n;
        else g->quantized_rows += cell.kind == SALT_TEXT_TOKEN_HEAD ? 1 : n;
    }
#endif
    Layer *l = i >= 0 ? &g->layers[i] : nullptr;
    // The tile argument is an absolute KV/RoPE position. Hidden rows
    // are relative to this invocation's chunk, including at FINAL_NORM.
    int offset = decode ? 0 : g->tile;
    float *x = g->states + offset*H, *b = g->phase.branches + offset*H;
    float *keys = g->keys, *values = g->values;
#if defined(GL_LONG_CUDA) && !defined(GL_BF16_ATTENTION)
    if (l && l->capacity != RING) {
        keys = gl_long(g)->view.global.keys;
        values = gl_long(g)->view.global.values;
    }
#endif
    int base = l ? l->base*KV : 0;
    int projection_capacity=l ? l->capacity : 0;
#ifdef GL_BF16_ATTENTION
    // Global projections always start at row zero. The compact store and
    // the single-layer BF16 read view retain absolute positions.
    if (projection_capacity!=RING) projection_capacity=0;
#endif
    int at = base + (decode || !projection_capacity ? 0 : (tile % projection_capacity)*KV);
    int out = decode ? n : 1;
    float *logits = out > 1 ? g->up : g->logits;
    switch (cell.kind) {
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:
#ifdef GL_RESIDENT
        if (decode) g->cuda.captured_layers[n-1]++;
        else if (!g->tile) g->cuda.visits[0]++;
#else
        if (tile == 0) GL_CHECK(cudaLaunchHostFunc(s,boundary,&g->cuda.edge[i*g->rotation.target_parts]));
#endif
        if (i == 0) norm(g,x,x,n,nullptr);
        break;
    case SALT_TEXT_TOKEN_INPUT_NORM: norm(g,x,g->norm,n,l->gain[0]); break;
    case SALT_TEXT_TOKEN_QKV: {
        if (!decode && tile%l->capacity+n > l->capacity) return -1;
        const Matrix *m[] = {&l->q,&l->k,&l->v,&l->gate};
        float *y[] = {g->queries,keys+at,values+at,g->gated};
        return group(g,n,decode,4,m,y,projection_capacity);
    }
    case SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE:
        transform_heads<<<n*(KV/DIM),DIM,0,s>>>(g,keys+base,KV/DIM,decode?-1:tile,
            l->capacity,nullptr,false,l->capacity==RING,projection_capacity!=0);
#ifdef GL_INT4
        if (l->capacity == RING)
            stage_cached<true><<<dim3(256,2),256,0,s>>>(g,i,decode?-1:tile,n);
        else
#ifdef GL_BF_SPLIT
            stage_cached<false><<<dim3(decode?1:128,2),128,0,s>>>(g,i,decode?-1:tile,n,!decode && g->tile!=0);
#else
            stage_cached<false><<<dim3(128,2),128,0,s>>>(g,i,decode?-1:tile,n,!decode && g->tile!=0);
#endif
#endif
        transform_heads<<<n*HEADS,DIM,0,s>>>(g,g->queries,HEADS,decode?-1:tile,
            l->capacity,nullptr,true,l->capacity==RING,false);
        break;
    case SALT_TEXT_TOKEN_ATTENTION:
#ifdef GL_BF16_ATTENTION
        if (gl_bf::run(g,i,n,decode?-1:tile,l->capacity==RING,s)) return -1;
#else
        if (decode) {
            attend_rows<false><<<n*HEADS,DIM,0,s>>>(g,keys+base,values+base,
                                                    l->capacity,n,g->cuda.scale);
        } else {
            CudaPrefillAttention a = {};
            a.queries = g->queries; a.keys = keys+base; a.values = values+base;
            a.new_keys = keys+at; a.new_values = values+at;
            a.output = g->attention; a.status = &g->cuda.status;
            a.source = tile; a.heads = HEADS; a.group = Q/KV; a.dim = DIM;
            a.window = l->capacity == RING ? WINDOW : 0;
            a.kv_width = KV; a.capacity = l->capacity; a.scale = g->cuda.scale;
            a.mode = a.window ? SALT_TEXT_KV_PRIVATE_RING : SALT_TEXT_KV_PRIVATE_ABSOLUTE;
            a.stride = a.window && tile+n > WINDOW ? WINDOW : tile+n;
            a.scores = g->up; /* dead before the gate/up wave */
            uint32_t launches;
            size_t workspace = MAX_BATCH*F;
#ifdef GL_LONG_CUDA
            if (a.stride > CONTEXT) {
                a.scores = &gl_long(g)->scores[0][0];
                workspace = sizeof gl_long(g)->scores / sizeof(float);
            }
#endif
#ifdef GL_INT4
            if (!a.window) {
                // Share one query panel across each complete KV group.
#ifdef GL_LONG_CUDA
                if (global_prefill(g,a,n,workspace,s,&launches)) return -1;
#else
                if (cuda_prefill_grouped<Q/KV,16>(a,n,workspace,s,&launches)) return -1;
#endif
            } else
#endif
            if (cuda_prefill_tiles<4>(a,n,workspace,s,&launches)) return -1;
        }
#endif
        gate_values<<<n*Q/256,256,0,s>>>(g->attention,g->gated,nullptr,n*Q);
        break;
    case SALT_TEXT_TOKEN_O_PROJECTION:
#ifdef GL_INT4
        pack_rows<<<n,256,0,s>>>(g,g->attention,Q);
#endif
        return mm(g,l->o,g->attention,g->projected,n);
    case SALT_TEXT_TOKEN_ATTENTION_RESIDUAL: residual_rows(g,x,b,n,l->gain[1]); break;
    case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT:
#ifndef GL_RESIDENT
        if (tile == 0 && g->rotation.target_parts == 2)
            GL_CHECK(cudaLaunchHostFunc(s,boundary,&g->cuda.edge[2*i+1]));
#endif
        break;
    case SALT_TEXT_TOKEN_POST_ATTN_NORM: norm(g,b,g->norm,n,l->gain[2]); break;
    case SALT_TEXT_TOKEN_DENSE_GATE_UP: {
#ifdef GL_CUDA_FFN_PAIR
        if (decode && paired_ffn(n)) {
            GlProjection gate={},up={};
            if (g->cuda.encoding!=unsigned(n) ||
                gl_projection(g,&l->up_gate,g->norm,g->mlp,n,0,&gate) ||
                gl_projection(g,&l->up,g->norm,g->up,n,0,&up)) return -1;
            pack_rows<<<n,256,0,s>>>(g,g->norm,H);
            if (cudaPeekAtLastError()!=cudaSuccess ||
                salt_i8_pair::run(s,(const unsigned char *)g->device.weights,
                                  (unsigned char *)g->device.work,gate,up,GlSilu{})) return -1;
            // Two logical projections, one physical node including activation.
            g->cuda.projections[n-1]+=2;
            return 0;
        }
#endif
        const Matrix *m[] = {&l->up_gate,&l->up};
        float *y[] = {g->mlp,g->up};
        return group(g,n,decode,2,m,y,0);
    }
    case SALT_TEXT_TOKEN_DENSE_ACTIVATION:
        if (decode && paired_ffn(n)) return 0; // Already written to mlp by the pair.
        gate_values<<<n*F/256,256,0,s>>>(g->mlp,g->mlp,g->up,n*F);
        break;
    case SALT_TEXT_TOKEN_DENSE_DOWN:
#ifdef GL_INT4
        pack_rows<<<n,256,0,s>>>(g,g->mlp,F);
#endif
        return mm(g,l->down,g->mlp,g->projected,n);
    case SALT_TEXT_TOKEN_LAYER_RESIDUAL:
        residual_rows(g,b,x,n,l->gain[3]);
        if (g->assisted && i%12 == 1)
            tap_rows<<<n*H/256,256,0,s>>>(g,x,(i-1)/12,tile,decode);
        break;
    case SALT_TEXT_TOKEN_FINAL_NORM:
#ifndef GL_RESIDENT
        GL_CHECK(cudaLaunchHostFunc(s,boundary,&g->cuda.edge[LAYERS*g->rotation.target_parts]));
#endif
        norm(g,decode ? x : x+(n-1)*H,g->norm,out,g->final_gain);
        break;
    case SALT_TEXT_TOKEN_HEAD:
#ifndef GL_RESIDENT
        GL_CHECK(cudaLaunchHostFunc(s,head_start,g));
#endif
#ifdef GL_INT4
        pack_rows<<<out,256,0,s>>>(g,g->norm,H);
#endif
        if (mm(g,g->head,g->norm,logits,out)) return -1;
#ifndef GL_RESIDENT
        GL_CHECK(cudaLaunchHostFunc(s,head_done,g));
#endif
        break;
    case SALT_TEXT_TOKEN_SOFTCAP: {
        unsigned len = out*VOCAB, blocks = (len+255)/256;
        scale_rows<<<blocks,256,0,s>>>(logits,len);
        cuda_text_softcap<<<blocks,256,0,s>>>(logits,len,20.f,&g->cuda.status);
        break;
    }
    case SALT_TEXT_TOKEN_FINALIZE:
        pick<<<out,1024,0,s>>>(g,logits,out>1 ? g->draft->predictions : &g->selected);
        break;
    default: return -1;
    }
    return cudaPeekAtLastError() == cudaSuccess ? 0 : -1;
}

/* DFlash: context feature rows occupy branches until every draft K/V has
 * consumed them. Candidate input uses the otherwise unused gate plane. */
static_assert(DF_ROWS*H <= MAX_BATCH*Q && DF_ROWS*VOCAB <= MAX_BATCH*F);
__global__ static void conv(Glimmer *g, const float *kernel, bool post) {
    int i = blockIdx.x*blockDim.x + threadIdx.x, j = i%H;
    const float *x = post ? g->projected : g->norm;
    const float *c = g->draft->coef + i/H*DF_COEF + (post ? DF_COEF/2 : 0);
    float v = (kernel[j]+c[j/16])*x[i];
    if (i >= H) v += (kernel[H+j]+c[H/16+j/16])*x[i-H];
    if (post) g->states[i] += v;
    else g->gated[i] = v;
}

/* Preserve salt_simd_bf16_matvec's eight lanes and the ARM pair fold. */
template<bool Coefficients = false>
__global__ static void selector(GlDraft *d, const float *x, const uint16_t *weights) {
    int j = threadIdx.x, r = blockIdx.x*32+j/8, t = blockIdx.y;
    float s = 0;
    for (int c = j%8; c < H; c += 8) {
        float w = __uint_as_float((unsigned)weights[r*H+c]<<16);
        s = __fadd_rn(s,__fmul_rn(w,x[t*H+c]));
    }
    s = __fadd_rn(s,__shfl_xor_sync(~0u,s,2));
    s = __fadd_rn(s,__shfl_xor_sync(~0u,s,4));
    s = __fadd_rn(s,__shfl_xor_sync(~0u,s,1));
    if (!(j%8)) {
        float value=__fadd_rn(s,0.f);
#ifdef GL_INT4
        if (Coefficients) d->coef[t*DF_COEF+r]=salt_cuda_b16(value);
        else
#endif
        d->codes[t][r]=value;
    }
}

/* Qwen's two-pass top-16, with a masked last stripe for this vocabulary.
 * Use the retired FFN gate plane for the stripe IDs. */
template<bool Merge>
__global__ static void shortlist(Glimmer *g) {
    constexpr int Span = (VOCAB+255)/256;
    int t = blockIdx.y, j = threadIdx.x, part = blockIdx.x;
    float *x = g->up+t*VOCAB;
    int *ids = (int *)g->mlp+t*256*DF_TOP;
    __shared__ float vs[8];
    __shared__ int is[8], winner;
    int cursor = 0;
    float values[4];
    if (!Merge) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            int col = j+256*k, id = part*Span+col;
            bool valid = col < Span && id < VOCAB;
            values[k] = valid ? x[id] : -INFINITY;
            if (valid && !isfinite(values[k])) cuda_text_fail(&g->cuda.status);
        }
    }
    for (int z = 0; z < DF_TOP; z++) {
        float a = -INFINITY;
        int id = VOCAB;
        if (Merge) {
            id = ids[j*DF_TOP+cursor];
            if (id < VOCAB) a = x[id];
        } else {
            #pragma unroll
            for (int k = 0; k < 4; k++) if (values[k] > a) {
                a = values[k]; id = part*Span+j+256*k;
            }
        }
        best(a,id);
        if (!(j%32)) { vs[j/32] = a; is[j/32] = id; }
        __syncthreads();
        if (j < 32) {
            a = j<8 ? vs[j] : -INFINITY; id = j<8 ? is[j] : VOCAB;
            best(a,id);
            if (!j) {
                winner = id;
                if (Merge) g->draft->shortlist[t][z] = id;
                else ids[part*DF_TOP+z] = id;
            }
        }
        __syncthreads();
        if (Merge) cursor += winner/Span == j;
        else {
            #pragma unroll
            for (int k = 0; k < 4; k++) if (winner == part*Span+j+256*k) values[k] = -INFINITY;
        }
        __syncthreads();
    }
}

/* Rank each successor in parallel; the edge dot itself must retain
 * Glimmer's ascending order, not a shuffle tree. */
__global__ static void choose_path(Glimmer *g, int n) {
    GlDraft *d = g->draft;
    __shared__ float edge[DF_TOP];
    __shared__ int previous;
    int j = threadIdx.x;
    if (!j) { previous = 0; d->candidates[0] = g->selected; }
    __syncthreads();
    for (int t = 0; t < n; t++) {
#ifdef GL_RESIDENT
        int src = previous ? d->shortlist[(previous-1)/DF_TOP][(previous-1)%DF_TOP] : g->selected;
        int dst = d->shortlist[t][j];
        if ((unsigned)src >= VOCAB || (unsigned)dst >= VOCAB) {
            cuda_text_fail(&g->cuda.status);
            src = dst = 0;
        }
        const uint16_t *from = d->predecessor_rows + src*DF_RANK;
        const uint16_t *to = d->successor_rows + dst*DF_RANK;
#else
        int k = t*DF_TOP+j;
        int dst = d->shortlist[t][j];
        const uint16_t *from = d->from[previous];
        const uint16_t *to = d->to[k];
#endif
        float s = 0;
        #pragma unroll 8
        for (int c = 0; c < DF_RANK; c++) {
            float a = __uint_as_float((unsigned)from[c]<<16);
            float b = __uint_as_float((unsigned)to[c]<<16);
            s = __fadd_rn(s,__fmul_rn(__fmul_rn(a,d->codes[t][c]),b));
        }
        edge[j] = __fadd_rn(g->up[t*VOCAB+dst],s);
        if (!isfinite(edge[j])) cuda_text_fail(&g->cuda.status);
        __syncthreads();
        if (!j) {
            int m = 0;
            for (int i = 1; i < DF_TOP; i++) if (edge[i] > edge[m]) m = i;
            d->candidates[t+1] = d->shortlist[t][m];
            previous = 1+t*DF_TOP+m;
        }
        __syncthreads();
    }
}

static int draft_kv(Glimmer *g, int i, int start, int n, float *x) {
    auto &d = *g->draft;
    auto &l = d.layer[i];
#ifdef GL_INT4
    float *k=g->mlp, *v=g->up;
#else
    float *k=d.keys[i]+start*DF_KV, *v=d.values[i]+start*DF_KV;
#endif
    if (mm(g,l.k,x,k,n,0,true) || mm(g,l.v,x,v,n,0,true)) return -1;
    transform_heads<<<n*(DF_KV/DIM),DIM,0,stream_of(g)>>>(g,k,DF_KV/DIM,start,
        CONTEXT,l.k_norm,false,true,false);
#ifdef GL_INT4
    draft_cache<<<n*DF_KV/256,256,0,stream_of(g)>>>(g,i,start);
#endif
    return 0;
}

static int draft_forward(Glimmer *g, int rows) {
    auto &d = *g->draft;
    auto s = stream_of(g);
    int n = g->position-d.context_end;
    int extra = rows-1;
#ifndef GL_RESIDENT
    if (gl_draft_rotation_begin(g)) return -1;
#endif
    for (int a = 0; a < n; a += MAX_BATCH) {
        int chunk = n-a > MAX_BATCH ? MAX_BATCH : n-a;
        if (mm(g,d.fc,d.features+a*DF_INPUT,g->projected,chunk,0,true)) return -1;
        norm(g,g->projected,g->phase.branches+a*H,chunk,d.hidden_norm);
    }
    for (int i = 0; i < DF_LAYERS; i++) {
#ifdef GL_RESIDENT
        g->cuda.visits[2]++;
#else
        GL_CHECK(cudaLaunchHostFunc(s,boundary,&g->cuda.edge[i]));
#endif
        auto &l = d.layer[i];
        for (int a = 0; a < n; a += MAX_BATCH) {
            int chunk = n-a > MAX_BATCH ? MAX_BATCH : n-a;
            if (draft_kv(g,i,d.context_end+a,chunk,g->phase.branches+a*H)) return -1;
        }
        for (int side = 0; side < 2; side++) {
            norm(g,g->states,g->norm,rows,side ? l.post : l.input);
#ifdef GL_INT4
            selector<true><<<dim3(DF_COEF/32,rows),256,0,s>>>(
                &d,g->norm,(const uint16_t *)l.conv[side].v);
            g->gpu_draft++;
            d.stats.projections++;
#else
            if (mm(g,l.conv[side],g->norm,d.coef,rows,0,true)) return -1;
#endif
            conv<<<rows*H/256,256,0,s>>>(g,l.kernel[side],false);
            if (!side) {
                if (draft_kv(g,i,g->position,rows,g->gated) ||
                    mm(g,l.q,g->gated,g->queries,rows,0,true)) return -1;
                transform_heads<<<rows*HEADS,DIM,0,s>>>(g,g->queries,HEADS,g->position,
                    CONTEXT,l.q_norm,false,true,false);
                attend_rows<true><<<rows*HEADS,DIM,0,s>>>(g,d.keys[i],d.values[i],
                                                        CONTEXT,rows,g->cuda.scale);
                if (mm(g,l.o,g->attention,g->projected,rows,0,true)) return -1;
            } else {
                if (mm(g,l.gate,g->gated,g->mlp,rows,0,true) ||
                    mm(g,l.up,g->gated,g->up,rows,0,true)) return -1;
                gate_values<<<rows*F/256,256,0,s>>>(g->mlp,g->mlp,g->up,rows*F);
                if (mm(g,l.down,g->mlp,g->projected,rows,0,true)) return -1;
            }
            conv<<<rows*H/256,256,0,s>>>(g,l.kernel[side]+2*H,true);
        }
    }
#ifndef GL_RESIDENT
    GL_CHECK(cudaLaunchHostFunc(s,boundary,&g->cuda.edge[DF_LAYERS]));
#endif
    norm(g,g->states+H,g->norm,extra,d.norm);
    if (mm(g,g->head,g->norm,g->up,extra,0,true)) return -1;
    selector<false><<<dim3(DF_RANK/32,extra),256,0,s>>>(&d,g->norm,d.selector);
    shortlist<false><<<dim3(256,extra),256,0,s>>>(g);
    shortlist<true><<<dim3(1,extra),256,0,s>>>(g);
#ifndef GL_RESIDENT
    if (fence(g,2)) return -1;
    d.stats.weight_bytes += DF_LAYERS*DF_LAYER_BYTES;
#ifdef GL_INT4
    d.stats.weight_bytes -= (size_t)DF_LAYERS*4*DF_COEF*H; /* BF16, not streamed Q4 */
#endif
    /* Only shortlisted rows are transferred from the authenticated source. */
    const size_t bytes = sizeof d.from[0];
    if (gl_read(d.predecessor,g->selected*bytes,d.from[0],bytes)) return -1;
    for (int t = 0; t < extra; t++) for (int j = 0; j < DF_TOP; j++) {
        int id = d.shortlist[t][j], k = t*DF_TOP+j;
        if (id < 0 || id >= VOCAB || gl_read(d.successor,id*bytes,d.to[k],bytes) ||
            (t+1 < extra && gl_read(d.predecessor,id*bytes,d.from[1+k],bytes))) return -1;
    }
#endif
    choose_path<<<1,DF_TOP,0,s>>>(g,extra);
    if (fence(g,2)) return -1;
    d.context_end = g->position;
    return 0;
}

static int capture_width(Glimmer *g, int rows) {
    auto s = stream_of(g);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    size_t nodes = 0, edges = 0;
    g->cuda.encoding = rows;
    GL_CHECK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));
    int rc = 0;
    for (unsigned i = 1; i < g->program.cell_count; i++) {
        if (encode(g,g->program.cells[i],rows,0,true)) { rc = -1; break; }
    }
    g->cuda.encoding = 0;
    if (cudaStreamEndCapture(s,&graph) != cudaSuccess || !graph) return -1;
    if (rc || cudaGraphGetNodes(graph,nullptr,&nodes) != cudaSuccess ||
        cudaGraphGetEdges(graph,nullptr,nullptr,nullptr,&edges) != cudaSuccess ||
#ifdef GL_RESIDENT
        g->cuda.captured_layers[rows-1] != LAYERS ||
#endif
        !nodes || g->cuda.projections[rows-1] != 8*LAYERS+1 ||
        // Q/K/V/gate adds three join edges; only unfused gate/up adds a fourth.
        edges != nodes-1+(paired_ffn(rows) ? 3 : 4)*LAYERS ||
        g->cuda.forks[rows-1] != (paired_ffn(rows) ? 1u : 2u)*LAYERS ||
        cudaGraphInstantiate(&executable,graph,0) != cudaSuccess) rc = -1;
    cudaGraphDestroy(graph);
    if (rc) return -1;
    g->cuda.nodes[rows-1] = (uint32_t)nodes;
    g->cuda.graph[rows-1] = executable;
    GL_CHECK(cudaGraphUpload(executable,s));
    GL_CHECK(cudaStreamSynchronize(s));
    return 0;
}
} // namespace

extern "C" int gl_graph_pageable(void) {
    int access = 0, tables = 0;
    return cudaDeviceGetAttribute(&access,cudaDevAttrPageableMemoryAccess,0) == cudaSuccess &&
           cudaDeviceGetAttribute(&tables,cudaDevAttrPageableMemoryAccessUsesHostPageTables,0) == cudaSuccess &&
           access && tables;
}

extern "C" int gl_graph_prepare(Glimmer *g, size_t size, size_t tail) {
    if (size != sizeof(Glimmer) || tail != sizeof(GlDraft) || !g->program.ready ||
        g->program.cell_count != CELL_CAP || !g->retained_head ||
#ifdef GL_RESIDENT
        g->cuda.loaded != g->bank_bytes || g->rotation.initialized ||
#else
        !g->rotation.initialized ||
#endif
        g->device.work != g || g->bank != g->device.weights) return -1;
#ifndef GL_RESIDENT
    for (int i = 0; i <= LAYERS*g->rotation.target_parts; i++) g->cuda.edge[i] = {g,i};
#endif
    for (int rows = 1; rows <= (g->assisted ? DF_ROWS : 1); rows++)
        if (capture_width(g,rows)) return -1;
    g->cuda.ready = 1;
    return 0;
}

extern "C" void gl_graph_close(Glimmer *g) {
    if (g->device.queue) cudaStreamSynchronize(stream_of(g));
    for (void *&p : g->cuda.graph) {
        if (p) cudaGraphExecDestroy((cudaGraphExec_t)p);
        p = nullptr;
    }
    g->cuda.ready = 0;
}

extern "C" int gl_graph_propose(Glimmer *g, int rows) {
    if (!g->cuda.ready || !g->assisted || rows < 2 || rows > DF_ROWS ||
        g->position > GL_POSITIONS-rows || g->cuda.status || g->cuda.host_error) return -1;
    return draft_forward(g,rows);
}

/* PREFILL consumes the engine's whole-prompt attention then FFN tiles.
 * DECODE consumes the exact same cells, lowered at startup. The controller
 * still validates every index and owns the pending token and publication. */
extern "C" int gl_graph_cell(Glimmer *g, const SaltTextTokenCell *cell) {
    if (g->cursor >= g->program.cell_count || cell != g->program.cells+g->cursor) return -1;
    int phase = g->decoding;
    bool final = cell->kind == SALT_TEXT_TOKEN_FINALIZE;
    if (phase) {
        if (!final) return 0;
        int n = g->batch;
        if (n < 1 || n > DF_ROWS || !g->cuda.graph[n-1] || g->start != g->position ||
            g->position < 0 || g->position > GL_POSITIONS-n || g->position%RING+n > RING ||
            (n>1) != !!g->verifying) return -1;
        GL_CHECK(cudaGraphLaunch((cudaGraphExec_t)g->cuda.graph[n-1],stream_of(g)));
        g->device.completed[1] += g->cuda.projections[n-1];
#ifdef GL_RESIDENT
        g->cuda.visits[1] += g->cuda.captured_layers[n-1];
#endif
#ifdef GL_INT4
        auto &c = g->cuda.captured[n-1];
        g->quantized_rows += c.quantized;
        g->local_rows += c.local;
        g->global_rows += c.global;
        g->visited += (c.local+c.global)/n;
#endif
        g->cuda.launches++;
    } else {
        if (encode(g,*cell,g->batch,g->start,false)) return -1;
#ifdef GL_LONG_CUDA
        /* A subsequent host EMBED overwrites the same prompt plane. Retire
         * the GPU reads first. Only the final chunk runs head and publishes. */
        if (cell->kind == SALT_TEXT_TOKEN_LAYER_RESIDUAL && cell->layer == LAYERS-1 &&
            g->tile + g->batch == g->walk_rows && g->start + g->batch < g->count) {
            if (fence(g,0) || gl_memory(g,NULL)) return -1;
            g->device.waves[0]++;
        }
#endif
    }
    if (!final) return 0;
    if (fence(g,phase) || g->rotation.next != LAYERS || g->rotation.held != -1) return -1;
    g->device.waves[phase]++; /* physical host completion, not projection groups */
    return 0;
}
#undef GL_CHECK
