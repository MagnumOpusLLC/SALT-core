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
