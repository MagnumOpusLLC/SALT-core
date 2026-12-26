#ifndef SALT_GPU_CUDA_Q4_CUH
#define SALT_GPU_CUDA_Q4_CUH

#include "gpu_cuda_q4_plan.h"
#include "gpu_cuda_q4_packed.cuh"
#include "gpu_cuda_q4_tile6.cuh"

/* Common byte-addressed g64 affine-Q4 operators. Launch on the caller's
 * stream; the caller owns graph edges, resource lifetime and completion. */
__device__ static uint16_t cuda_load_u16(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ static uint32_t cuda_load_u32(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ static float cuda_bf16(const unsigned char *p) {
    return __uint_as_float((uint32_t)cuda_load_u16(p) << 16);
}

__device__ static void cuda_q4_warp_affine(
        const unsigned char *resource, uint64_t soff, uint64_t boff,
        uint64_t group, float *scale, float *bias) {
    int lane = (int)threadIdx.x & 31;
    float local_scale = 0.0f, local_bias = 0.0f;
    if (lane == 0) {
        local_scale = cuda_bf16(resource + soff + group * 2u);
        local_bias = cuda_bf16(resource + boff + group * 2u);
    }
    *scale = __shfl_sync(0xffffffffu, local_scale, 0);
    *bias = __shfl_sync(0xffffffffu, local_bias, 0);
}

__device__ static float cuda_q4_warp_dequant(
        const unsigned char *resource, uint64_t voff, uint64_t first,
        float scale, float bias) {
    int lane = (int)threadIdx.x & 31;
    int leader = lane & ~7;
    uint32_t local_packed = 0u;
    if ((lane & 7) == 0)
        local_packed = cuda_load_u32(
            resource + voff + ((first + (uint64_t)(uint32_t)lane) >> 3u) * 4u);
    uint32_t packed = __shfl_sync(0xffffffffu, local_packed, leader);
    uint32_t quantized = (packed >> ((lane & 7) * 4)) & 15u;
    float value = __fmul_rn((float)quantized, scale);
    return __fadd_rn(value, bias);
}

__global__ static void cuda_q4_warp_exact_pair(
    const unsigned char *resource, uint64_t voff, uint64_t soff,
    uint64_t boff, const float *x, float *y, int R, int C) {
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int pair = ((int)blockIdx.x * ((int)blockDim.x >> 5) + warp) * 2;
    int r0 = pair;
    int r1 = pair + 1;
    int batch = (int)blockIdx.y;
    float acc0 = 0.0f, acc1 = 0.0f;
    const float *input = x + (size_t)batch * (size_t)C;
    uint64_t row0 = (uint64_t)(uint32_t)r0 * (uint32_t)C;
    uint64_t row1 = (uint64_t)(uint32_t)r1 * (uint32_t)C;
    if ((C & 63) == 0) {
        for (int cb = 0; cb < C; cb += 64) {
            float scale0 = 0.0f, bias0 = 0.0f;
            float scale1 = 0.0f, bias1 = 0.0f;
            if (r0 < R) {
                uint64_t group0 = (row0 + (uint32_t)cb) / 64u;
                scale0 = cuda_bf16(resource + soff + group0 * 2u);
                bias0 = cuda_bf16(resource + boff + group0 * 2u);
            }
            if (r1 < R) {
                uint64_t group1 = (row1 + (uint32_t)cb) / 64u;
                scale1 = cuda_bf16(resource + soff + group1 * 2u);
                bias1 = cuda_bf16(resource + boff + group1 * 2u);
            }
            for (int half = 0; half < 64; half += 32) {
                int c = cb + half + lane;
                float input_value = input[c];
                if (r0 < R) {
                    uint64_t k0 = row0 + (uint32_t)c;
                    uint32_t packed0 = resource[voff + (k0 >> 1u)];
                    uint32_t q0 =
                        (packed0 >> ((k0 & 1u) * 4u)) & 15u;
                    float dequant0 = __fmul_rn((float)q0, scale0);
                    dequant0 = __fadd_rn(dequant0, bias0);
                    float product0 = __fmul_rn(dequant0, input_value);
                    acc0 = __fadd_rn(acc0, product0);
                }
                if (r1 < R) {
                    uint64_t k1 = row1 + (uint32_t)c;
                    uint32_t packed1 = resource[voff + (k1 >> 1u)];
                    uint32_t q1 =
                        (packed1 >> ((k1 & 1u) * 4u)) & 15u;
                    float dequant1 = __fmul_rn((float)q1, scale1);
                    dequant1 = __fadd_rn(dequant1, bias1);
                    float product1 = __fmul_rn(dequant1, input_value);
                    acc1 = __fadd_rn(acc1, product1);
                }
            }
        }
    } else {
        for (int c = lane; c < C; c += 32) {
            float input_value = input[c];
            if (r0 < R) {
                uint64_t k0 = row0 + (uint32_t)c;
                uint64_t group0 = k0 / 64u;
                uint32_t packed0 = resource[voff + (k0 >> 1u)];
                uint32_t q0 = (packed0 >> ((k0 & 1u) * 4u)) & 15u;
                float scale0 = cuda_bf16(resource + soff + group0 * 2u);
                float bias0 = cuda_bf16(resource + boff + group0 * 2u);
                float dequant0 = __fmul_rn((float)q0, scale0);
                dequant0 = __fadd_rn(dequant0, bias0);
                float product0 = __fmul_rn(dequant0, input_value);
                acc0 = __fadd_rn(acc0, product0);
            }
            if (r1 < R) {
                uint64_t k1 = row1 + (uint32_t)c;
                uint64_t group1 = k1 / 64u;
                uint32_t packed1 = resource[voff + (k1 >> 1u)];
                uint32_t q1 = (packed1 >> ((k1 & 1u) * 4u)) & 15u;
                float scale1 = cuda_bf16(resource + soff + group1 * 2u);
                float bias1 = cuda_bf16(resource + boff + group1 * 2u);
                float dequant1 = __fmul_rn((float)q1, scale1);
                dequant1 = __fadd_rn(dequant1, bias1);
                float product1 = __fmul_rn(dequant1, input_value);
                acc1 = __fadd_rn(acc1, product1);
            }
        }
    }
    unsigned int mask = 0xffffffffu;
    int base = lane & 3;
    float lane_sum0 = 0.0f;
    for (int a = 0; a < 8; a++)
        lane_sum0 = __fadd_rn(
            lane_sum0, __shfl_sync(mask, acc0, base + 4 * a));
    float lane00 = __shfl_sync(mask, lane_sum0, 0);
    float lane01 = __shfl_sync(mask, lane_sum0, 1);
    float lane02 = __shfl_sync(mask, lane_sum0, 2);
    float lane03 = __shfl_sync(mask, lane_sum0, 3);
    float t00 = __fadd_rn(lane00, lane02);
    float t01 = __fadd_rn(lane01, lane03);
    if (lane == 0 && r0 < R)
        y[(size_t)batch * (size_t)R + (size_t)r0] =
            __fadd_rn(t00, t01);
    float lane_sum1 = 0.0f;
    for (int a = 0; a < 8; a++)
        lane_sum1 = __fadd_rn(
            lane_sum1, __shfl_sync(mask, acc1, base + 4 * a));
    float lane10 = __shfl_sync(mask, lane_sum1, 0);
    float lane11 = __shfl_sync(mask, lane_sum1, 1);
    float lane12 = __shfl_sync(mask, lane_sum1, 2);
    float lane13 = __shfl_sync(mask, lane_sum1, 3);
    float t10 = __fadd_rn(lane10, lane12);
    float t11 = __fadd_rn(lane11, lane13);
    if (lane == 0 && r1 < R)
        y[(size_t)batch * (size_t)R + (size_t)r1] =
            __fadd_rn(t10, t11);
}

__global__ static void cuda_q4_warp_batch(
    const unsigned char *resource, uint64_t voff, uint64_t soff,
    uint64_t boff, const float *x, float *y, int R, int C, int B) {
    __shared__ float dequant[1024];
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int r = (int)blockIdx.x;
    float acc[16];
    if (r >= R) return;
    for (int i = 0; i < 16; i++) acc[i] = 0.0f;
    if ((C & 63) == 0) {
        uint64_t row_base = (uint64_t)(uint32_t)r * (uint32_t)C;
        for (int cb = 0; cb < C; cb += 1024) {
            int sub = warp * 64;
            if (sub < 1024 && cb + sub < C) {
                float scale, bias;
                cuda_q4_warp_affine(resource, soff, boff,
                    (row_base + (uint32_t)(cb + sub)) / 64u,
                    &scale, &bias);
                for (int half = 0; half < 64; half += 32)
                    dequant[sub + half + lane] = cuda_q4_warp_dequant(
                        resource, voff,
                        row_base + (uint32_t)(cb + sub + half), scale, bias);
            }
            __syncthreads();
            int index = 0;
            for (int token = warp; token < B; token += 32, index++)
                for (int inner = 0; inner < 1024 && cb + inner < C;
                     inner += 32) {
                    int c = cb + inner + lane;
                    float product = __fmul_rn(dequant[inner + lane],
                        x[(size_t)token * (size_t)C + (size_t)c]);
                    acc[index] = __fadd_rn(acc[index], product);
                }
            __syncthreads();
        }
    } else {
        for (int cb = 0; cb < C; cb += 32) {
            if (warp == 0) {
                int c = cb + lane;
                if (c < C) {
                    uint64_t k = (uint64_t)(uint32_t)r * (uint32_t)C +
                                 (uint32_t)c;
                    uint64_t g = k / 64u;
                    uint32_t packed = cuda_load_u32(
                        resource + voff + (k >> 3u) * 4u);
                    uint32_t q = (packed >> ((k & 7u) * 4u)) & 15u;
                    float scale = cuda_bf16(resource + soff + g * 2u);
                    float bias = cuda_bf16(resource + boff + g * 2u);
                    float value = __fmul_rn((float)q, scale);
                    dequant[lane] = __fadd_rn(value, bias);
                } else {
                    dequant[lane] = 0.0f;
                }
            }
            __syncthreads();
            int index = 0;
            for (int token = warp; token < B; token += 32, index++) {
                int c = cb + lane;
                if (c < C) {
                    float product = __fmul_rn(dequant[lane],
                        x[(size_t)token * (size_t)C + (size_t)c]);
                    acc[index] = __fadd_rn(acc[index], product);
                }
            }
            __syncthreads();
        }
    }
    unsigned int mask = 0xffffffffu;
    int base = lane & 3;
    int index = 0;
    for (int token = warp; token < B; token += 32, index++) {
        float lane_sum = 0.0f;
        for (int a = 0; a < 8; a++)
            lane_sum = __fadd_rn(
                lane_sum, __shfl_sync(mask, acc[index], base + 4 * a));
        float lane0 = __shfl_sync(mask, lane_sum, 0);
        float lane1 = __shfl_sync(mask, lane_sum, 1);
        float lane2 = __shfl_sync(mask, lane_sum, 2);
        float lane3 = __shfl_sync(mask, lane_sum, 3);
        float t0 = __fadd_rn(lane0, lane2);
        float t1 = __fadd_rn(lane1, lane3);
        if (lane == 0)
            y[(size_t)token * (size_t)R + (size_t)r] = __fadd_rn(t0, t1);
    }
}

__global__ static void cuda_q4_warp_batch64(
        const unsigned char *resource, uint64_t voff, uint64_t soff,
        uint64_t boff, const float *x, float *y, int R, int C, int B) {
    __shared__ float dequant[1024];
    int lane = (int)threadIdx.x & 31;
    int warp = (int)threadIdx.x >> 5;
    int r = (int)blockIdx.x;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (r >= R || B < 1 || B > 64 || (C & 63) != 0) return;
    uint64_t row_base = (uint64_t)(uint32_t)r * (uint32_t)C;
    for (int cb = 0; cb < C; cb += 1024) {
        int sub = warp * 64;
        if (cb + sub < C) {
            float scale, bias;
            cuda_q4_warp_affine(resource, soff, boff,
                (row_base + (uint32_t)(cb + sub)) / 64u, &scale, &bias);
            for (int half = 0; half < 64; half += 32)
                dequant[sub + half + lane] = cuda_q4_warp_dequant(
                    resource, voff,
                    row_base + (uint32_t)(cb + sub + half), scale, bias);
        }
        __syncthreads();
        int index = 0;
        for (int token = warp; token < B; token += 16, index++)
            for (int inner = 0; inner < 1024 && cb + inner < C;
                 inner += 32) {
                int c = cb + inner + lane;
                float product = __fmul_rn(dequant[inner + lane],
                    x[(size_t)token * (size_t)C + (size_t)c]);
                acc[index] = __fadd_rn(acc[index], product);
            }
        __syncthreads();
    }
    unsigned int mask = 0xffffffffu;
    int base = lane & 3;
    int index = 0;
    for (int token = warp; token < B; token += 16, index++) {
        float lane_sum = 0.0f;
        for (int item = 0; item < 8; item++)
            lane_sum = __fadd_rn(lane_sum,
                __shfl_sync(mask, acc[index], base + 4 * item));
        float lane0 = __shfl_sync(mask, lane_sum, 0);
        float lane1 = __shfl_sync(mask, lane_sum, 1);
        float lane2 = __shfl_sync(mask, lane_sum, 2);
        float lane3 = __shfl_sync(mask, lane_sum, 3);
        float t0 = __fadd_rn(lane0, lane2);
        float t1 = __fadd_rn(lane1, lane3);
        if (lane == 0)
            y[(size_t)token * (size_t)R + (size_t)r] = __fadd_rn(t0, t1);
    }
}

/* Same lane recurrence and ordered fold as cuda_q4_warp_exact. A warp
 * owns one output row for up to eight token rows, sharing the unpack. */
template<int Tile, int Columns = 0>
__global__ static void project(const unsigned char *bank, unsigned char *work, SaltQ4Offsets p,
                               const int *position = nullptr, int capacity = 0) {
    // For the long FFN down dot, expose adjacent groups together without
    // splitting the recurrence. Each lane still adds one rounded product at
    // a time, in increasing column order. Other jobs use one dynamic group.
    constexpr unsigned Ahead = Columns ? (Tile == 1 ? 4 : 2) : 1;
    static_assert(Columns % (64 * Ahead) == 0, "partial group unroll");
    const unsigned cols = Columns ? Columns : p.cols;
    unsigned lane = threadIdx.x & 31u;
    unsigned row = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (row >= p.rows) return;
    const unsigned first = blockIdx.y * Tile;
    const unsigned char *v = bank + p.values + (size_t)row * (cols / 2);
    const uint16_t *s = (const uint16_t *)(bank + p.scales) + (size_t)row * (cols / 64);
    const uint16_t *b = (const uint16_t *)(bank + p.biases) + (size_t)row * (cols / 64);
    const float *x = (const float *)(work + p.input) + first * cols;
    float *y = (float *)(work + p.output) + first * p.rows;
    if (position) y += (*position % capacity) * p.rows;
    float acc[Tile] = {};
    for (unsigned base = 0; base < cols; base += 64 * Ahead) {
        #pragma unroll
        for (unsigned group = 0; group < Ahead; group++) {
            unsigned cb = base + group * 64;
            float scale = __uint_as_float((unsigned)s[cb / 64] << 16);
            float bias = __uint_as_float((unsigned)b[cb / 64] << 16);
            #pragma unroll
            for (unsigned half = 0; half < 64; half += 32) {
                unsigned c = cb + half + lane;
                unsigned code = (v[c / 2] >> ((lane & 1u) * 4)) & 15u;
                float w = __fadd_rn(__fmul_rn((float)code, scale), bias);
                #pragma unroll
                for (int t = 0; t < Tile; t++) if (Columns || first + t < p.batch)
                    acc[t] = __fadd_rn(acc[t], __fmul_rn(w, x[t * cols + c]));
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < Tile; t++) if (Columns || first + t < p.batch) {
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; j++)
            sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, acc[t], (lane & 3u) + j * 4));
        float even = __fadd_rn(__shfl_sync(0xffffffffu, sum, 0), __shfl_sync(0xffffffffu, sum, 2));
        float odd = __fadd_rn(__shfl_sync(0xffffffffu, sum, 1), __shfl_sync(0xffffffffu, sum, 3));
        if (!lane) y[t * p.rows + row] = __fadd_rn(even, odd);
    }
}

/* Wide PREFILL only. Eight warps consume a 16 x 64 activation panel.
 * Each warp owns Rows outputs, reusing each unpack for 16 tokens.
 * The panel is not an accumulator: no partial sums or reordered folds. */
template<int Rows, unsigned Bands = 1>
__global__ static void project_panel(const unsigned char *bank, unsigned char *work,
                                     SaltQ4Offsets p) {
    constexpr int Tokens = 16;
    __shared__ float input[Tokens][64];
    unsigned lane = threadIdx.x & 31u;
    unsigned row_block = blockIdx.x, token_block = blockIdx.y;
    // Schedule independent token tiles using the same output weights next
    // to one another. The last band can be short. No dot changes owner.
    if (Bands > 1) {
        unsigned start = blockIdx.y / Bands * Bands;
        unsigned width = min(Bands, gridDim.y - start);
        unsigned index = (blockIdx.y - start) * gridDim.x + blockIdx.x;
        row_block = index / width;
        token_block = start + index % width;
    }
    unsigned row = (row_block * 8u + (threadIdx.x >> 5)) * Rows;
    unsigned first = token_block * Tokens;
    const float *x = (const float *)(work + p.input);
    float *y = (float *)(work + p.output);
    float acc[Rows][Tokens] = {};
    for (unsigned cb = 0; cb < p.cols; cb += 64) {
        /* Every thread reaches both barriers, even on the final short tile. */
        #pragma unroll
        for (int j = 0; j < Tokens; j += 4) {
            unsigned t = j + threadIdx.x / 64u;
            unsigned c = threadIdx.x % 64u;
            input[t][c] = first + t < p.batch ? x[(first + t) * p.cols + cb + c] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < Rows; r++) {
            if (row + r >= p.rows) continue;
            size_t base = (size_t)(row + r) * p.cols + cb;
            float scale = __uint_as_float((unsigned)((const uint16_t *)(bank + p.scales))[base / 64] << 16);
            float bias = __uint_as_float((unsigned)((const uint16_t *)(bank + p.biases))[base / 64] << 16);
            #pragma unroll
            for (int half = 0; half < 64; half += 32) {
                unsigned k = half + lane;
                unsigned code = (bank[p.values + (base + k) / 2] >> ((lane & 1u) * 4)) & 15u;
                float w = __fadd_rn(__fmul_rn((float)code, scale), bias);
                #pragma unroll
                for (int t = 0; t < Tokens; t++)
                    acc[r][t] = __fadd_rn(acc[r][t], __fmul_rn(w, input[t][k]));
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < Rows; r++) {
        if (row + r >= p.rows) continue;
        #pragma unroll
        for (int t = 0; t < Tokens; t++) if (first + t < p.batch) {
            float sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; j++)
                sum = __fadd_rn(sum, __shfl_sync(0xffffffffu, acc[r][t], (lane & 3u) + j * 4));
            float even = __fadd_rn(__shfl_sync(0xffffffffu, sum, 0), __shfl_sync(0xffffffffu, sum, 2));
            float odd = __fadd_rn(__shfl_sync(0xffffffffu, sum, 1), __shfl_sync(0xffffffffu, sum, 3));
            if (!lane) y[(first + t) * p.rows + row + r] = __fadd_rn(even, odd);
        }
    }
}

__global__ static void salt_q4_packed8(const unsigned char *bank, unsigned char *work,
                                       SaltQ4Offsets p) {
    salt_q4_packed_rows<8>(bank + p.values, (const uint16_t *)(bank + p.scales),
        (const uint16_t *)(bank + p.biases), (const float *)(work + p.input),
        (float *)(work + p.output), p.rows, p.cols);
}

namespace salt_cuda_q4 {
constexpr SaltQ4Policy warp = { SALT_Q4_WARP, 0, 0, 0, 0, SALT_Q4_TILE8 };
constexpr SaltQ4Policy six = { SALT_Q4_SIX, 0, 0, 0, 0, SALT_Q4_TILE8 };
constexpr SaltQ4Policy panel = { SALT_Q4_PANEL, 0, 0, 0, 0, SALT_Q4_TILE8 };

/* Only the single fixed tensor form is admitted here. Preserve full 64-bit
 * addressing for the paired and shared-weight realizations. Compact panels
 * operate on offsets relative to a bounded bank, never the entire model. */
template<int Columns = 0, unsigned Bands = 1>
static inline int launch(const SaltQ4Policy &policy, const SaltTensorDeviceBatch &batch,
        const unsigned char *bank, unsigned char *work, size_t bytes, cudaStream_t stream,
        const int *position = nullptr, int capacity = 0) {
    SaltQ4Kernel kind = salt_q4_select(&policy, &batch, position != nullptr);
    if (kind == SALT_Q4_INVALID || !bank || !work ||
        (position && capacity <= 0) || (batch.input_offset | batch.destination_offset) % 4 ||
        batch.input_offset > bytes || batch.destination_offset > bytes ||
        batch.complete_count > (bytes - batch.input_offset) / batch.input_stride ||
        batch.complete_count > (bytes - batch.destination_offset) / batch.destination_stride)
        return -1;
    const SaltTensorDesc &d = *batch.tensor_table;
    const SaltTensorStorageSpec &w = d.storage;
    const float *x = (const float *)(work + batch.input_offset);
    float *y = (float *)(work + batch.destination_offset);
    uint32_t n = batch.complete_count, r = d.rows, c = d.cols;
    if (r > INT32_MAX || c > INT32_MAX || n > 65535u) return -1;
    switch (kind) {
    case SALT_Q4_PAIR:
        cuda_q4_warp_exact_pair<<<dim3((r+15)/16,n),256,0,stream>>>(bank,
            w.value_offset,w.scale_offset,w.bias_offset,x,y,r,c);
        return 0;
    case SALT_Q4_BATCH64:
        cuda_q4_warp_batch64<<<r,512,0,stream>>>(bank,
            w.value_offset,w.scale_offset,w.bias_offset,x,y,r,c,n);
        return 0;
    case SALT_Q4_BATCH512:
        cuda_q4_warp_batch<<<r,1024,0,stream>>>(bank,
            w.value_offset,w.scale_offset,w.bias_offset,x,y,r,c,n);
        return 0;
    case SALT_Q4_TILE6:
        salt_q4_tile6<<<dim3((r+3)/4,(n+5)/6),128,0,stream>>>(bank,
            w.value_offset,w.scale_offset,w.bias_offset,x,y,r,c,n);
        return 0;
    default: break;
    }
    if ((w.value_offset | w.scale_offset | w.bias_offset | batch.input_offset |
         batch.destination_offset) > UINT32_MAX || (w.scale_offset | w.bias_offset) % 2 ||
        n > UINT32_MAX / c || n > UINT32_MAX / r) return -1;
    SaltQ4Offsets p = { (uint32_t)w.value_offset, (uint32_t)w.scale_offset,
        (uint32_t)w.bias_offset, (uint32_t)batch.input_offset,
        (uint32_t)batch.destination_offset, r, c, n };
    unsigned blocks = (r+7)/8;
    switch (kind) {
    case SALT_Q4_ROW:
        project<1><<<blocks,256,0,stream>>>(bank,work,p,position,capacity);
        break;
    case SALT_Q4_TILE8:
        project<8><<<dim3(blocks,(n+7)/8),256,0,stream>>>(bank,work,p,position,capacity);
        break;
    case SALT_Q4_PACKED8:
        salt_q4_packed8<<<blocks,256,0,stream>>>(bank,work,p);
        break;
    case SALT_Q4_FIXED:
        if (!Columns || c != Columns) return -1;
        switch (n) {
#define SALT_Q4_WIDTH(N) case N: project<N,Columns><<<blocks,256,0,stream>>>(bank,work,p); break
            SALT_Q4_WIDTH(1); SALT_Q4_WIDTH(2); SALT_Q4_WIDTH(3); SALT_Q4_WIDTH(4);
            SALT_Q4_WIDTH(5); SALT_Q4_WIDTH(6); SALT_Q4_WIDTH(7); SALT_Q4_WIDTH(8);
#undef SALT_Q4_WIDTH
            default: return -1;
        }
        break;
    case SALT_Q4_PANEL2:
        project_panel<2,Bands><<<dim3((r+15)/16,(n+15)/16),256,0,stream>>>(bank,work,p);
        break;
    case SALT_Q4_PANEL4:
        project_panel<4><<<dim3((r+31)/32,(n+15)/16),256,0,stream>>>(bank,work,p);
        break;
    default: return -1;
    }
    return 0;
}

/* Lower the caller's already resolved view to a borrowed TensorOps batch.
 * No pointer to either descriptor escapes this synchronous encode call. */
template<int Columns = 0, unsigned Bands = 1>
static inline int project_view(const SaltQ4Policy &policy, cudaStream_t stream,
        const unsigned char *bank, uint64_t values, uint64_t scales, uint64_t biases,
        unsigned char *work, size_t bytes, uint64_t input, uint64_t output,
        uint32_t rows, uint32_t cols, uint32_t count,
        const int *position = nullptr, int capacity = 0) {
    SaltTensorDesc d = {};
    d.rows = rows;
    d.cols = cols;
    d.storage.encoding = SALT_TENSOR_ENCODING_AFFINE_Q4;
    d.storage.group_size = 64;
    d.storage.value_offset = values;
    d.storage.scale_offset = scales;
    d.storage.bias_offset = biases;
    const SaltTensorDeviceBatch batch = { &d, sizeof d, 1, SALT_TENSOR_NO_OFFSET, 0,
        input, sizeof(float)*cols, output, sizeof(float)*rows, 0, count };
    return launch<Columns,Bands>(policy,batch,bank,work,bytes,stream,position,capacity);
}
} // namespace salt_cuda_q4
#endif
