#ifndef SALT_GPU_CUDA_Q4_TILE6_CUH
#define SALT_GPU_CUDA_Q4_TILE6_CUH
/* Six complete rows, four warps. Also compiled by the HIP adapter. */
__device__ static float salt_tile6_bf16(const unsigned char *p) {
    uint32_t bits = ((uint32_t)p[0] | ((uint32_t)p[1] << 8u)) << 16u;
    return __uint_as_float(bits);
}

__global__ static void salt_q4_tile6(
        const unsigned char *weights, uint64_t value_offset,
        uint64_t scale_offset, uint64_t bias_offset,
        const float *input, float *output, uint32_t rows,
        uint32_t cols, uint32_t jobs) {
    enum { TILE_ROWS = 6 };
    uint32_t lane = (uint32_t)threadIdx.x & 31u;
    uint32_t warp = (uint32_t)threadIdx.x >> 5u;
    uint32_t row = (uint32_t)blockIdx.x * 4u + warp;
    uint32_t job_base = (uint32_t)blockIdx.y * TILE_ROWS;
    float accumulators[TILE_ROWS] = {
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };
#if defined(__HIPCC__)
    unsigned long long mask = ~0ull;
#else
    unsigned int mask = 0xffffffffu;
#endif
    if (row < rows) {
        for (uint32_t column = lane; column < cols; column += 32u) {
            uint64_t p = (uint64_t)row * cols + column;
            uint64_t group = p / 64u;
            uint32_t packed = *(const uint32_t *)(const void *)(
                weights + value_offset + (p >> 3u) * 4u);
            uint32_t code = (packed >> ((uint32_t)(p & 7u) * 4u)) & 15u;
            float value = __fadd_rn(
                __fmul_rn((float)code,
                    salt_tile6_bf16(weights + scale_offset + group * 2u)),
                salt_tile6_bf16(weights + bias_offset + group * 2u));
            #pragma unroll
            for (uint32_t item = 0; item < TILE_ROWS; item++) {
                uint32_t job = job_base + item;
                if (job < jobs)
                    accumulators[item] = __fadd_rn(accumulators[item],
                        __fmul_rn(value,
                            input[(size_t)job * cols + column]));
            }
        }
    }
    #pragma unroll
    for (uint32_t item = 0; item < TILE_ROWS; item++) {
        uint32_t job = job_base + item;
        float lane_sum = 0.0f;
        int base = (int)lane & 3;
        #pragma unroll
        for (int source = 0; source < 8; source++)
            lane_sum = __fadd_rn(lane_sum,
                __shfl_sync(mask, accumulators[item], base + 4 * source, 32));
        float lane0 = __shfl_sync(mask, lane_sum, 0, 32);
        float lane1 = __shfl_sync(mask, lane_sum, 1, 32);
        float lane2 = __shfl_sync(mask, lane_sum, 2, 32);
        float lane3 = __shfl_sync(mask, lane_sum, 3, 32);
        float even = __fadd_rn(lane0, lane2);
        float odd = __fadd_rn(lane1, lane3);
        if (lane == 0u && row < rows && job < jobs)
            output[(size_t)job * rows + row] = __fadd_rn(even, odd);
    }
}
#endif
