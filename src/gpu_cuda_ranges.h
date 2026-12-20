#ifndef SALT_GPU_CUDA_RANGES_H
#define SALT_GPU_CUDA_RANGES_H
#include <stddef.h>
#include <stdint.h>

/* CUDA-private registration extents, not tensor addresses. The owner retains
 * sorted, nonoverlapping ranges until resource teardown. */
typedef struct SaltCudaRange {
    uint32_t resource_id;
    size_t begin, end;
} SaltCudaRange;

#ifdef __cplusplus
extern "C"
#endif
int salt_cuda_register_trunk_ranges(uint32_t id, const SaltCudaRange *ranges,
                                    size_t count);
#endif
