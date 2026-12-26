#ifndef GLIMMER_PROJECTION_H
#define GLIMMER_PROJECTION_H
#include <stddef.h>
#include <stdint.h>

#ifdef GL_INT4
/* All offsets are byte offsets in the two engine allocations. */
typedef struct {
    uint32_t values, scales, biases, input, output, rows, cols, batch;
    uint32_t sums, steps;
    uint64_t base;
    uint32_t a16, bias; /* 0 = W4A8, otherwise SaltTensorEncoding and optional bias */
} GlProjection;
#elif defined(GL_CUDA)
#include "gpu_cuda_q4_plan.h"
typedef SaltQ4Offsets GlProjection;
#else
/* One borrowed view of the native allocation pair. All offsets are bytes. */
typedef struct {
    uint32_t values, scales, biases, input, output, rows, cols, batch;
} GlProjection;
#endif

typedef struct {
    void *weights, *work, *queue;
#ifdef GL_CUDA
    size_t work_bytes;
#else
    void *pipeline;
#endif
    GlProjection job[4];
    uint64_t completed[2], waves[2];
} GlDevice;

#ifdef __cplusplus
extern "C" {
#endif
int gl_device_open(GlDevice *device, void *bank, size_t bank_bytes,
                   void *work, size_t work_bytes);
int gl_device_run(GlDevice *device, int count);
void gl_device_close(GlDevice *device);
#ifdef __cplusplus
}
#endif
#endif
