/* GB10: map the engine's rolling physical banks and its canonical
 * work allocation once. Never register the source shards or stage a copy. */
#include <cuda_runtime.h>
#include "projection.h"

#ifdef GL_INT4
#include "fractional_cuda.cuh"
#else
#include "gpu_cuda_q4.cuh"
#endif

static int bind(void **view, void *base, size_t bytes) {
    if (cudaHostRegister(base, bytes, cudaHostRegisterMapped) != cudaSuccess) return -1;
    void *mapped = nullptr;
    if (cudaHostGetDevicePointer(&mapped, base, 0) != cudaSuccess || mapped != base) {
        cudaHostUnregister(base);
        return -1;
    }
    *view = mapped;
    return 0;
}

extern "C" int gl_device_open(GlDevice *d, void *bank, size_t bytes, void *work, size_t size) {
    cudaDeviceProp prop = {};
    cudaStream_t stream;
    if (cudaSetDevice(0) != cudaSuccess || cudaGetDeviceProperties(&prop, 0) != cudaSuccess ||
        !prop.canMapHostMemory || !prop.unifiedAddressing || prop.warpSize != 32 ||
        cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) return -1;
    d->queue = stream;
    d->work_bytes = size;
    return bind(&d->weights, bank, bytes) || bind(&d->work, work, size) ? -1 : 0;
}

extern "C" void gl_device_close(GlDevice *d) {
    if (d->queue) cudaStreamDestroy((cudaStream_t)d->queue);
    if (d->work) cudaHostUnregister(d->work);
    if (d->weights) cudaHostUnregister(d->weights);
}

extern "C" int gl_device_run(GlDevice *d, int count) {
    cudaStream_t stream = (cudaStream_t)d->queue;
    const unsigned char *bank = (const unsigned char *)d->weights;
    unsigned char *work = (unsigned char *)d->work;
    int rc = 0;
    for (int i = 0; i < count; i++) {
        GlProjection p = d->job[i];
#ifdef GL_INT4
        if (salt_fractional_cuda(stream, bank, work, p)) {
#else
        if (salt_cuda_q4::project_view(salt_cuda_q4::panel, stream, bank,
                p.values, p.scales, p.biases, work, d->work_bytes, p.input, p.output,
                p.rows, p.cols, p.batch) || cudaGetLastError() != cudaSuccess) {
#endif
            rc = -1;
            break;
        }
    }
    /* Drain earlier launches even when a later launch failed. */
    return cudaStreamSynchronize(stream) == cudaSuccess ? rc : -1;
}

#ifdef GL_CUDA_GRAPH
#include "execution_cuda.cuh"
#ifdef GL_LONG_CUDA
#include "vision_cuda.cuh"
#endif
#endif
