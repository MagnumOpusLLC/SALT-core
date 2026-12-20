/* Standalone accelerator test, not linked into serving. Compare every output
 * against the unmodified tree-capable attention kernel on the same stream. */
#define SALT_CUDA_TILED_PREFILL 1
#include "gpu_cuda.cu"
#include <vector>
#include <unistd.h>

#define REQUIRE(expr) do { if (!(expr)) { fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)
#define GPU(expr) REQUIRE((expr) == cudaSuccess)

__global__ static void fill_input(float *x, size_t n, unsigned seed) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t t = (uint32_t)i + seed;
        t = (t ^ (t >> 16)) * 0x7feb352du;
        t = (t ^ (t >> 15)) * 0x846ca68bu;
        x[i] = ((int)(t >> 8) - 8388608) * (1.0f / 33554432.0f);
    }
}

static int check(uint32_t source, uint32_t rows, bool local) {
    const uint32_t end = source + rows, heads = 16u;
    const uint32_t kv_heads = local ? 8u : 2u, dim = local ? 256u : 512u;
    const uint32_t capacity = local ? 1024u : end;
    const uint32_t stride = end < capacity ? end : capacity;
    const uint32_t kv = kv_heads * dim, width = heads * dim;
    const size_t elements = rows * width, scratch = (size_t)stride * 256u;
    const size_t history = (size_t)capacity * kv, frontier = (size_t)rows * kv;
    const size_t inputs = elements + 2 * (history + frontier);
    float *data;
    uint32_t *metadata;
    GPU(cudaMalloc(&data, (inputs + scratch + 2 * elements) * sizeof(float)));
    GPU(cudaMalloc(&metadata, (2 * rows + 2) * sizeof(uint32_t)));
    std::vector<uint32_t> meta(2 * rows + 2, 0);
    meta[0] = source;
    for (uint32_t r = 0; r < rows; r++) {
        meta[1 + r] = r ? r - 1 : UINT32_MAX;
        meta[1 + rows + r] = r;
    }
    GPU(cudaMemcpy(metadata, meta.data(), meta.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    fill_input<<<(inputs + 255) / 256, 256>>>(data, inputs, source + 35u);
    GPU(cudaMemset(data + inputs, 0xff, (scratch + 2 * elements) * sizeof(float)));
    CudaPrefillAttention a = {};
    a.queries = data;
    a.keys = data + elements;
    a.values = a.keys + history;
    a.new_keys = a.values + history;
    a.new_values = a.new_keys + frontier;
    a.scores = data + inputs;
    a.output = a.scores + scratch;
    float *reference = a.output + elements;
    a.status = (int *)(metadata + 2 * rows + 1);
    a.source = source;
    a.heads = heads;
    a.group = heads / kv_heads;
    a.dim = dim;
    a.window = local ? capacity : 0;
    a.kv_width = kv;
    a.mode = local ? SALT_TEXT_KV_PRIVATE_RING : SALT_TEXT_KV_PRIVATE_ABSOLUTE;
    a.capacity = capacity;
    a.stride = stride;
    a.scale = 1.0f;
    cuda_text_attention_body<<<rows * heads, 256, stride * sizeof(float)>>>(
        !local, heads, kv_heads, dim, a.window, a.scale, metadata, metadata + 1,
        metadata + rows + 1, rows, width, kv, a.mode, capacity, a.queries,
        a.keys, a.values, a.new_keys, a.new_values, reference, a.status);
    GPU(cudaGetLastError());
    uint32_t launches = 0;
    REQUIRE(!(local ? cuda_prefill_tiles<2>(a, rows, scratch, 0, &launches)
                    : cuda_prefill_tiles<4>(a, rows, scratch, 0, &launches)));
    REQUIRE(launches == 3u * ((rows * heads + 255u) / 256u));
    std::vector<float> outputs(2 * elements);
    GPU(cudaMemcpy(outputs.data(), a.output, outputs.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int error;
    GPU(cudaMemcpy(&error, a.status, sizeof error, cudaMemcpyDeviceToHost));
    REQUIRE(!error);
    for (size_t i = 0; i < elements; ++i) {
        if (!isfinite(outputs[i]) || memcmp(&outputs[i], &outputs[elements + i], sizeof(float))) {
            fprintf(stderr, "mismatch source=%u rows=%u local=%d index=%zu\n", source, rows, local, i);
            return 1;
        }
    }
    printf("PASS source=%u rows=%u local=%d values=%zu launches=%u\n", source, rows, local, elements, launches);
    GPU(cudaFree(metadata));
    GPU(cudaFree(data));
    return 0;
}

static int check_ranges() {
    const long page_size = sysconf(_SC_PAGESIZE);
    REQUIRE(page_size > 0);
    const size_t page = (size_t)page_size;
    void *base = nullptr;
    REQUIRE(!posix_memalign(&base, page, page * 4));
    memset(base, 0x5a, page * 4);
    const uint32_t kind = SALT_GPU_RESOURCE_TRUNK;
    SaltCudaRange ranges[] = {{0, page, 2 * page}, {0, 3 * page, 4 * page}};
    SaltGpuWeightResourceUsage usage = {};
    REQUIRE(!salt_gpu_init());
    REQUIRE(!salt_gpu_weight_resource_describe(kind, 0, base, page * 4));
    /* Reject an overrun after the first registration; retrying the same
     * first page also checks that the failed attempt released it. */
    ranges[1].end++;
    REQUIRE(salt_cuda_register_trunk_ranges(0, ranges, 2) != 0);
    ranges[1].end--;
    REQUIRE(!salt_cuda_register_trunk_ranges(0, ranges, 2));
    const CudaResource *r = cuda_resource(kind, 0);
    REQUIRE(r && r->device == base && r->registered == 2);
    REQUIRE(cuda_registered_extent(r, page, page));
    REQUIRE(cuda_registered_extent(r, 3 * page, page));
    REQUIRE(!cuda_registered_extent(r, 2 * page - 1, 2));
    REQUIRE(!cuda_registered_extent(r, 0, page));
    REQUIRE(!salt_gpu_weight_resource_usage(&usage, sizeof usage));
    REQUIRE(usage.registered_bytes == 2 * page && usage.described_bytes == 4 * page);
    REQUIRE(!salt_gpu_weight_resource_unbind(kind, 0));
    REQUIRE(!salt_gpu_weight_resource_usage(&usage, sizeof usage));
    REQUIRE(!usage.registered_bytes && !usage.active_resources);
    REQUIRE(!salt_gpu_free());
    free(base);
    puts("PASS disjoint registrations, failure cleanup, hole rejection, accounting and teardown");
    return 0;
}

int main() {
    REQUIRE(!check_ranges());
    GPU(cudaFuncSetAttribute(cuda_text_attention_body,
        cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));
    for (bool local : {false, true}) {
        REQUIRE(!check(0, 256, local));
        REQUIRE(!check(991, 67, local));
        REQUIRE(!check(3891, 129, local));
        REQUIRE(!check(12032, 256, local));
        REQUIRE(!check(12288, 17, local));
    }
    return 0;
}
