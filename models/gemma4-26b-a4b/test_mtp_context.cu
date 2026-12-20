/* Standalone GB10 regression, never linked into the server. Use the production
 * assistant, a fixed synthetic target row and a deterministic K/V history.
 * Compare ALL draft logits, not just the winning token. */
#include "src/gemma4_mtp_cuda.cu"

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)
#define GPU(call) CHECK((call) == cudaSuccess)

namespace {
constexpr unsigned cap = 33792;
constexpr unsigned window = 1024;
static CudaTextProgramState backend;
static float expected[V], observed[V];

__global__ void fill_rows(float *data, unsigned size) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        unsigned x = (i * 2654435761u) ^ (i >> 6);
        data[i] = (int(x >> 24) - 128) * (1.0f / 2048.0f);
    }
}

/* Independent chronological write into the ring, including the newest row. */
__global__ void pack_ring(float *ring, const float *absolute, unsigned pos) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned row = i / 2048;
    if (row < pos && row < window) {
        unsigned t = pos - 1u - row;
        ring[(t % window) * 2048 + i % 2048] = absolute[t * 2048 + i % 2048];
    }
}
}

int main(int argc, char **argv) {
    CHECK(argc == 2);
    CHECK(!salt_gpu_init());
    auto &b = backend;
    SaltTextVerifyProgram program = {};
    SaltTextModelExecDesc model = {};
    G4Mtp mtp = {};
    model.embedding_scale = 1.0f;
    program.descriptor = &model;
    program.maximum_candidates = 1;
    program.maximum_context = cap;
    program.layer_count = 30;
    program.hidden = H;
    program.vocabulary = V;
    program.layout.routed_input = H * sizeof(float);
    program.layout.routed_gate = program.layout.routed_input + sizeof(Scratch);
    b.program = &program;
    b.ready = 1;
    b.magic = CUDA_TEXT_STATE_MAGIC;
    cudaDeviceProp prop = {};
    cudaFuncAttributes attr = {};
    GPU(cudaGetDeviceProperties(&prop, 0));
    GPU(cudaFuncGetAttributes(&attr, cuda_text_attention_body));
    const size_t limit = prop.sharedMemPerBlockOptin - attr.sharedSizeBytes;
    CHECK(limit / sizeof(float) < 32768 && limit >= window * sizeof(float));
    GPU(cudaFuncSetAttribute(cuda_text_attention_body,
        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)limit));
    b.attention_dynamic_limit = limit;
    b.attention_score_workspace_floats = 16u * cap;
    GPU(cudaMalloc(&b.attention_score_workspace, 16u * cap * sizeof(float)));
    GPU(cudaMalloc(&b.canonical.backend, program.layout.routed_gate));
    GPU(cudaMallocHost(&b.canonical.contents, program.layout.routed_gate));
    GPU(cudaMemset(b.canonical.backend, 0, program.layout.routed_gate));
    auto &local = b.layers[28].kv;
    auto &global = b.layers[29].kv;
    float *absolute, *ring, *shared;
    GPU(cudaMalloc(&absolute, cap * 2048u * sizeof(float)));
    GPU(cudaMalloc(&ring, window * 2048u * sizeof(float)));
    GPU(cudaMalloc(&shared, cap * 1024u * sizeof(float)));
    fill_rows<<<cap * 8, 256>>>(absolute, cap * 2048u);
    fill_rows<<<cap * 4, 256>>>(shared, cap * 1024u);
    fill_rows<<<H / 256, 256>>>(static_cast<float *>(b.canonical.backend), H);
    /* Root 0 only; one zero-valued affine embedding row suffices. */
    unsigned char *embedding;
    GPU(cudaMalloc(&embedding, H));
    GPU(cudaMemset(embedding, 0, H));
    b.embedding.resource = embedding;
    b.embedding.encoding = SALT_TENSOR_ENCODING_AFFINE_Q4;
    local.width = 2048;
    local.keys = local.values = ring;
    local.private_mode = SALT_TEXT_KV_PRIVATE_RING;
    local.row_capacity = window;
    global.width = 1024;
    global.keys = global.values = shared;
    global.private_mode = SALT_TEXT_KV_PRIVATE_ABSOLUTE;
    global.row_capacity = cap;
    mtp.path = argv[1];
    CHECK(!g4_mtp_cuda_init(&mtp, &b, 3));
    auto *scratch = static_cast<Scratch *>(mtp.workspace);
    const unsigned boundary = (unsigned)(limit / sizeof(float));
    const unsigned cases[] = {1, 1023, 1024, 1025, 2048, 2049, 4096, 12288,
                              boundary, boundary + 1, 32768, cap - 1};
    for (unsigned p : cases) {
        int32_t control, candidate;
        local.keys = local.values = absolute;
        local.row_capacity = cap;
        local.private_mode = SALT_TEXT_KV_PRIVATE_ABSOLUTE;
        b.attention_dynamic_limit = window * sizeof(float);
        CHECK(!g4_mtp_cuda_draft(&mtp, &b, 0, p, 1, &control));
        GPU(cudaMemcpy(expected, scratch->logits, sizeof expected, cudaMemcpyDeviceToHost));
        pack_ring<<<window * 8, 256>>>(ring, absolute, p);
        local.keys = local.values = ring;
        local.row_capacity = window;
        local.private_mode = SALT_TEXT_KV_PRIVATE_RING;
        b.attention_dynamic_limit = limit;
        CHECK(!g4_mtp_cuda_draft(&mtp, &b, 0, p, 1, &candidate));
        GPU(cudaMemcpy(observed, scratch->logits, sizeof observed, cudaMemcpyDeviceToHost));
        CHECK(control == candidate && !memcmp(expected, observed, sizeof expected));
        printf("PASS position=%u shared_limit=%u logits=%d token=%d\n", p, boundary, V, candidate);
    }
    CHECK(!g4_mtp_cuda_close(&mtp));
    GPU(cudaFree(embedding)); GPU(cudaFree(ring)); GPU(cudaFree(absolute)); GPU(cudaFree(shared));
    GPU(cudaFree(b.attention_score_workspace)); GPU(cudaFree(b.canonical.backend));
    GPU(cudaFreeHost(b.canonical.contents));
    CHECK(!salt_gpu_free());
    return 0;
}
