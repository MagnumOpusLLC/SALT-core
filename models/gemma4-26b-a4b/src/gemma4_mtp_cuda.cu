/* Gemma-only CUDA translation unit. Compile the ordinary backend once, with
 * its private stream, KV views, affine embedding and exact operators in scope.
 * The assistant never writes live KV, final_state or target logits. */
#include "gpu_cuda.cu"
#include "gemma4_mtp_cuda.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {
/* Absolute byte offsets in Google's pinned BF16 safetensors. The three
 * sliding blocks and one global block share target layers 28 and 29. */
struct Layer {
    uint32_t input, scalar, down, gate, up, post_attn, post_ffn, pre_ffn, o, qnorm, q;
};
static const Layer layers[] = {
    {536876280,536878328,536878330,553655546,570432762,587209978,587212026,587214074,587216122,595604730,595605242},
    {603993850,603995898,603995900,620773116,637550332,654327548,654329596,654331644,654333692,662722300,662722812},
    {671111420,671113468,671113470,687890686,704667902,721445118,721447166,721449214,721451262,729839870,729840382},
    {738228990,738231038,738231040,755008256,771785472,788562688,788564736,788566784,788568832,805346048,805347072}
};
enum { HEAD = 5368, NORM = 822124288, POST = 822126336, PRE = 827893504,
       D = 1024, H = 2816, FF = 8192, V = 262144, BF = SALT_TENSOR_ENCODING_BF16 };
static_assert(PRE + D * 2 * H * 2 == G4_MTP_BYTES, "assistant layout");

/* The routed-input work area is dead between completed target transactions.
 * Reuse its prefix for the entire draft, never a second arena or KV mirror. */
struct Scratch {
    int status;
    int32_t ids[1 + G4_MTP_MAX_EXTRA];
    uint32_t position, last, zero;
    float combined[2 * H], x[D], norm[D], branch[D];
    float q[FF], attn[FF], gate[FF], up[FF], logits[V];
    int32_t winners[256];
};

static int authenticated_fd(const char *path) {
    char name[4096], actual[256], expected[256];
    struct stat st, receipt;
    int len = snprintf(name, sizeof name, "%s.salt-mtp", path);
    if (path[0] != '/' || len < 1 || (size_t)len >= sizeof name) return -1;
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return -1;
    int r = open(name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (r >= 0 && !fstat(fd, &st) && S_ISREG(st.st_mode) &&
        st.st_size == G4_MTP_BYTES && !fstat(r, &receipt) &&
        S_ISREG(receipt.st_mode) && receipt.st_uid == geteuid() &&
        !(receipt.st_mode & 077)) {
        len = snprintf(expected, sizeof expected,
            "G4MTP1 006c8713b29b046e296c0f0b7c524aa9264ae07ae8b0c3888b9bc062242297ff "
            "%llu %llu %llu %lld %lld\n", (unsigned long long)st.st_dev,
            (unsigned long long)st.st_ino, (unsigned long long)st.st_size,
            st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec,
            st.st_ctim.tv_sec * 1000000000LL + st.st_ctim.tv_nsec);
        if (len > 0 && (size_t)len < sizeof expected && receipt.st_size == len &&
            read(r, actual, sizeof actual) == len && !memcmp(actual, expected, len)) {
            close(r);
            return fd;
        }
    }
    if (r >= 0) close(r);
    close(fd);
    return -1;
}

__global__ void init_draft(Scratch *s, int root, unsigned position) {
    s->ids[0] = root;
    s->status = 0;
    s->position = position;
    s->last = position - 1;
    s->zero = 0;
}

__global__ void apply_scalar(float *x, const unsigned char *w) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    x[i] = __fmul_rn(x[i], cuda_bf16(w));
}

/* Two reductions, with token ID as the deterministic tie-break. */
__global__ void best_id(Scratch *s, unsigned step, bool final) {
    __shared__ int indices[256];
    unsigned lane = threadIdx.x;
    int best = final ? s->winners[lane] : (int)(blockIdx.x * 256 + lane);
    if (!final) {
        for (int i = best; i < V; i += 65536) {
            if (!isfinite(s->logits[i])) cuda_text_fail(&s->status);
            if (s->logits[i] > s->logits[best]) best = i;
        }
    }
    indices[lane] = best;
    for (unsigned d = 128; d; d /= 2) {
        __syncthreads();
        if (lane < d) {
            int b = indices[lane + d];
            if (s->logits[b] > s->logits[best] ||
                (s->logits[b] == s->logits[best] && b < best)) best = b;
            indices[lane] = best;
        }
    }
    if (!lane) {
        if (final) s->ids[step + 1] = best;
        else s->winners[blockIdx.x] = best;
    }
}
} // namespace

extern "C" int g4_mtp_cuda_close(G4Mtp *mtp) {
    if (!mtp->mapping) return 0;
    if (salt_gpu_weight_resource_unbind(SALT_GPU_RESOURCE_TRUNK, mtp->resource))
        return -1;
    int rc = munmap(mtp->mapping, G4_MTP_BYTES);
    memset(mtp, 0, sizeof *mtp);
    return rc;
}

extern "C" int g4_mtp_cuda_init(G4Mtp *mtp, void *opaque, uint32_t resource) {
    auto *state = static_cast<CudaTextProgramState *>(opaque);
    if (!state || !state->ready || state->magic != CUDA_TEXT_STATE_MAGIC ||
        state->program->layer_count != 30 || state->program->hidden != H ||
        state->program->vocabulary != V || state->embedding.encoding != SALT_TENSOR_ENCODING_AFFINE_Q4 ||
        !state->program->maximum_context)
        return -1;
    const uint32_t context = state->program->maximum_context;
    /* The registered target reserves a wave of scores at initialization.
     * One draft row needs only 16 heads, on that same ordered stream. */
    if (context > state->attention_dynamic_limit / sizeof(float) &&
        (!state->attention_score_workspace ||
         state->attention_score_workspace_floats / 16u < context)) return -1;
    const auto &layout = state->program->layout;
    if (layout.routed_gate < layout.routed_input ||
        layout.routed_gate - layout.routed_input < sizeof(Scratch)) return -1;
    for (int i = 28; i <= 29; ++i) {
        const auto &kv = state->layers[i].kv;
        if (!kv.keys || !kv.values || kv.width != (i == 29 ? 1024u : 2048u))
            return -1;
        if (kv.private_mode == SALT_TEXT_KV_PRIVATE_ABSOLUTE) {
            if (kv.row_capacity < context) return -1;
        } else if (i != 28 || kv.private_mode != SALT_TEXT_KV_PRIVATE_RING ||
                   kv.row_capacity < 1024u) return -1;
    }
    int fd = authenticated_fd(mtp->path);
    if (fd < 0) return -1;
    void *map = mmap(NULL, G4_MTP_BYTES, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (map == MAP_FAILED) return -1;
    if (salt_gpu_weight_resource_bind(SALT_GPU_RESOURCE_TRUNK, resource, map, G4_MTP_BYTES)) {
        munmap(map, G4_MTP_BYTES);
        return -1;
    }
    mtp->mapping = map;
    mtp->resource = resource;
    CudaResource *ref = cuda_resource_record(SALT_GPU_RESOURCE_TRUNK, resource);
    if (!ref || !ref->device || ref->policy != SALT_GPU_WEIGHT_ADDRESS_REGISTERED_PERSISTENT)
        return -1;
    mtp->weights = ref->device;
    mtp->workspace = cuda_text_bytes(state, layout.routed_input);
    return 0;
}

extern "C" int g4_mtp_cuda_draft(G4Mtp *mtp, void *opaque, int32_t root,
                                  uint32_t position, uint32_t extra, int32_t *suffix) {
    auto *state = static_cast<CudaTextProgramState *>(opaque);
    if (!state || !state->ready || !mtp->weights || !suffix || !position ||
        root < 0 || root >= V || !extra || extra > G4_MTP_MAX_EXTRA ||
        position >= state->program->maximum_context ||
        mtp->hidden_row >= state->program->maximum_candidates) return -1;
    auto *s = static_cast<Scratch *>(mtp->workspace);
    auto stream = state->stream;
    const auto *w = mtp->weights;
    const auto &emb = state->embedding;
    const float *hidden = cuda_text_f32(state, state->program->layout.final_state) +
                          (size_t)mtp->hidden_row * H;
    auto mv = [&](uint32_t offset, int rows, int cols, const float *x, float *y) {
        cuda_bf16_warp_exact<<<rows / 4, 128, 0, stream>>>(w, offset, x, y, rows, cols);
    };
    auto norm = [&](uint32_t offset) {
        cuda_text_rmsnorm_ledger_rows<<<1, 256, D * sizeof(float), stream>>>(
            s->x, D, w + offset, BF, s->norm, D, 1, D, 1e-6f, 1, &s->status);
    };
    auto residual = [&](uint32_t offset) {
        cuda_text_residual_postnorm_ledger_rows<<<1, 256, D * sizeof(float), stream>>>(
            s->x, s->branch, w + offset, BF, s->x, 1, D, 1e-6f, &s->status);
    };
    init_draft<<<1, 1, 0, stream>>>(s, root, position);
    cuda_text_copy<<<H / 256, 256, 0, stream>>>(hidden, s->combined + H, H);
    for (unsigned step = 0; step < extra; ++step) {
        cuda_text_embedding_q4<<<H / 256, 256, 0, stream>>>(emb.resource,
            emb.value_offset, emb.scale_offset, emb.bias_offset, s->ids + step,
            1, V, H, state->program->descriptor->embedding_scale, s->combined, &s->status);
        mv(PRE, D, H * 2, s->combined, s->x);
        for (unsigned i = 0; i < 4; ++i) {
            const Layer &l = layers[i];
            bool global = i == 3;
            unsigned dim = global ? 512 : 256, width = dim * 16;
            const auto &kv = state->layers[global ? 29 : 28].kv;
            norm(l.input);
            mv(l.q, width, D, s->norm, s->q);
            /* Q only. Every assistant step uses the same absolute position. */
            cuda_text_attention_transform<<<16, 256, 0, stream>>>(16, 0, dim,
                global ? 128 : 256, dim, global ? 1e6f : 1e4f, &s->position,
                &s->zero, 1, width, 0, 1e-6f, 0, 0, s->q, nullptr, nullptr,
                w + l.qnorm, BF, nullptr, BF, nullptr, nullptr, &s->status);
            /* Read the last published row as the attention kernel's current
             * row. No tentative assistant K/V are materialized or appended. */
            uint32_t row = position - 1u;
            if (kv.private_mode == SALT_TEXT_KV_PRIVATE_RING) row %= kv.row_capacity;
            const size_t last = (size_t)row * kv.width;
            const uint32_t visible = !global && position > 1024u ? 1024u : position;
            const size_t bytes = (size_t)visible * sizeof(float);
            if (bytes <= state->attention_dynamic_limit) {
                cuda_text_attention_body<<<16, 256, bytes, stream>>>(
                    global, 16, global ? 2 : 8, dim, 1024, 1.0f, &s->last, &s->zero,
                    &s->zero, 1, width, kv.width, kv.private_mode, kv.row_capacity,
                    s->q, kv.keys, kv.values, kv.keys + last, kv.values + last,
                    s->attn, &s->status);
            } else {
                float *scores = state->attention_score_workspace;
                cuda_text_attention_scores_global_exact<<<16, 256, 0, stream>>>(
                    global, 16, global ? 2 : 8, dim, 1024, 1.0f, &s->last, &s->zero,
                    &s->zero, 1, width, kv.width, kv.private_mode, kv.row_capacity,
                    s->q, kv.keys, kv.keys + last, 0, 16, visible, scores, &s->status);
                cuda_text_attention_reduce_global_exact<<<16, 256, 0, stream>>>(
                    global, 16, global ? 2 : 8, dim, 1024, &s->last, &s->zero,
                    &s->zero, 1, width, kv.width, kv.private_mode, kv.row_capacity,
                    kv.values, kv.values + last, 0, 16, visible, scores,
                    s->attn, &s->status);
            }
            mv(l.o, D, width, s->attn, s->branch);
            residual(l.post_attn);
            norm(l.pre_ffn);
            mv(l.gate, FF, D, s->norm, s->gate);
            mv(l.up, FF, D, s->norm, s->up);
            cuda_text_activate<<<FF / 256, 256, 0, stream>>>(s->gate, s->up,
                s->gate, FF, &s->status);
            mv(l.down, D, FF, s->gate, s->branch);
            residual(l.post_ffn);
            apply_scalar<<<D / 256, 256, 0, stream>>>(s->x, w + l.scalar);
        }
        norm(NORM);
        if (step + 1 < extra) mv(POST, H, D, s->norm, s->combined + H);
        mv(HEAD, V, D, s->norm, s->logits);
        best_id<<<256, 256, 0, stream>>>(s, step, false);
        best_id<<<1, 256, 0, stream>>>(s, step, true);
    }
    /* One completion for the entire chain. Return only IDs and status. */
    auto *host = reinterpret_cast<Scratch *>(static_cast<unsigned char *>(
        state->canonical.contents) + state->program->layout.routed_input);
    if (cudaGetLastError() != cudaSuccess ||
        cudaMemcpyAsync(host, s, offsetof(Scratch, position), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess || cudaStreamSynchronize(stream) != cudaSuccess ||
        host->status || host->ids[0] != root) return -1;
    memcpy(suffix, host->ids + 1, extra * sizeof(int32_t));
    return 0;
}
