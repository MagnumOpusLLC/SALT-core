/* Initialization-only non-expert source binding from the authenticated bin. */
#include "bin.h"

#include <stdio.h>

static int add_tensor(uint64_t *sum, const Q4BinTensor *part) {
    if (!part->bytes || part->bytes > UINT64_MAX - *sum) return -1;
    *sum += part->bytes;
    return 0;
}

static int add_affine(uint64_t *sum, const Q4BinAffine *part) {
    return add_tensor(sum, &part->values) ||
           add_tensor(sum, &part->scales) ||
           add_tensor(sum, &part->biases) ? -1 : 0;
}

static int add_hyper(uint64_t *sum, const Q4HyperSource *part) {
    return add_tensor(sum, &part->norm) ||
           add_affine(sum, &part->mix_up) ||
           add_affine(sum, &part->mix_down) ? -1 : 0;
}

static int add_attention(uint64_t *sum, const Q4AttentionSource *part) {
    return add_affine(sum, &part->q) || add_affine(sum, &part->k) ||
           add_affine(sum, &part->v) || add_affine(sum, &part->output) ||
           add_affine(sum, &part->index_qk) ||
           add_tensor(sum, &part->q_norm) || add_tensor(sum, &part->k_norm) ||
           add_tensor(sum, &part->index_q_norm) ||
           add_tensor(sum, &part->index_k_norm) ? -1 : 0;
}

static int add_delta(uint64_t *sum, const Q4DeltaSource *part) {
    return add_affine(sum, &part->a) || add_affine(sum, &part->b) ||
           add_affine(sum, &part->qkv) || add_affine(sum, &part->z) ||
           add_affine(sum, &part->output) ||
           add_tensor(sum, &part->a_log) ||
           add_tensor(sum, &part->dt_bias) || add_tensor(sum, &part->conv) ||
           add_tensor(sum, &part->norm) ? -1 : 0;
}

static int add_ple(uint64_t *sum, const Q4PleBlockSource *part) {
    return add_affine(sum, &part->key) || add_affine(sum, &part->value) ||
           add_tensor(sum, &part->conv) ||
           add_tensor(sum, &part->norm_conv) ||
           add_tensor(sum, &part->norm_key) ||
           add_tensor(sum, &part->norm_query) ? -1 : 0;
}

static int tensor(const Q4Bin *bin, unsigned layer, const char *suffix,
                  Q4TensorDtype dtype, unsigned rank,
                  uint64_t a, uint64_t b, uint64_t c, Q4BinTensor *out) {
    char name[160];
    Q4BinTensor found;
    int n = snprintf(name, sizeof name, "model.layers.%u.%s", layer, suffix);
    if (!out || n < 0 || (size_t)n >= sizeof name ||
        q4_bin_tensor(bin, name, &found) || found.dtype != dtype ||
        found.rank != rank || found.shape[0] != a ||
        (rank > 1u && found.shape[1] != b) ||
        (rank > 2u && found.shape[2] != c)) return -1;
    *out = found;
    return 0;
}

static int affine(const Q4Bin *bin, unsigned layer, const char *suffix,
                  uint64_t rows, uint64_t cols, Q4BinAffine *out) {
    char name[160];
    int n = snprintf(name, sizeof name, "model.layers.%u.%s", layer, suffix);
    if (n < 0 || (size_t)n >= sizeof name) return -1;
    return q4_bin_affine_q4(bin, name, rows, cols, out);
}

static int hyper(const Q4Bin *bin, unsigned layer, const char *prefix,
                 Q4HyperSource *out) {
    char name[128];
    int n = snprintf(name, sizeof name, "%s.hc_norm.weight", prefix);
    if (n < 0 || (size_t)n >= sizeof name ||
        tensor(bin, layer, name, Q4_TENSOR_BF16, 1u,
               8192u, 0u, 0u, &out->norm)) return -1;
    n = snprintf(name, sizeof name, "%s.input_mix_weight_up", prefix);
    if (n < 0 || (size_t)n >= sizeof name ||
        affine(bin, layer, name, 8192u, 256u, &out->mix_up)) return -1;
    n = snprintf(name, sizeof name, "%s.input_mix_weight_down", prefix);
    return n < 0 || (size_t)n >= sizeof name ||
        affine(bin, layer, name, 260u, 8192u, &out->mix_down) ? -1 : 0;
}

static int shared(const Q4Bin *bin, unsigned layer,
                  Q4TrunkLayerSource *out) {
    return tensor(bin, layer, "mlp.gate.weight", Q4_TENSOR_BF16,
                  2u, 256u, 2048u, 0u, &out->router) ||
        affine(bin, layer, "mlp.shared_expert_gate",
               1u, 2048u, &out->shared_expert_gate) ||
        affine(bin, layer, "mlp.shared_expert.gate_proj",
               512u, 2048u, &out->shared_gate) ||
        affine(bin, layer, "mlp.shared_expert.up_proj",
               512u, 2048u, &out->shared_up) ||
        affine(bin, layer, "mlp.shared_expert.down_proj",
               2048u, 512u, &out->shared_down) ? -1 : 0;
}

static int attention(const Q4Bin *bin, unsigned layer,
                     Q4AttentionSource *out) {
    return affine(bin, layer, "self_attn.q_proj", 8192u, 2048u, &out->q) ||
        affine(bin, layer, "self_attn.k_proj", 512u, 2048u, &out->k) ||
        affine(bin, layer, "self_attn.v_proj", 512u, 2048u, &out->v) ||
        affine(bin, layer, "self_attn.o_proj", 2048u, 4096u,
               &out->output) ||
        affine(bin, layer, "self_attn.indexer.index_qk_proj",
               640u, 2048u, &out->index_qk) ||
        tensor(bin, layer, "self_attn.q_norm.weight", Q4_TENSOR_BF16,
               1u, 256u, 0u, 0u, &out->q_norm) ||
        tensor(bin, layer, "self_attn.k_norm.weight", Q4_TENSOR_BF16,
               1u, 256u, 0u, 0u, &out->k_norm) ||
        tensor(bin, layer, "self_attn.indexer.q_layernorm.weight",
               Q4_TENSOR_BF16, 1u, 128u, 0u, 0u, &out->index_q_norm) ||
        tensor(bin, layer, "self_attn.indexer.k_layernorm.weight",
               Q4_TENSOR_BF16, 1u, 128u, 0u, 0u, &out->index_k_norm) ? -1 : 0;
}

static int delta(const Q4Bin *bin, unsigned layer, Q4DeltaSource *out) {
    return affine(bin, layer, "linear_attn.in_proj_a", 32u, 2048u, &out->a) ||
        affine(bin, layer, "linear_attn.in_proj_b", 32u, 2048u, &out->b) ||
        affine(bin, layer, "linear_attn.in_proj_qkv", 8192u, 2048u,
               &out->qkv) ||
        affine(bin, layer, "linear_attn.in_proj_z", 4096u, 2048u,
               &out->z) ||
        affine(bin, layer, "linear_attn.out_proj", 2048u, 4096u,
               &out->output) ||
        tensor(bin, layer, "linear_attn.A_log", Q4_TENSOR_BF16,
               1u, 32u, 0u, 0u, &out->a_log) ||
        tensor(bin, layer, "linear_attn.dt_bias", Q4_TENSOR_BF16,
               1u, 32u, 0u, 0u, &out->dt_bias) ||
        tensor(bin, layer, "linear_attn.conv1d.weight", Q4_TENSOR_BF16,
               3u, 8192u, 4u, 1u, &out->conv) ||
        tensor(bin, layer, "linear_attn.norm.weight", Q4_TENSOR_BF16,
               1u, 128u, 0u, 0u, &out->norm) ? -1 : 0;
}

static int ple(const Q4Bin *bin, unsigned layer, Q4PleBlockSource *out) {
    return affine(bin, layer, "ple.key_proj", 8192u, 2048u,
                  &out->key) ||
        affine(bin, layer, "ple.value_proj", 2048u, 2048u,
               &out->value) ||
        tensor(bin, layer, "ple.conv1d.weight", Q4_TENSOR_BF16,
               3u, 8192u, 4u, 1u, &out->conv) ||
        tensor(bin, layer, "ple.norm_conv.weight", Q4_TENSOR_BF16,
               1u, 8192u, 0u, 0u, &out->norm_conv) ||
        tensor(bin, layer, "ple.norm_key.weight", Q4_TENSOR_BF16,
               1u, 8192u, 0u, 0u, &out->norm_key) ||
        tensor(bin, layer, "ple.norm_query.weight", Q4_TENSOR_BF16,
               1u, 8192u, 0u, 0u, &out->norm_query) ? -1 : 0;
}

int q4_bin_trunk_bind(const Q4Bin *bin, const Q4BinTextConfig *config,
                       Q4BinSourceBook *book) {
    Q4HyperSource final = {0};
    if (!bin || bin->fd < 0 || !config || !book ||
        config->layers != Q4_TEXT_LAYERS || config->ple_layer != 2u)
        return -1;
    for (unsigned layer = 0; layer < Q4_TEXT_LAYERS; layer++) {
        Q4TrunkLayerSource *dst = &book->trunk[layer];
        if (hyper(bin, layer, "attn_hyper_connection",
                  &dst->attention_hyper) ||
            hyper(bin, layer, "mlp_hyper_connection", &dst->mlp_hyper) ||
            shared(bin, layer, dst) ||
            (config->full_attention[layer] ?
                 attention(bin, layer, &dst->attention) :
                 delta(bin, layer, &dst->delta)) ||
            (layer == config->ple_layer - 1u && ple(bin, layer, &dst->ple)))
            return -1;
    }
    if (q4_bin_tensor(bin, "model.hyper_connection_mixer.hc_norm.weight",
                      &final.norm) ||
        final.norm.dtype != Q4_TENSOR_BF16 || final.norm.rank != 1u ||
        final.norm.shape[0] != 8192u ||
        q4_bin_affine_q4(bin,
            "model.hyper_connection_mixer.input_mix_weight_up",
            8192u, 256u, &final.mix_up) ||
        q4_bin_affine_q4(bin,
            "model.hyper_connection_mixer.input_mix_weight_down",
            256u, 8192u, &final.mix_down)) return -1;
    book->final_hyper = final;
    if (add_affine(&book->text_source_bytes, &book->embedding) ||
        add_affine(&book->text_source_bytes, &book->head) ||
        add_hyper(&book->text_source_bytes, &book->final_hyper)) return -1;
    for (unsigned layer = 0; layer < Q4_TEXT_LAYERS; layer++) {
        const Q4TrunkLayerSource *part = &book->trunk[layer];
        uint64_t *sum = &book->text_source_bytes;
        if (add_hyper(sum, &part->attention_hyper) ||
            add_hyper(sum, &part->mlp_hyper) ||
            add_tensor(sum, &part->router) ||
            add_affine(sum, &part->shared_expert_gate) ||
            add_affine(sum, &part->shared_gate) ||
            add_affine(sum, &part->shared_up) ||
            add_affine(sum, &part->shared_down) ||
            (config->full_attention[layer] ?
                add_attention(sum, &part->attention) :
                add_delta(sum, &part->delta)) ||
            (layer == config->ple_layer - 1u && add_ple(sum, &part->ple)))
            return -1;
    }
    return 0;
}
