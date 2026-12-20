#include "attention_norm.h"
#include "salt/bitmath.h"

#include <stdint.h>
#include <string.h>

static int disjoint(const void *a, size_t a_bytes,
                    const void *b, size_t b_bytes) {
    uintptr_t left = (uintptr_t)a, right = (uintptr_t)b;
    if (left > UINTPTR_MAX - a_bytes || right > UINTPTR_MAX - b_bytes)
        return 0;
    return left + a_bytes <= right || right + b_bytes <= left;
}

static float bf16(const unsigned char *raw) {
    uint32_t bits = ((uint32_t)raw[0] | (uint32_t)raw[1] << 8u) << 16u;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

int q4_attention_norm_load(const Q4Bin *bin, const Q4AttentionSource *source,
                           Q4AttentionNormSeat *seat) {
    if (!seat) return -1;
    seat->ready = 0u;
    if (!bin || !source ||
        q4_bin_read_bf16_vector(bin, &source->q_norm, 256u,
                                seat->q_weight, sizeof seat->q_weight) ||
        q4_bin_read_bf16_vector(bin, &source->k_norm, 256u,
                                seat->k_weight, sizeof seat->k_weight)) return -1;
    seat->ready = 1u;
    return 0;
}

int q4_attention_split_norm(const Q4BinTextConfig *config,
                            const Q4AttentionNormSeat *seat,
                            const Q4AttentionInputSeat *input,
                            Q4AttentionNormOutput *output) {
    if (!config || !seat || !input || !output || !seat->ready ||
        config->hidden != 2048u || config->attention_heads != 16u ||
        config->kv_heads != 2u || config->head_dim != 256u ||
        config->rms_norm_eps != 1e-6f ||
        !disjoint(input, sizeof *input, output, sizeof *output) ||
        !disjoint(seat, sizeof *seat, output, sizeof *output)) return -1;
    /* Q4 q_proj groups 256 Q values then 256 gate values per head.
     * Keep the model's per-head input order and Salt's fixed-order math. */
    for (uint32_t head = 0; head < 16u; head++) {
        const float *q = input->q_gate + 512u * head;
        float sum = 0.0f;
        for (uint32_t j = 0; j < 256u; j++) {
            float square = q[j] * q[j];
            sum += square;
        }
        float inverse = salt_rsqrtf(sum / 256.0f + config->rms_norm_eps);
        for (uint32_t j = 0; j < 256u; j++) {
            float scaled = q[j] * inverse;
            output->q[256u * head + j] =
                scaled * bf16(seat->q_weight + 2u * j);
            output->gate[256u * head + j] = q[256u + j];
        }
    }
    for (uint32_t head = 0; head < 2u; head++) {
        const float *k = input->k + 256u * head;
        float sum = 0.0f;
        for (uint32_t j = 0; j < 256u; j++) {
            float square = k[j] * k[j];
            sum += square;
        }
        float inverse = salt_rsqrtf(sum / 256.0f + config->rms_norm_eps);
        for (uint32_t j = 0; j < 256u; j++) {
            float scaled = k[j] * inverse;
            output->k[256u * head + j] =
                scaled * bf16(seat->k_weight + 2u * j);
        }
    }
    return 0;
}

int q4_attention_rope_apply(const Q4BinTextConfig *config,
                            uint32_t position, Q4AttentionNormOutput *output) {
    if (!config || !output || config->attention_heads != 16u ||
        config->kv_heads != 2u || config->head_dim != 256u ||
        config->rotary_dim != 64u || config->rope_theta != 10000000.0f ||
        position >= config->max_position || config->max_position != 1048576u)
        return -1;
    /* MLX's partial rotation uses split halves of the first 64 dimensions.
     * Every pair has its own fixed-index frequency; the other 192 dimensions
     * and the output gate remain untouched. Salt owns the transcendental math. */
    for (uint32_t pair = 0; pair < 32u; pair++) {
        float exponent = -(float)(2u * pair) / (float)config->rotary_dim;
        float frequency = salt_powf(config->rope_theta, exponent);
        float angle = (float)position * frequency;
        float cosine = salt_cosf(angle), sine = salt_sinf(angle);
        for (uint32_t head = 0; head < config->attention_heads; head++) {
            float *q = output->q + head * config->head_dim;
            float first = q[pair], second = q[pair + 32u];
            float a = first * cosine, b = second * sine;
            q[pair] = a - b;
            a = second * cosine; b = first * sine;
            q[pair + 32u] = a + b;
        }
        for (uint32_t head = 0; head < config->kv_heads; head++) {
            float *k = output->k + head * config->head_dim;
            float first = k[pair], second = k[pair + 32u];
            float a = first * cosine, b = second * sine;
            k[pair] = a - b;
            a = second * cosine; b = first * sine;
            k[pair + 32u] = a + b;
        }
    }
    return 0;
}
