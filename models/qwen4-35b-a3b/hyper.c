#include "hyper.h"

#include "salt/bitmath.h"

#include <stdint.h>
#include <string.h>

int q4_hyper_expand(const Q4BinTextConfig *config,
                    const float *embedding, size_t embedding_floats,
                    float *hyper, size_t hyper_floats) {
    size_t count, bytes;
    uintptr_t src, dst;
    if (!config || !embedding || !hyper ||
        config->hidden != 2048u || config->hc_count != 4u ||
        embedding_floats < config->hidden ||
        hyper_floats < (size_t)config->hidden * config->hc_count)
        return -1;
    count = (size_t)config->hidden;
    bytes = count * sizeof(float);
    src = (uintptr_t)embedding;
    dst = (uintptr_t)hyper;
    /* A bounded input row may not be aliased by the larger output seat. */
    if (src > UINTPTR_MAX - bytes ||
        dst > UINTPTR_MAX - bytes * config->hc_count ||
        (src < dst + bytes * config->hc_count && dst < src + bytes))
        return -1;
    for (uint32_t stream = 0; stream < config->hc_count; stream++)
        memcpy(hyper + stream * count, embedding, bytes);
    return 0;
}

int q4_hyper_read_norm(const Q4Bin *bin, const Q4HyperSource *source,
                       Q4HyperNormSeat *seat) {
    if (!bin || !source || !seat) return -1;
    return q4_bin_read_bf16_vector(bin, &source->norm, Q4_HYPER_WIDTH,
                                    seat->weights, sizeof(seat->weights));
}

int q4_hyper_normalize(const Q4BinTextConfig *config,
                       const Q4HyperNormSeat *seat,
                       const float *hyper, size_t hyper_floats,
                       float *normalized, size_t normalized_floats) {
    const size_t width = Q4_HYPER_WIDTH * sizeof(float);
    uintptr_t src, dst, weight;
    if (!config || !seat || !hyper || !normalized ||
        config->hidden != 2048u || config->hc_count != 4u ||
        config->rms_norm_eps != 1e-6f ||
        hyper_floats < Q4_HYPER_WIDTH ||
        normalized_floats < Q4_HYPER_WIDTH)
        return -1;
    src = (uintptr_t)hyper;
    dst = (uintptr_t)normalized;
    weight = (uintptr_t)seat;
    if (src > UINTPTR_MAX - width || dst > UINTPTR_MAX - width ||
        weight > UINTPTR_MAX - sizeof(*seat) ||
        (src < dst + width && dst < src + width) ||
        (weight < dst + width && dst < weight + sizeof(*seat)))
        return -1;
    for (uint32_t stream = 0; stream < config->hc_count; stream++) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < config->hidden; i++) {
            float v = hyper[stream * config->hidden + i];
            float square = v * v;
            sum += square;
        }
        float mean = sum / (float)config->hidden;
        float inverse = salt_rsqrtf(mean + config->rms_norm_eps);
        for (uint32_t i = 0; i < config->hidden; i++) {
            uint32_t j = stream * config->hidden + i;
            uint32_t raw = ((uint32_t)seat->weights[2u * j] |
                           ((uint32_t)seat->weights[2u * j + 1u] << 8u)) << 16u;
            float gain;
            memcpy(&gain, &raw, sizeof(gain));
            float scaled = hyper[j] * inverse;
            normalized[j] = scaled * gain;
        }
    }
    return 0;
}

static int overlaps(const void *left, size_t left_bytes,
                    const void *right, size_t right_bytes) {
    uintptr_t a = (uintptr_t)left, b = (uintptr_t)right;
    if (a > UINTPTR_MAX - left_bytes || b > UINTPTR_MAX - right_bytes)
        return 1;
    return a < b + right_bytes && b < a + left_bytes;
}

void q4_mix_finish(const Q4BinTextConfig *config, const float *normalized,
                   const float *down, const float *up, float *mixed, float *inject,
                   uint32_t first, uint32_t end) {
    for (uint32_t i = first; i < end; i++) {
        float sum = 0.0f;
        for (uint32_t stream = 0; stream < config->hc_count; stream++) {
            uint32_t j = stream * config->hidden + i;
            float gate = 1.0f / (1.0f + salt_expf(-up[j]));
            float term = gate * normalized[j];
            sum += term;
        }
        mixed[i] = sum / (float)config->hc_count;
    }
    if (inject) {
        for (uint32_t stream = 0; stream < config->hc_count; stream++) {
            float x = down[Q4_HYPER_LOWRANK + stream] /
                      (float)config->hc_count;
            float gate = 1.0f / (1.0f + salt_expf(-x));
            inject[stream] = 2.0f * gate;
        }
    }
}

int q4_hyper_inject(const Q4BinTextConfig *config,
                    const float *hyper, size_t hyper_floats,
                    const float *branch, size_t branch_floats,
                    const float *inject, size_t inject_floats,
                    float *next, size_t next_floats) {
    const void *seats[] = {hyper, branch, inject, next};
    const size_t sizes[] = {Q4_HYPER_WIDTH * sizeof(float),
                            2048u * sizeof(float),
                            Q4_HYPER_INJECT * sizeof(float),
                            Q4_HYPER_WIDTH * sizeof(float)};
    if (!config || !hyper || !branch || !inject || !next ||
        config->hidden != 2048u || config->hc_count != Q4_HYPER_INJECT ||
        hyper_floats < Q4_HYPER_WIDTH || branch_floats < config->hidden ||
        inject_floats < config->hc_count || next_floats < Q4_HYPER_WIDTH)
        return -1;
    for (size_t a = 0; a < sizeof seats / sizeof seats[0]; a++)
        for (size_t b = a + 1u; b < sizeof seats / sizeof seats[0]; b++)
            if (overlaps(seats[a], sizes[a], seats[b], sizes[b])) return -1;
    for (uint32_t stream = 0; stream < config->hc_count; stream++)
        for (uint32_t i = 0; i < config->hidden; i++) {
            uint32_t j = stream * config->hidden + i;
            float product = branch[i] * inject[stream];
            next[j] = hyper[j] + product;
        }
    return 0;
}
