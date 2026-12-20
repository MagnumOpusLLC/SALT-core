#include "ple.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"

#include <stdint.h>
#include <string.h>

/* Integer semantics mirror Qwen4ExpTextNGramEmbedding: unsigned wrap is the
 * defined C99 representation of the reference's signed int64 bit products. */
static uint64_t splitmix64(uint64_t v) {
    v += UINT64_C(0x9e3779b97f4a7c15);
    v = (v ^ (v >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    v = (v ^ (v >> 27)) * UINT64_C(0x94d049bb133111eb);
    return v ^ (v >> 31);
}

static int is_prime(uint64_t value) {
    if (value < 2u || value % 2u == 0u) return value == 2u;
    for (uint64_t divisor = 3u; divisor <= value / divisor; divisor += 2u)
        if (value % divisor == 0u) return 0;
    return 1;
}

/* Python torch.remainder(int64, positive int64) is non-negative. Avoid the
 * implementation-defined unsigned-to-signed conversion of a high-bit word. */
static uint64_t signed_remainder(uint64_t word, uint64_t modulus) {
    if (!(word & (UINT64_C(1) << 63))) return word % modulus;
    return (modulus - ((~word + 1u) % modulus)) % modulus;
}

int q4_ple_hash_plan_init(const Q4BinTextConfig *config,
                          const Q4BinSourceBook *book, Q4PleHashPlan *out) {
    Q4PleHashPlan found = {0};
    uint64_t prime, half_bound;
    if (!config || !book || !out || config->ple_layer != 2u ||
        config->vocabulary != 248320u || config->eos_token != 248044u ||
        config->eos_token >= config->vocabulary || config->seed != 1234u ||
        config->ngram_size != 3u || config->heads_per_ngram != 8u ||
        config->ngram_vocab_base != 10000000u ||
        config->ple_embed_dim != 2048u) return -1;
    /* The one configured PLE layer has ple_layer_index=0. */
    half_bound = (INT64_MAX / (uint64_t)config->vocabulary) / 2u;
    if (!half_bound) return -1;
    for (unsigned i = 0; i < 3u; i++) {
        uint64_t value = config->seed +
            UINT64_C(0x9e3779b97f4a7c15) * (i + 1u);
        found.multiplier[i] = 2u * (splitmix64(value) % half_bound) + 1u;
    }
    prime = (uint64_t)config->ngram_vocab_base - 1u;
    for (unsigned i = 0; i < Q4_PLE_TABLES; i++) {
        const Q4BinAffine *table = &book->ple[i];
        do { prime++; } while (!is_prime(prime));
        if (table->values.rank != 2u || table->values.dtype != Q4_TENSOR_U32 ||
            table->values.shape[0] != prime || table->values.shape[1] != 16u ||
            table->scales.rank != 2u || table->biases.rank != 2u ||
            table->scales.shape[0] != prime ||
            table->biases.shape[0] != prime ||
            table->scales.shape[1] != 2u ||
            table->biases.shape[1] != 2u) return -1;
        found.table_rows[i] = prime;
    }
    found.vocabulary = config->vocabulary;
    found.eos_token = config->eos_token;
    *out = found;
    return 0;
}

void q4_ple_history_reset(const Q4PleHashPlan *plan, Q4PleHistory *history) {
    if (!plan || !history) return;
    history->previous = plan->eos_token;
    history->before_previous = plan->eos_token;
}

int q4_ple_hash_step(const Q4PleHashPlan *plan, Q4PleHistory *history,
                      uint32_t token, uint64_t rows[Q4_PLE_TABLES]) {
    uint64_t found[Q4_PLE_TABLES], bigram, trigram;
    if (!plan || !history || !rows || !plan->vocabulary ||
        token >= plan->vocabulary ||
        history->previous >= plan->vocabulary ||
        history->before_previous >= plan->vocabulary) return -1;
    for (unsigned i = 0; i < Q4_PLE_TABLES; i++)
        if (!plan->table_rows[i]) return -1;
    bigram = (uint64_t)token * plan->multiplier[0] ^
             (uint64_t)history->previous * plan->multiplier[1];
    trigram = bigram ^
              (uint64_t)history->before_previous * plan->multiplier[2];
    for (unsigned i = 0; i < Q4_PLE_TABLES; i++)
        found[i] = signed_remainder(i < 8u ? bigram : trigram,
                                    plan->table_rows[i]);
    memcpy(rows, found, sizeof found);
    if (token == plan->eos_token) {
        q4_ple_history_reset(plan, history);
    } else {
        history->before_previous = history->previous;
        history->previous = token;
    }
    return 0;
}

int q4_ple_decode_token(const Q4Bin *bin, const Q4BinSourceBook *book,
                         const Q4PleHashPlan *plan, Q4PleHistory *history,
                         uint32_t token, Q4PleRowSeat seats[Q4_PLE_TABLES],
                         float *embedding, size_t embedding_floats) {
    Q4PleHistory next;
    uint64_t rows[Q4_PLE_TABLES];
    if (!bin || !book || !plan || !history || !seats || !embedding ||
        embedding_floats < Q4_PLE_TABLES * 128u) return -1;
    next = *history;
    if (q4_ple_hash_step(plan, &next, token, rows) ||
        q4_bin_read_ple_rows(bin, book, rows, seats)) return -1;
    for (unsigned head = 0; head < Q4_PLE_TABLES; head++) {
        salt_q4_decode(seats[head].values, seats[head].scales,
                       seats[head].biases, 128, embedding + head * 128u);
    }
    *history = next;
    return 0;
}

static int separate(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    if (!a || !b || an > UINTPTR_MAX - x || bn > UINTPTR_MAX - y)
        return 0;
    return x + an <= y || y + bn <= x;
}

static float ple_bf16(const unsigned char *weight, size_t i) {
    uint32_t bits = ((uint32_t)weight[2u * i] |
                    ((uint32_t)weight[2u * i + 1u] << 8u)) << 16u;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static float ple_gain(const unsigned char *weight, size_t i) {
    return ple_bf16(weight, i);
}

int q4_ple_gate_token(const Q4Bin *bin, const Q4BinTextConfig *config,
                       const Q4BinSourceBook *book,
                       const float *key, size_t key_floats,
                       const float *query, size_t query_floats,
                       const float *value, size_t value_floats,
                       Q4PleGateSeat *seat,
                       float *gated, size_t gated_floats) {
    const Q4PleBlockSource *source;
    const size_t wide = Q4_PLE_HYPER_WIDTH * sizeof(float);
    const size_t narrow = Q4_PLE_WIDTH * sizeof(float);
    const void *parts[] = {key, query, value, seat, gated};
    const size_t lengths[] = {wide, wide, narrow, sizeof *seat, wide};
    if (!bin || !config || !book || !key || !query || !value ||
        !seat || !gated || config->ple_layer != 2u ||
        config->hidden != Q4_PLE_WIDTH || config->hc_count != Q4_PLE_STREAMS ||
        config->rms_norm_eps != 1e-6f ||
        key_floats < Q4_PLE_HYPER_WIDTH ||
        query_floats < Q4_PLE_HYPER_WIDTH ||
        value_floats < Q4_PLE_WIDTH ||
        gated_floats < Q4_PLE_HYPER_WIDTH) return -1;
    for (size_t i = 0; i < 5u; i++)
        for (size_t j = i + 1u; j < 5u; j++)
            if (!separate(parts[i], lengths[i], parts[j], lengths[j]))
                return -1;
    source = &book->trunk[config->ple_layer - 1u].ple;
    if (q4_bin_read_bf16_vector(bin, &source->norm_key,
                                 Q4_PLE_HYPER_WIDTH,
                                 seat->key_weight, sizeof seat->key_weight) ||
        q4_bin_read_bf16_vector(bin, &source->norm_query,
                                 Q4_PLE_HYPER_WIDTH,
                                 seat->query_weight, sizeof seat->query_weight))
        return -1;
    for (uint32_t stream = 0; stream < Q4_PLE_STREAMS; stream++) {
        const size_t base = (size_t)stream * Q4_PLE_WIDTH;
        float key_sum = 0.0f, query_sum = 0.0f, dot = 0.0f;
        for (uint32_t i = 0; i < Q4_PLE_WIDTH; i++) {
            float k = key[base + i], q = query[base + i];
            float k2 = k * k, q2 = q * q;
            key_sum += k2;
            query_sum += q2;
        }
        float key_inv = salt_rsqrtf(key_sum / (float)Q4_PLE_WIDTH +
                                    config->rms_norm_eps);
        float query_inv = salt_rsqrtf(query_sum / (float)Q4_PLE_WIDTH +
                                      config->rms_norm_eps);
        for (uint32_t i = 0; i < Q4_PLE_WIDTH; i++) {
            size_t j = base + i;
            float nk = key[j] * key_inv;
            float nq = query[j] * query_inv;
            nk *= ple_gain(seat->key_weight, j);
            nq *= ple_gain(seat->query_weight, j);
            float product = nk * nq;
            dot += product;
        }
        float gate = dot / salt_sqrtf((float)Q4_PLE_WIDTH);
        float mag = gate < 0.0f ? -gate : gate;
        if (mag < config->rms_norm_eps) mag = config->rms_norm_eps;
        float signed_root = gate < 0.0f ? -salt_sqrtf(mag) :
                            gate > 0.0f ? salt_sqrtf(mag) : 0.0f;
        float sigmoid = 1.0f / (1.0f + salt_expf(-signed_root));
        for (uint32_t i = 0; i < Q4_PLE_WIDTH; i++) {
            float scaled = sigmoid * value[i];
            gated[base + i] = scaled;
        }
    }
    return 0;
}

int q4_ple_conv_step_view(const Q4Bin *bin, const Q4BinTextConfig *config,
                          const Q4BinSourceBook *book,
                          const float *gated, size_t gated_floats,
                          const Q4PleConvView *history,
                          Q4PleConvSeat *seat, Q4PleConvUpdate *update,
                          float *output, size_t output_floats) {
    const Q4PleBlockSource *source;
    const Q4BinTensor *conv;
    const void *parts[] = {gated, history ? history->row : NULL,
                           history, seat, update, output};
    const size_t sizes[] = {Q4_PLE_HYPER_WIDTH * sizeof(float),
                            Q4_PLE_CONV_HISTORY * Q4_PLE_HYPER_WIDTH *
                                sizeof(float), sizeof *history,
                            sizeof *seat, sizeof *update,
                            Q4_PLE_HYPER_WIDTH * sizeof(float)};
    if (!bin || bin->fd < 0 || !config || !book || !gated || !history ||
        !history->row ||
        !seat || !update || !output ||
        config->ple_layer != 2u || config->hidden != Q4_PLE_WIDTH ||
        config->hc_count != Q4_PLE_STREAMS ||
        config->ple_conv_kernel != Q4_PLE_CONV_TAPS ||
        config->ngram_size != Q4_PLE_DILATION ||
        config->rms_norm_eps != 1e-6f ||
        history->head >= Q4_PLE_CONV_HISTORY || history->step == UINT64_MAX ||
        gated_floats < Q4_PLE_HYPER_WIDTH ||
        output_floats < Q4_PLE_HYPER_WIDTH) return -1;
    for (size_t i = 0u; i < 6u; i++)
        for (size_t j = i + 1u; j < 6u; j++)
            if (!separate(parts[i], sizes[i], parts[j], sizes[j])) return -1;
    source = &book->trunk[config->ple_layer - 1u].ple;
    conv = &source->conv;
    if (conv->dtype != Q4_TENSOR_BF16 || conv->rank != 3u ||
        conv->shape[0] != Q4_PLE_HYPER_WIDTH ||
        conv->shape[1] != Q4_PLE_CONV_TAPS || conv->shape[2] != 1u ||
        conv->bytes != sizeof seat->conv ||
        conv->offset < 4096u || conv->offset > bin->payload_end ||
        conv->bytes > bin->payload_end - conv->offset ||
        conv->offset > INT64_MAX - conv->bytes ||
        q4_bin_read_bf16_vector(bin, &source->norm_conv,
                                 Q4_PLE_HYPER_WIDTH,
                                 seat->norm, sizeof seat->norm)) return -1;
    if (q4_bin_read_tensor(bin, conv, seat->conv, sizeof seat->conv)) return -1;
    for (uint32_t stream = 0u; stream < Q4_PLE_STREAMS; stream++) {
        size_t base = (size_t)stream * Q4_PLE_WIDTH;
        float sum = 0.0f;
        for (uint32_t i = 0u; i < Q4_PLE_WIDTH; i++) {
            float v = gated[base + i];
            float square = v * v;
            sum += square;
        }
        float inverse = salt_rsqrtf(sum / (float)Q4_PLE_WIDTH +
                                    config->rms_norm_eps);
        for (uint32_t i = 0u; i < Q4_PLE_WIDTH; i++) {
            size_t j = base + i;
            float normed = gated[j] * inverse;
            update->normalized[j] = normed * ple_gain(seat->norm, j);
        }
    }
    /* Kernel-4 depthwise cross-correlation, dilation 3. Process the four
     * chronological products in their original order without FMA. */
    for (uint32_t channel = 0u; channel < Q4_PLE_HYPER_WIDTH; channel++) {
        float sum = 0.0f;
        for (uint32_t tap = 0u; tap < Q4_PLE_CONV_TAPS; tap++) {
            float x = tap < Q4_PLE_CONV_TAPS - 1u ?
                history->row[(history->head + tap * Q4_PLE_DILATION) %
                             Q4_PLE_CONV_HISTORY][channel] :
                update->normalized[channel];
            float w = ple_bf16(seat->conv,
                                (size_t)channel * Q4_PLE_CONV_TAPS + tap);
            float product = x * w;
            sum += product;
        }
        float activated = sum / (1.0f + salt_expf(-sum));
        output[channel] = gated[channel] + activated;
    }
    update->head = history->head;
    update->step = history->step;
    return 0;
}
