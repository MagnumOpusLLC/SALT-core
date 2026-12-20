#include "runtime.h"
#include "salt/bitmath.h"
#include <string.h>

static float bf16(const unsigned char *raw) {
    uint32_t bits = ((uint32_t)raw[0] | ((uint32_t)raw[1] << 8u)) << 16u;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static float softplus(float x) {
    if (x > 0.0f) return x + salt_log1pf(salt_expf(-x));
    return salt_log1pf(salt_expf(x));
}

/* Negative rows precede the batch. The projected batch and the committed
 * history both remain immutable until every head has finished. */
static const float *raw_row(const Q4DeltaWork *d, int row) {
    return row < 0 ? d->history->row[row + (int)Q4_DELTA_CONV_HISTORY]
                   : d->qkv + row * Q4_W;
}

static void convolve(const Q4DeltaWork *d, int row, unsigned first,
                     unsigned width, float *out) {
    const float *taps[Q4_DELTA_CONV_TAPS];
    for (unsigned tap = 0; tap < Q4_DELTA_CONV_TAPS; tap++)
        taps[tap] = raw_row(d, row + (int)tap - (int)Q4_DELTA_CONV_HISTORY) + first;
    for (unsigned j = 0; j < width; j++) {
        float sum = 0.0f;
        for (uint32_t tap = 0u; tap < Q4_DELTA_CONV_TAPS; tap++) {
            const float w = bf16(d->weights.raw +
                ((first + j) * Q4_DELTA_CONV_TAPS + tap) * 2u);
            float product = taps[tap][j] * w;
            sum += product;
        }
        out[j] = sum / (1.0f + salt_expf(-sum));
    }
}

/* One Q/K head and both value heads that consume it have the same owner.
 * Reuse that slice of the prepared row only after both updates. */
static void prepare(Q4DeltaWork *d, const Q4BinTextConfig *config, int row,
                    unsigned key) {
    const Q4DeltaGateSeat *parameters = &d->parameters;
    Q4DeltaPreparedSeat *prepared = &d->prepared;
    unsigned offset = key * Q4_DELTA_HEAD_WIDTH;
    for (unsigned which = 0; which < 2; which++) {
        float *out = (which ? prepared->k : prepared->q) + offset;
        convolve(d, row, which * Q4_DELTA_KEY_WIDTH + offset, Q4_DELTA_HEAD_WIDTH, out);
        float sum = 0.0f;
        for (uint32_t j = 0; j < Q4_DELTA_HEAD_WIDTH; j++) {
            float square = out[j] * out[j];
            sum += square;
        }
        float mean = sum / (float)Q4_DELTA_HEAD_WIDTH;
        float inv = salt_rsqrtf(mean + config->rms_norm_eps);
        float scale = which ? salt_rsqrtf((float)Q4_DELTA_HEAD_WIDTH) :
            1.0f / (float)Q4_DELTA_HEAD_WIDTH;
        for (uint32_t j = 0; j < Q4_DELTA_HEAD_WIDTH; j++) {
            float normalized = out[j] * inv;
            out[j] = scale * normalized;
        }
    }
    convolve(d, row, 2u * (Q4_DELTA_KEY_WIDTH + offset),
             2u * Q4_DELTA_HEAD_WIDTH, prepared->v + 2u * offset);
    for (unsigned h = 2 * key; h < 2 * key + 2; h++) {
        float a_log = bf16(parameters->a_log + 2u * h);
        float bias = bf16(parameters->dt_bias + 2u * h);
        float dt = d->a[row * 32 + h] + bias;
        float rate = salt_expf(a_log) * softplus(dt);
        prepared->decay[h] = salt_expf(-rate);
        prepared->beta[h] = 1.0f / (1.0f + salt_expf(-d->b[row * 32 + h]));
    }
}

/* The first update reads the parent directly. All stores are tentative;
 * subsequent time steps read their own preceding update. */
static void update_head(Q4Engine *e, float *delta, int t, unsigned h) {
    Q4DeltaWork *d = &e->work.delta;
    const Q4DeltaPreparedSeat *p = &d->prepared;
    const float *k = p->k + (h / 2) * 128;
    const float *q = p->q + (h / 2) * 128;
    int row = e->prefill_active ? 0 : t;
    float *s = d->matrix[row] + h * 128 * 128;
    const float *prior = (t ? d->matrix[e->prefill_active ? 0 : t - 1] :
                          d->parent_matrix) + h * 128 * 128;
    const float *v = p->v + h * 128;
    const float *z = d->z + t * 4096 + h * 128;
    float *y = e->gated + t * 4096 + h * 128;
    for (int j = 0; j < 128; j++) delta[j] = y[j] = 0.0f;
    for (int i = 0; i < 128; i++) {
        float *r = s + i * 128;
        for (int j = 0; j < 128; j++) {
            r[j] = prior[i * 128 + j] * p->decay[h];
            float product = r[j] * k[i];
            delta[j] += product;
        }
    }
    for (int j = 0; j < 128; j++) delta[j] = (v[j] - delta[j]) * p->beta[h];
    for (int i = 0; i < 128; i++) {
        float *r = s + i * 128;
        for (int j = 0; j < 128; j++) {
            float product = k[i] * delta[j];
            r[j] += product;
            float term = r[j] * q[i];
            y[j] += term;
        }
    }
    float sum = 0.0f;
    for (int j = 0; j < 128; j++) {
        float square = y[j] * y[j];
        sum += square;
    }
    float inv = salt_rsqrtf(sum / 128.0f + e->config.rms_norm_eps);
    for (int j = 0; j < 128; j++) {
        float normalized = (y[j] * inv) * bf16(d->norm + 2 * j);
        float gate = 1.0f / (1.0f + salt_expf(-z[j]));
        y[j] = gate * normalized;
    }
}

static void recurrent(int tid, void *ctx) {
    Q4Engine *e = ctx;
    Q4DeltaWork *d = &e->work.delta;
    float *delta = d->scratch[tid].delta;
    for (unsigned key = tid; key < e->config.linear_key_heads; key += Q4_WORKERS) {
        for (int t = 0; t < e->batch; t++) {
            prepare(d, &e->config, t, key);
            update_head(e, delta, t, 2 * key);
            update_head(e, delta, t, 2 * key + 1);
        }
    }
}

int q4_delta(Q4Engine *e) {
    const Q4DeltaSource *w = &e->source.trunk[e->layer].delta;
    Q4DeltaWork *d = &e->work.delta;
    const Q4ProjectionTarget inputs[] = {
        {&w->qkv, d->qkv}, {&w->z, d->z}, {&w->a, d->a}, {&w->b, d->b}
    };
    int index = e->layer - e->layer / 4;
    int rows = e->prefill_active ? 1 : e->batch;
    if (q4_state_linear_history_view(&e->state_plan, e->state,
            e->state_plan.total_bytes, e->layer, &d->parent_matrix, &d->history) ||
        q4_project_mixed(e, inputs, 4) ||
        q4_bin_read_tensor(&e->bin, &w->conv, d->weights.raw, sizeof d->weights.raw) ||
        q4_bin_read_tensor(&e->bin, &w->norm, d->norm, sizeof d->norm) ||
        q4_bin_read_tensor(&e->bin, &w->a_log, d->parameters.a_log,
                           sizeof d->parameters.a_log) ||
        q4_bin_read_tensor(&e->bin, &w->dt_bias, d->parameters.dt_bias,
                           sizeof d->parameters.dt_bias)) return -1;
    for (int t = 0; t < rows; t++) d->matrix[t] = e->row[t].linear[index].next_matrix;
    if (q4_parallel(e, recurrent) ||
        q4_project(e, &w->output, e->batch, e->gated, e->branch)) return -1;
    for (int t = 0; t < rows; t++) {
        Q4DeltaConvHistory *history = &e->row[t].linear[index].next_history;
        int end = e->prefill_active ? e->batch : t + 1;
        for (int i = 0; i < (int)Q4_DELTA_CONV_HISTORY; i++)
            memcpy(history->row[i], raw_row(d, end + i - (int)Q4_DELTA_CONV_HISTORY),
                   sizeof history->row[i]);
    }
    if (!e->prefill_active) return 0;
    Q4DeltaStepSeat *next = &e->row[0].linear[index];
    return q4_state_linear_write(&e->state_plan, e->state, e->state_plan.total_bytes,
                                 e->layer, next->next_matrix, &next->next_history);
}
