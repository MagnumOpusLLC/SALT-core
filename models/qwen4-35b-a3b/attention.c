#include "runtime.h"
#include "salt/bitmath.h"
#include <string.h>

#if Q4_CONTEXT_LIMIT > 2048
#include <math.h>
#include "qsa.inc"
#endif

/* One worker owns the entire ordered score and value reduction for a head. */
static void heads(int tid, void *ctx) {
    Q4Engine *e = ctx;
    Q4AttentionWork *a = &e->work.attn;
    float *scores = a->scores[tid];
    for (int job = tid; job < e->batch * 16; job += Q4_WORKERS) {
        int t = job / 16, h = job % 16, group = (h / 8) * 256;
        uint32_t count = q4_row_position(e) + (uint32_t)t + 1;
        const uint16_t *selected = NULL;
#if Q4_CONTEXT_LIMIT > 2048
        if (count / 4 > 512) {
            selected = a->selected[t];
            count = 2048 + count % 4;
        }
#endif
        const Q4AttentionFirstSeat *current = &a->row[t];
        const float *q = current->normalized.q + h * 256;
        float *y = e->gated + t * 4096 + h * 256;
        float maximum = 0.0f, denominator = 0.0f;
        for (uint32_t j = 0; j < count; j++) {
            uint32_t r = selected ? selected[j] : j;
            const float *key = (r < q4_row_position(e) ? a->keys + r * 512 :
                                a->row[r - q4_row_position(e)].normalized.k) + group;
            float score = 0.0f;
            for (int i = 0; i < 256; i++) {
                float term = q[i] * key[i];
                score += term;
            }
            scores[j] = score * (1.0f / salt_sqrtf(256.0f));
            if (!j || scores[j] > maximum) maximum = scores[j];
        }
        for (uint32_t r = 0; r < count; r++) {
            scores[r] = salt_expf(scores[r] - maximum);
            denominator += scores[r];
        }
        if (!(denominator > 0.0f)) { e->error[tid] = -1; return; }
        for (int i = 0; i < 256; i++) y[i] = 0.0f;
        for (uint32_t j = 0; j < count; j++) {
            uint32_t r = selected ? selected[j] : j;
            const float *value = (r < q4_row_position(e) ? a->values + r * 512 :
                                  a->row[r - q4_row_position(e)].projected.v) + group;
            float probability = scores[j] / denominator;
            for (int i = 0; i < 256; i++) {
                float product = probability * value[i];
                y[i] += product;
            }
        }
        for (int i = 0; i < 256; i++) {
            float gate = current->normalized.gate[h * 256 + i];
            float sigmoid = 1.0f / (1.0f + salt_expf(-gate));
            y[i] *= sigmoid;
        }
    }
}

int q4_attention(Q4Engine *e) {
    const Q4AttentionSource *w = &e->source.trunk[e->layer].attention;
    Q4AttentionWork *a = &e->work.attn;

    const Q4ProjectionTarget inputs[] = {
        {&w->q, a->q}, {&w->k, a->k}, {&w->v, a->v}, {&w->index_qk, a->index}
    };
    const float *index;
    size_t bytes = e->state_plan.total_bytes;
    if (e->batch < 1 || e->batch > Q4_BATCH || q4_row_position(e) > (uint32_t)(Q4_CONTEXT - e->batch) ||
        q4_attention_norm_load(&e->bin, w, &a->weights) ||
        q4_project_mixed(e, inputs, 4)) return -1;
    for (int i = 0; i < e->batch; i++) {
        Q4AttentionFirstSeat *r = &a->row[i];
        Q4AttentionFirstResult *next = &e->row[e->prefill_active ? 0 : i].full[e->layer / 4];
        memcpy(r->projected.q_gate, a->q + i * Q4_W, sizeof r->projected.q_gate);
        memcpy(r->projected.k, a->k + i * 512, sizeof r->projected.k);
        memcpy(r->projected.v, a->v + i * 512, sizeof r->projected.v);
        if (q4_attention_split_norm(&e->config, &a->weights,
                &r->projected, &r->normalized) ||
            q4_attention_rope_apply(&e->config, q4_row_position(e) + i, &r->normalized))
            return -1;
        memcpy(next->key, r->normalized.k, sizeof next->key);
        memcpy(next->value, r->projected.v, sizeof next->value);
        memcpy(next->index_key, a->index + i * 640 + 512, sizeof next->index_key);
        if (e->prefill_active && q4_state_full_row_write(&e->state_plan, e->state,
                bytes, e->layer, q4_row_position(e) + i, next)) return -1;
    }
    if (q4_state_full_history_view(&e->state_plan, e->state, bytes, e->layer,
            q4_row_position(e) + (e->prefill_active ? e->batch : 0), &a->keys,
            &a->values, &index)) return -1;
#if Q4_CONTEXT_LIMIT > 2048
    if (index_prepare(e, w, index)) return -1;
#endif
    if (q4_parallel(e, heads)) return -1;
    return q4_project(e, &w->output, e->batch, e->gated, e->branch);
}
