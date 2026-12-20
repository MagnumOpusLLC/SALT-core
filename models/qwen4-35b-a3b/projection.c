#include "runtime.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"
#include "salt/simd.h"
#include <string.h>

int q4_parallel(Q4Engine *e, void (*task)(int, void *)) {
    memset(e->error, 0, sizeof e->error);
    if (salt_attn_pool_run_n(&e->pool, Q4_WORKERS, task, e)) return -1;
    for (int i = 0; i < Q4_WORKERS; i++) if (e->error[i]) return -1;
    return 0;
}

/* Never enter the thread-spawning matvec wrapper from a pool worker. */
int q4_multiply(const Q4Projection *p, int first, int end) {
    if (p->batch == 1) {
        salt_simd_q4_matvec(p->values, p->scales, p->biases, p->rows,
                            p->columns, p->x, p->y, first, end);
        return 0;
    }
#if defined(__aarch64__)
    /* Traverse wide inputs in cache-sized token strips. Each call owns
     * complete dots and writes directly into the original output rows. */
    if (p->columns >= Q4_H && p->batch > 16) {
        for (int t = 0; t < p->batch; t += 16) {
            int stop = t + 16 < p->batch ? t + 16 : p->batch;
            if (salt_q4_matvec_batch_tile(p->values, p->scales, p->biases,
                    p->rows, p->columns, p->batch, p->x, p->y,
                    t, stop, first, end)) return -1;
        }
        return 0;
    }
#endif
    return salt_q4_matvec_batch_rows(p->values, p->scales, p->biases,
        p->rows, p->columns, p->batch, p->x, p->y, first, end);
}

static void projection_worker(int tid, void *ctx) {
    Q4Engine *e = ctx;
    for (int i = 0; i < e->projection_count; i++) {
        const Q4Projection *p = &e->projection[i];
        int first = p->rows * tid / Q4_WORKERS;
        int end = p->rows * (tid + 1) / Q4_WORKERS;
        if (first != end && q4_multiply(p, first, end)) {
            e->error[tid] = -1;
            return;
        }
    }
}

static int bind_projection(Q4Projection *p, const Q4BinAffine *w, int batch,
                           const float *x, float *y) {
    int rows = (int)w->values.shape[0], cols = (int)w->values.shape[1] * 8;
    if (batch < 1 || batch > Q4_BATCH || rows < 1 || cols < 1 ||
        cols % 64 || cols > Q4_W ||
        (batch > 1 && rows > Q4_W && !(rows == Q4_VOCAB && batch <= Q4_SPEC_WIDTH)) ||
        !w->values.data || !w->scales.data || !w->biases.data) return -1;
    /* One row partition over the READY layer or the fixed output head. */
    *p = (Q4Projection){
        (const uint32_t *)(const void *)w->values.data,
        (const uint16_t *)(const void *)w->scales.data,
        (const uint16_t *)(const void *)w->biases.data, x, y, rows, cols, batch};
    return 0;
}

/* The final PREFILL mix also has one row; placement follows the phase. */
static int single_decode(const Q4Engine *e) {
    return !e->prefill_active && e->batch == 1;
}

static int project_one(Q4Engine *e, const Q4BinAffine *w, int batch,
                       const float *x, float *y, int cpu) {
    if (bind_projection(e->projection, w, batch, x, y)) return -1;
    e->projection_count = 1;
#if Q4_METAL
    if (!cpu && q4_use_metal(e)) return q4_metal_project(e, e->projection, 1);
#else
    (void)cpu;
#endif
    int rows = e->projection->rows;
    return rows < Q4_WORKERS ? q4_multiply(e->projection, 0, rows)
                             : q4_parallel(e, projection_worker);
}

int q4_project(Q4Engine *e, const Q4BinAffine *w, int batch,
               const float *x, float *y) {
    /* X1 DeltaNet output sits between CPU recurrence and CPU injection. */
    int cpu = single_decode(e) && batch == 1 &&
              (unsigned)e->layer < Q4_TEXT_LAYERS &&
              (w == &e->source.trunk[e->layer].shared_down ||
               w == &e->source.trunk[e->layer].delta.output);
    return project_one(e, w, batch, x, y, cpu);
}

/* A single fan-out from mixed, with each projection's original SIMD row
 * boundaries and destination stride. No weight or activation packing. */
int q4_project_mixed(Q4Engine *e, const Q4ProjectionTarget *targets, int count) {
    if (count < 1 || (size_t)count > sizeof e->projection / sizeof *e->projection)
        return -1;
    for (int i = 0; i < count; i++)
        if (bind_projection(e->projection + i, targets[i].weight, e->batch,
                            e->mixed, targets[i].output)) return -1;
    e->projection_count = count;
#if Q4_METAL
    /* Keep the shared expert on the same workers across CPU activation. */
    int shared = single_decode(e) && count == 3 &&
                 (unsigned)e->layer < Q4_TEXT_LAYERS &&
                 targets[0].weight == &e->source.trunk[e->layer].shared_gate &&
                 targets[1].weight == &e->source.trunk[e->layer].shared_up &&
                 targets[2].weight == &e->source.trunk[e->layer].shared_expert_gate;
    if (!shared && q4_use_metal(e)) return q4_metal_project(e, e->projection, count);
#endif
    return q4_parallel(e, projection_worker);
}

/* Each worker produces the same hidden slice of all four streams, then
 * consumes only its own rows in canonical stream order. */
static void mix_worker(int tid, void *ctx) {
    Q4Engine *e = ctx;
    const Q4Projection *p = e->projection;
    int first = Q4_H * tid / Q4_WORKERS, end = Q4_H * (tid + 1) / Q4_WORKERS;
#if Q4_METAL
    int device = !single_decode(e) && q4_use_metal(e);
#else
    int device = 0;
#endif
    for (int base = 0; !device && base < Q4_W; base += Q4_H) {
        if (q4_multiply(p, base + first, base + end)) {
            e->error[tid] = -1;
            return;
        }
    }
    for (int i = 0; i < p->batch; i++)
        q4_mix_finish(&e->config, e->normalized + i * Q4_W,
                      e->down + i * e->mix_stride, e->up + i * Q4_W,
                      e->mixed + i * Q4_H,
                      tid || e->mix_stride == 256 ? NULL : e->inject + i * 4,
                      first, end);
}

int q4_mix(Q4Engine *e, const Q4HyperSource *w, const float *x, int final) {
    int n = final && e->prefill_active ? 1 : e->batch, stride = final ? 256 : 260;
    if (q4_hyper_read_norm(&e->bin, w, &e->norm)) return -1;
    for (int i = 0; i < n; i++)
        if (q4_hyper_normalize(&e->config, &e->norm, x + i * Q4_W, Q4_W,
                               e->normalized + i * Q4_W, Q4_W)) return -1;
    if (project_one(e, &w->mix_down, n, e->normalized, e->down, single_decode(e)))
        return -1;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 256; j++) {
            float a = e->down[i * stride + j] / (float)e->config.hc_count;
            e->activated[i * 256 + j] = a / (1.0f + salt_expf(-a));
        }
    if (bind_projection(e->projection, &w->mix_up, n, e->activated, e->up) ||
        e->projection->rows != Q4_W) return -1;
    e->mix_stride = stride;
#if Q4_METAL
    if (!single_decode(e) && q4_use_metal(e) &&
        q4_metal_project(e, e->projection, 1)) return -1;
#endif
    return q4_parallel(e, mix_worker);
}

int q4_inject(Q4Engine *e, const float *x, float *y) {
    for (int i = 0; i < e->batch; i++)
        if (q4_hyper_inject(&e->config, x + i * Q4_W, Q4_W,
                            e->branch + i * Q4_H, Q4_H, e->inject + 4 * i,
                            4, y + i * Q4_W, Q4_W)) return -1;
    return 0;
}

int q4_augment(Q4Engine *e) {
    const Q4PleBlockSource *w = &e->source.trunk[e->layer].ple;
    Q4PleConvView view;
    size_t bytes = e->state_plan.total_bytes;
    if (q4_state_ple_history_view(&e->state_plan, e->state, bytes,
                                  e->hashes, &view)) return -1;
    /* The fourth input already depends on the first via dilation three.
     * Advance a private ring only; publication consumes the individual updates. */
    if (!e->prefill_active && e->batch > 1) {
        memcpy(e->draft_history.row, view.row, sizeof e->draft_history.row);
        view.row = (const float (*)[Q4_W])e->draft_history.row;
    }
    for (int i = 0; i < e->batch; i++) {
        e->hashes[i + 1] = e->hashes[i];
        if (q4_ple_decode_token(&e->bin, &e->source, &e->hash, e->hashes + i + 1,
                e->tokens[i], e->ple_rows, e->mixed + i * Q4_H, Q4_H)) return -1;
    }
    const Q4ProjectionTarget inputs[] = {{&w->key, e->up}, {&w->value, e->branch}};
    if (q4_project_mixed(e, inputs, 2)) return -1;
    for (int i = 0; i < e->batch; i++) {
        const float *x = e->states + (q4_tile_offset(e) + i) * Q4_W;
        float *out = e->augmented + i * Q4_W;
        Q4PleLayerSeat *p = &e->row[e->prefill_active ? 0 : i].ple;
        p->ready = 0;
        p->parent_hash = e->hashes[i];
        if ((e->prefill_active && q4_state_ple_history_view(&e->state_plan, e->state,
                bytes, &p->parent_hash, &view)) ||
            p->parent_hash.previous != e->hashes[i].previous ||
            p->parent_hash.before_previous != e->hashes[i].before_previous ||
            q4_ple_gate_token(&e->bin, &e->config, &e->source, e->up + i * Q4_W,
                Q4_W, x, Q4_W, e->branch + i * Q4_H, Q4_H, &p->gate,
                p->gated, Q4_W) ||
            q4_ple_conv_step_view(&e->bin, &e->config, &e->source, p->gated,
                Q4_W, &view, &p->conv, &p->update, out, Q4_W)) return -1;
        for (int j = 0; j < Q4_W; j++) out[j] = x[j] + out[j];
        p->next_hash = e->hashes[i + 1];
        p->ready = 1;
        if (!e->prefill_active && i + 1 < e->batch) {
            memcpy(e->draft_history.row[view.head], p->update.normalized,
                   sizeof p->update.normalized);
            view.head = (view.head + 1u) % Q4_PLE_CONV_HISTORY;
            view.step++;
        }
        if (e->prefill_active && q4_state_ple_row_write(&e->state_plan,
                e->state, bytes, &p->parent_hash, &p->next_hash, &p->update))
            return -1;
    }
    return 0;
}
