#include "glimmer.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"
#include "salt/manifest.h"
#include "salt/sampling.h"
#include "salt/simd.h"
#include <string.h>

#if !defined(GL_RESIDENT) && !defined(GL_METAL_EMBED_KEEP)
/* Embedding uses a fixed row outside all banks during initial fill. */
static int load(const Matrix *m, int first, int count, unsigned char *dst) {
    size_t offset = (size_t)first * m->cols, n = (size_t)count * m->cols;
    return gl_read(m->values, offset / 2, dst, n / 2) ||
           gl_read(m->scales, GL_META(offset), dst + n / 2, GL_META(n)) ||
           gl_read(m->biases, GL_META(offset), dst + n / 2 + GL_META(n), GL_META(n));
}
#endif

#if !defined(GL_RESIDENT) || defined(GL_INT4)
static void project_rows(int worker, void *opaque) {
    Glimmer *g = opaque;
    const Matrix *m = g->matrix;
    int c = m->cols, r = m->rows;
    int lo = r * worker / g->workers, hi = r * (worker + 1) / g->workers;

#ifndef GL_RESIDENT
#ifdef GL_METAL_WALK
    if (!g->drafting && m == &g->head && !g->retained_head) {
#else
    if (g->drafting ? m != &g->head : (m == &g->head && !g->retained_head)) {
#endif
        /* Compact profile only: all projection consumers have retired. */
        size_t elements = (size_t)r * c;
        unsigned char *base = g->bank;
        size_t offset = (size_t)lo * c, n = (size_t)(hi - lo) * c;
#ifdef GL_INT4
        if (!m->s) {
            if (gl_read(m->values, 2*offset, base + 2*offset, 2*n)) {
                g->errors[worker] = 1;
                return;
            }
        } else
#endif
        if (gl_read(m->values, offset / 2, base + offset / 2, n / 2) ||
            gl_read(m->scales, GL_META(offset), base + elements / 2 + GL_META(offset), GL_META(n)) ||
            gl_read(m->biases, GL_META(offset), base + elements / 2 + GL_META(elements) + GL_META(offset), GL_META(n))) {
            g->errors[worker] = 1;
            return;
        }
    }
#endif
#ifdef GL_INT4
    if (g->drafting) {
        if (m->s) {
#if defined(GL_METAL) || defined(GL_CUDA)
            return; /* only fill the bank here; device owns the projection */
#else
            salt_packed_a16_rows(SALT_TENSOR_ENCODING_FRACTIONAL_Q4, m->v, m->s, m->b,
                NULL, g->x, r, c, g->rows, lo, hi, g->y);
#endif
        } else {
            for (int t = 0; t < g->rows; t++) {
                float *dst = g->y + t*r + lo;
                salt_bf16_matvec((const uint16_t *)m->v + lo*c, hi-lo, c, g->x+t*c, NULL, dst);
                for (int j = 0; j < hi-lo; j++) dst[j] = salt_b16_round(dst[j]);
            }
        }
    }
#if !defined(GL_METAL) && !defined(GL_CUDA)
    else salt_fractional_i8_rows((const uint8_t *)m->v, m->s, m->b, g->codes, g->sums,
                                 g->scales, r, c, g->rows, lo, hi, g->y);
#endif
#elif !defined(GL_METAL) && !defined(GL_CUDA)
    const uint32_t *v = m->v;
    const uint16_t *s = m->s, *b = m->b;
    if (g->rows == 1) {
        salt_simd_q4_matvec(v, s, b, r, c, g->x, g->y, lo, hi);
        return;
    }
#if defined(__aarch64__)
    /* Cache-sized token strips within this worker's fixed output rows.
     * The weight slice above is read once for the entire PREFILL batch. */
    const int tile = c == H ? 16 : 8;
    if (g->rows > tile) {
        for (int t = 0; t < g->rows; t += tile) {
            int end = t + tile < g->rows ? t + tile : g->rows;
            if (salt_q4_matvec_batch_tile(v, s, b, r, c, g->rows,
                    g->x, g->y, t, end, lo, hi)) {
                g->errors[worker] = 1;
                return;
            }
        }
        return;
    }
#endif
    g->errors[worker] = salt_q4_matvec_batch_rows(v, s, b, r, c, g->rows,
                                                   g->x, g->y, lo, hi);
#endif
}
#endif

static int parallel(Glimmer *g, void (*fn)(int, void *)) {
    memset(g->errors, 0, sizeof g->errors);
    if (salt_attn_pool_run_n(&g->pool, g->workers, fn, g)) return -1;
    for (int i = 0; i < g->workers; i++) if (g->errors[i]) return -1;
    return 0;
}

#if defined(GL_METAL) || defined(GL_CUDA)
static int offset(const void *base, size_t size, const void *p, size_t n,
                  size_t alignment, uint32_t *out) {
    uintptr_t at = (uintptr_t)p - (uintptr_t)base;
    if (at > size || n > size - at || at > UINT32_MAX || at % alignment) return -1;
    *out = (uint32_t)at;
    return 0;
}

int gl_projection(const Glimmer *g, const Matrix *m, const float *x, float *y,
                  int batch, int stream, GlProjection *d) {
    if (batch < 1 || batch > MAX_BATCH || m->cols <= 0 || m->cols % GL_GROUP ||
        m->cols > (stream ? DF_INPUT : F) || m->rows <= 0 || m->rows > VOCAB) return -1;
    size_t n = (size_t)m->rows * m->cols;
#ifdef GL_INT4
    d->base = 0;
    d->sums = (uint32_t)offsetof(Glimmer, sums);
    d->steps = (uint32_t)offsetof(Glimmer, scales);
#endif
    const void *base = g->bank;
    size_t bytes = g->bank_bytes;
#ifdef GL_RESIDENT
    /* Each matrix fits the Q4 descriptor. The arena as a whole does not. */
    size_t at = (uintptr_t)m->v - (uintptr_t)base;
    if (at > bytes || GL_PACKED(n) > bytes - at) return -1;
#ifdef GL_INT4
    d->base = at;
#endif
    base = m->v;
    bytes = GL_PACKED(n);
#elif defined(GL_METAL_FILE_KEEP)
    if (m->file[0]) {
        if (stream || !m->file[1] || !m->file[2] ||
            offset(m->file[0]->address, m->file[0]->length, m->v, n/2, 4, &d->values) ||
            offset(m->file[1]->address, m->file[1]->length, m->s, GL_META(n), 2, &d->scales) ||
            offset(m->file[2]->address, m->file[2]->length, m->b, GL_META(n), 2, &d->biases)) return -1;
    } else if (m->file[1] || m->file[2]) return -1;
#elif defined(GL_METAL_TARGET_KEEP)
    /* Fixed target plans are sorted by source, so scales can precede codes.
     * Rebase all three component offsets on the fixed region, not m->v. */
    if (bytes >= GL_TARGET_KEEP_BYTES &&
        (uintptr_t)m->v - (uintptr_t)base >= bytes - GL_TARGET_KEEP_BYTES) {
        d->base = bytes - GL_TARGET_KEEP_BYTES;
#ifdef GL_METAL_SPREAD30
        /* One 64-bit layer base, three offsets bounded to that layer.
         * Metadata can be on either side of the packed values. */
        size_t rel = (uintptr_t)m->v - (uintptr_t)base - d->base;
        if (rel >= GL_TARGET_KEEP_BYTES) return -1;
        d->base += rel / LAYER_BYTES * LAYER_BYTES;
        bytes = LAYER_BYTES;
#else
        bytes = GL_TARGET_KEEP_BYTES;
#endif
        base = g->bank + d->base;
    }
#else
#ifdef GL_CUDA_GRAPH
    if (m->view) {
        if (!m->view->mapped || !g->rotation.map_window || stream) return -1;
        base = m->view->mapped;
        bytes = m->view->map_bytes;
    }
#endif
#endif
#ifdef GL_METAL_FILE_KEEP
    if (!m->file[0])
#endif
    if (offset(base, bytes, m->v, n / 2, sizeof(uint32_t), &d->values) ||
        offset(base, bytes, m->s, GL_META(n), sizeof(uint16_t), &d->scales) ||
        offset(base, bytes, m->b, GL_META(n), sizeof(uint16_t), &d->biases)) return -1;
    if (offset(g, g->work_bytes, x, sizeof(float) * m->cols * batch, sizeof(float), &d->input) ||
        offset(g, g->work_bytes, y, sizeof(float) * m->rows * batch, sizeof(float), &d->output)) return -1;
#ifdef GL_INT4
    d->a16 = g->drafting ? SALT_TENSOR_ENCODING_FRACTIONAL_Q4 : 0;
    d->bias = 0;
    if (!g->drafting) d->input = (uint32_t)offsetof(Glimmer, codes);
#endif
    d->cols = m->cols;
    d->rows = m->rows;
    d->batch = batch;
    return 0;
}
#endif

/* A wave contains only independent operators with a common input. The
 * completion is both the CPU visibility boundary and the bank lifetime. */
static int wave(Glimmer *g, const float *x, const Matrix *const *matrices,
                float *const *outputs, int count) {
    if (count < 1 || count > 4) return -1;
    for (int j = 0; j < count; j++) {
        const Matrix *m = matrices[j];
#ifdef GL_INT4
        if (!m->v || ((!m->s || !m->b) && !(g->drafting && m->rows == DF_COEF && m->cols == H))) return -1;
#else
        if (!m->v || !m->s || !m->b) return -1;
#endif
#ifdef GL_METAL_WALK
        if (g->drafting && m != &g->head) {
            if (g->rotation.phase != 2 || (m != &g->draft->fc &&
                g->rotation.held != g->draft->layer_id)) return -1;
        } else
#endif
        if (m == &g->head || g->drafting) {
            if (count != 1 || g->rotation.next != LAYERS || g->rotation.held != -1) return -1;
        } else if (g->rotation.held != g->layer) return -1;
        g->matrix = m;
        g->x = x;
        g->y = outputs[j];
        g->rows = m == &g->head && !g->verifying && !g->drafting ? 1 : g->batch;
        int stream = g->drafting && m != &g->head;
#ifdef GL_INT4
        if (g->drafting) {
#ifdef GL_METAL_WALK
            if (!m->s) {
                if (count != 1 || parallel(g, project_rows)) return -1;
                g->draft->stats.projections++;
                return 0;
            }
            if (gl_projection(g, m, x, g->y, g->rows, stream, &g->device.job[j])) return -1;
            continue;
#else
#ifndef GL_RESIDENT
            if (stream && m->s) g->draft->stats.weight_bytes += GL_PACKED((size_t)m->rows * m->cols);
#endif
            if (count != 1) return -1;
#if defined(GL_METAL) || defined(GL_CUDA)
            if (m->s) {
                if (gl_projection(g, m, x, g->y, g->rows, stream, &g->device.job[0])) return -1;
#ifndef GL_RESIDENT
                if (stream && parallel(g, project_rows)) return -1;
#endif
                if (gl_device_run(&g->device, 1)) return -1;
                g->gpu_draft++;
            } else
#endif
            if (parallel(g, project_rows)) return -1;
            g->draft->stats.projections++;
            return 0;
#endif
        }
        if (!j) {
            int c = m->cols;
            if (c <= 0 || c > F || g->rows < 1 || g->rows > MAX_BATCH) return -1;
            for (int t = 0; t < g->rows; t++) {
                if (salt_dynamic_i8(x + t*c, c, g->codes + t*c, g->sums + t*(c/256),
                                    g->scales + t)) return -1;
            }
            g->quantized_rows += g->rows;
        } else if (m->cols != matrices[0]->cols) return -1;
        (void)stream;
#else
        if (stream) g->draft->stats.weight_bytes += GL_PACKED((size_t)m->rows * m->cols);
#endif
#if defined(GL_METAL) || defined(GL_CUDA)
        if (gl_projection(g, m, x, g->y, g->rows, stream, &g->device.job[j])) return -1;
#if !defined(GL_RESIDENT) || defined(GL_INT4)
        if ((stream || (m == &g->head && !g->retained_head)) && parallel(g, project_rows)) return -1;
#endif
#else
        if (parallel(g, project_rows)) return -1;
#endif
    }
#if defined(GL_METAL) || defined(GL_CUDA)
    if (gl_device_run(&g->device, count)) return -1;
#ifdef GL_METAL_WALK
    if (g->drafting) g->gpu_draft += count;
#endif
    if (!g->drafting) {
        g->device.completed[g->decoding] += count;
        g->device.waves[g->decoding]++;
    }
#endif
    if (g->drafting) g->draft->stats.projections += count;
    return 0;
}

static int project(Glimmer *g, const Matrix *m, const float *x, float *y) {
    return wave(g, x, &m, &y, 1);
}

static void normalize(const float *x, float *y, const float *gain, int n, float eps) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += x[i] * x[i];
    float inv = salt_rsqrtf(sum / (float)n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] * inv) * (gain ? gain[i] : 1.0f);
}

static void norm_rows(const Glimmer *g, const float *x, float *y, const float *gain) {
    for (int t = 0; t < g->batch; t++)
        normalize(x + t * H, y + t * H, gain, H, 1e-5f);
}

static void residual(Glimmer *g, const float *skip, float *y, const float *gain) {
    for (int t = 0; t < g->batch; t++) {
        normalize(g->projected + t * H, y + t * H, gain, H, 1e-8f);
        for (int j = t * H; j < (t + 1) * H; j++) y[j] += skip[j];
    }
}

static void rotate(const Glimmer *g, float *x, int pos) {
    for (int j = 0; j < DIM / 2; j++) {
        float a = x[j], b = x[j + DIM / 2];
        float c = g->cosine[pos][j], s = g->sine[pos][j];
        x[j] = a * c - b * s;
        x[j + DIM / 2] = b * c + a * s;
    }
}

static void transform(const Glimmer *g, float *x, int pos, int query, int local) {
    normalize(x, x, NULL, DIM, 1e-5f);
    if (query) for (int j = 0; j < DIM; j++) x[j] *= 3.87f;
    if (local) rotate(g, x, pos);
}

/* K and V are complete. Workers read the causal prefix in chronological
 * order, splitting a wrapped local window into two contiguous spans. */
static void attend(int worker, void *opaque) {
    Glimmer *g = opaque;
    Layer *l = &g->layers[g->layer];
    int local = l->capacity == RING;
    int cap = l->capacity;
#ifndef GL_BF16_C99
    float *scores = g->pool.asc8 + (size_t)worker * 8 * CONTEXT;
#endif
    for (int t = 0; t < g->batch; t++) {
        int pos = g->start + t;
#ifndef GL_BF16_C99
        int count = local && pos >= WINDOW ? WINDOW : pos + 1;
        int start = (pos + 1 - count) % cap;
        int part = start + count <= cap ? count : cap - start;
        SaltAttnKvSpan spans[2] = {
            {g->keys + (l->base + start) * KV, g->values + (l->base + start) * KV, part},
            {g->keys + l->base * KV, g->values + l->base * KV, count - part}
        };
#endif
        for (int head = worker; head < HEADS; head += g->workers) {
            float *q = g->queries + t * Q + head * DIM;
            float *dst = g->attention + t * Q + head * DIM;
            transform(g, q, pos, 1, local);
#ifdef GL_BF16_C99
            int off=l->base*KV+(head/16)*DIM;
            gl_bf16_head(q,g->keys+off,g->values+off,cap,pos,1.0f/salt_sqrtf((float)DIM),dst);
#else
            SaltAttnHeadFold fold = {.query = q, .output = dst, .scores = scores,
                .row_count = count, .head_dim = DIM, .kv_head = head / 16,
                .score_scale = 1.0f / salt_sqrtf((float)DIM), .kv_row_stride = KV,
                .spans = spans, .span_count = part == count ? 1 : 2};
            if (salt_attn_head_fold(&fold)) { g->errors[worker] = 1; return; }
#endif
        }
    }
}

static void activate(int worker, void *opaque) {
    Glimmer *g = opaque;
    int n = g->batch * F;
    for (int i = n * worker / g->workers; i < n * (worker + 1) / g->workers; i++) {
        float x = g->mlp[i];
        g->mlp[i] = (x / (1.0f + salt_expf(-x))) * g->up[i];
    }
}

static int embedding(Glimmer *g, int id, float *x) {
#if defined(GL_RESIDENT) || defined(GL_METAL_EMBED_KEEP)
    if (id < 0 || id >= VOCAB) return -1;
    const Matrix *m = &g->embedding;
    size_t at = (size_t)id * H;
#ifdef GL_INT4
#if defined(GL_METAL_EMBED_KEEP) && !defined(GL_METAL_EMBED_VALUES)
    if (gl_read(m->values, at / 2, g->embedding_row, H / 2)) return -1;
    g->metal.stats.embedding_reads++;
    const uint8_t *values = (const uint8_t *)g->embedding_row;
#else
    const uint8_t *values = (const uint8_t *)m->v + at / 2;
#endif
    salt_fractional_decode(values, m->s + at/GL_GROUP, m->b + at/GL_GROUP, H, x);
#ifdef GL_METAL_EMBED_KEEP
    g->metal.stats.embedding_rows[g->decoding]++;
#endif
#else
    salt_q4_decode(m->v + at / 8, m->s + at / 64, m->b + at / 64, H, x);
#endif
#else
    unsigned char *data = (unsigned char *)g->embedding_row;
    if (id < 0 || id >= VOCAB || load(&g->embedding, id, 1, data)) return -1;
#ifdef GL_INT4
    salt_fractional_decode(data, (const uint16_t *)(data + H/2),
                           (const uint16_t *)(data + H/2 + GL_META(H)), H, x);
#else
    salt_q4_decode(g->embedding_row, (const uint16_t *)(data + H / 2),
                   (const uint16_t *)(data + H / 2 + H / 32), H, x);
#endif
#endif
    return 0;
}

#include "dflash2.inc"

#ifdef GL_INT4
/* Only [start,start+batch) changes. Decode the needed prefix from its
 * compact authoritative seats into the single-layer attention work view.
 * Never repack historical KV. Unaccepted draft suffixes are not read. */
static int stage_kv(Glimmer *g, int local) {
    int start = g->start, end = start + g->batch;
    int first = local && start >= WINDOW ? start - WINDOW + 1 : 0;
    int layer = local ? g->layer - g->layer/4 : g->layer/4;
    if (end > CONTEXT || end <= start) return -1;
    for (int side = 0; side < 2; side++) {
        float *work = side ? g->values : g->keys;
        if (local) {
            uint16_t *cache = g->cached[side].local[layer];
            for (int t = first; t < end; t++) {
                int at = t % RING * KV;
                for (int i = at; i < at + KV; i++) {
                    if (t >= start) cache[i] = salt_b16_bits(work[i]);
                    work[i] = salt_b16_float(cache[i]);
                }
            }
        } else {
            SaltFractionalBlock32 *cache = g->cached[side].global[layer];
            for (int i = 0; i < end * KV; i += 32) {
                if (i >= start * KV && salt_fractional_store32(work+i, cache+i/32)) return -1;
                salt_fractional_load32(cache+i/32, work+i);
            }
        }
    }
    if (local) g->local_rows += g->batch;
    else g->global_rows += g->batch;
    return 0;
}
#endif

int gl_operation(Glimmer *g, const SaltTextTokenCell *cell) {
    static const SaltSamplerConfig greedy = {.abi = SALT_SAMPLER_GREEDY_V1};
    Layer *l = cell->layer < 0 ? NULL : &g->layers[cell->layer];
    int row = l ? g->start % l->capacity : 0;
    int at = l ? (l->base + row) * KV : 0;
    float *states = g->states + (size_t)g->tile * H;
    float *branches = g->phase.branches + (size_t)g->tile * H;
#ifdef GL_CUDA_GRAPH
    if (g->cuda.ready && cell->kind != SALT_TEXT_TOKEN_EMBED)
        return gl_graph_cell(g, cell);
#elif defined(GL_METAL_GRAPH)
    if (g->metal.ready && cell->kind != SALT_TEXT_TOKEN_EMBED)
        return gl_metal_cell(g, cell);
#endif
    switch (cell->kind) {
    case SALT_TEXT_TOKEN_EMBED: {
        if (g->batch != g->walk_rows) return -1;
        int image = !g->decoding && g->vision.tokens;
        if (image && !g->start && gl_image_encode(g)) return -1;
#if defined(GL_RESIDENT) && defined(GL_INT4) && !defined(GL_CUDA_GRAPH)
        if (g->resident.loaded != g->bank_bytes || g->rotation.held != -1) return -1;
#ifndef GL_METAL_GRAPH
        g->rotation.next = 0;
#endif
#elif defined(GL_RESIDENT)
        if (!g->cuda.ready) return -1;
#elif defined(GL_METAL_DRAFT_FIXED)
        /* Only assisted verification has already begun its target walk.
         * PREFILL and ordinary one-row tails still start at this cell. */
        if (!g->verifying && gl_rotation_begin(&g->rotation, g->decoding)) return -1;
#else
        if (gl_rotation_begin(&g->rotation, g->decoding)) return -1;
#endif
        for (int t = 0; t < g->batch; t++) {
            float *x = states + t * H;
            /* Projected rows already occupy their canonical destinations.
             * Both image and text use the existing scale-free input RMSNorm. */
#ifdef GL_LONG_CUDA
            if (image && g->ids[t] == VI_TOKEN) {
                int row = g->start + t - g->vision.first;
                if (row < 0 || row >= g->vision.tokens) return -1;
                memcpy(x, gl_long(g)->image_rows + row * H, H * sizeof(float));
            } else
#endif
            if (!(image && g->ids[t] == VI_TOKEN) && embedding(g, g->ids[t], x)) return -1;
#ifdef GL_CUDA_GRAPH
            if (g->cuda.ready) continue; /* first device cell normalizes the embedding */
#elif defined(GL_METAL_GRAPH)
            if (g->metal.ready) continue;
#endif
            normalize(x, x, NULL, H, 1e-5f);
        }
        return 0;
    }
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:
        g->layer = cell->layer;
        if (g->tile) return g->rotation.held == g->layer ? 0 : -1;
#if defined(GL_INT4) && defined(GL_RESIDENT)
        if (g->rotation.next != g->layer || g->rotation.held != -1) return -1;
        g->rotation.held = g->layer;
        g->rotation.compute_begin = salt_manifest_now_ns();
#else
        if (gl_rotation_enter(&g->rotation, g->layer, g->decoding)) return -1;
#endif
#ifdef GL_INT4
        g->visited++;
#endif
        return gl_memory(g, NULL);
    case SALT_TEXT_TOKEN_INPUT_NORM:
        norm_rows(g, states, g->norm, l->gain[0]);
        return 0;
    case SALT_TEXT_TOKEN_QKV: {
        if (row + g->batch > l->capacity) return -1;
        const Matrix *matrices[] = {&l->q, &l->k, &l->v, &l->gate};
        float *outputs[] = {g->queries, g->keys + at, g->values + at, g->gated};
        return wave(g, g->norm, matrices, outputs, 4);
    }
    case SALT_TEXT_TOKEN_QK_TRANSFORM_KV_STAGE:
        for (int t = 0; t < g->batch; t++)
            for (int k = 0; k < KV; k += DIM)
                transform(g, g->keys + at + t * KV + k, g->start + t, 0, l->capacity == RING);
#ifdef GL_INT4
        return stage_kv(g, l->capacity == RING);
#else
        return 0;
#endif
    case SALT_TEXT_TOKEN_ATTENTION:
        if (parallel(g, attend)) return -1;
        for (int i = 0; i < g->batch * Q; i++)
            g->attention[i] /= 1.0f + salt_expf(-g->gated[i]);
        return 0;
    case SALT_TEXT_TOKEN_O_PROJECTION:
        return project(g, &l->o, g->attention, g->projected);
    case SALT_TEXT_TOKEN_ATTENTION_RESIDUAL:
        residual(g, states, branches, l->gain[1]);
        return 0;
    case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT:
        return 0;
    case SALT_TEXT_TOKEN_POST_ATTN_NORM:
        norm_rows(g, branches, g->norm, l->gain[2]);
        return 0;
    case SALT_TEXT_TOKEN_DENSE_GATE_UP: {
        const Matrix *matrices[] = {&l->up_gate, &l->up};
        float *outputs[] = {g->mlp, g->up};
        return wave(g, g->norm, matrices, outputs, 2);
    }
    case SALT_TEXT_TOKEN_DENSE_ACTIVATION:
        return parallel(g, activate);
    case SALT_TEXT_TOKEN_DENSE_DOWN:
        return project(g, &l->down, g->mlp, g->projected);
    case SALT_TEXT_TOKEN_LAYER_RESIDUAL:
        residual(g, branches, states, l->gain[3]);
        if (g->assisted && g->layer % 12 == 1) capture(g, states);
        if (g->tile + g->batch != g->walk_rows) return 0;
#if defined(GL_INT4) && defined(GL_RESIDENT)
        if (g->rotation.held != g->layer) return -1;
        g->rotation.held = -1;
        g->rotation.next++;
        g->rotation.compute_end = salt_manifest_now_ns();
#else
        if (gl_rotation_leave(&g->rotation, g->layer)) return -1;
#endif
        g->rotation.traffic[g->decoding].layer_ns +=
            g->rotation.compute_end - g->rotation.compute_begin;
        return 0;
    case SALT_TEXT_TOKEN_FINAL_NORM:
        if (g->verifying) norm_rows(g, g->states, g->norm, g->final_gain);
        else normalize(g->states + (g->batch - 1) * H, g->norm, g->final_gain, H, 1e-5f);
        return 0;
    case SALT_TEXT_TOKEN_HEAD: {
        uint64_t begin = salt_manifest_now_ns();
        /* The FFN up plane is retired and holds DF_ROWS full-vocabulary rows. */
        int rc = project(g, &g->head, g->norm, g->verifying ? g->up : g->logits);
        g->rotation.traffic[g->decoding].head_ns += salt_manifest_now_ns() - begin;
        return rc;
    }
    case SALT_TEXT_TOKEN_SOFTCAP: {
        int n = g->verifying ? g->batch : 1;
        float *logits = g->verifying ? g->up : g->logits;
        for (int i = 0; i < n * VOCAB; i++) {
            float logit = logits[i] * 0.19611613513818404f;
            logits[i] = salt_tanhf(logit / 20.0f) * 20.0f;
        }
        return 0;
    }
    case SALT_TEXT_TOKEN_FINALIZE:
        if (g->verifying) {
            for (int t = 0; t < g->batch; t++)
                if (salt_sampler_select(&greedy, g->up + t * VOCAB, VOCAB,
                        g->start + t, g->draft->predictions + t)) return -1;
            return 0;
        }
        return salt_sampler_select(&greedy, g->logits, VOCAB,
                                    g->start + g->batch - 1, &g->selected);
    default: return -1;
    }
}
