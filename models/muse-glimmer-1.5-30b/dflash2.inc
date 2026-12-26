/* Glimmer DFlash-2, proposal only. Included by layers.c to share the native
 * Q4 path, activation, normalization, RoPE and persistent attention team.
 * The draft block is non-causal; target verification is strictly causal. */
#include <math.h>

static void capture(Glimmer *g, const float *states) {
    /* Post-layer outputs, not the next layer's normalized inputs. Only
     * the last window-1 prompt positions enter assistant attention. */
    /* A one-row ring-boundary tail can follow a block before the
     * assistant is called again. Append it after the pending taps. */
    const int first = g->draft->context_end - (g->decoding ? g->position : 0);
    for (int t = 0; t < g->batch; t++) {
        int row = g->tile + t - first;
        if (row >= 0) {
            int tap = (g->layer - 1) / 12;
            memcpy(g->draft->features + row * DF_INPUT + tap * H,
                   states + t * H, H * sizeof(float));
        }
    }
}

static void draft_transform(Glimmer *g, float *x, const float *gain, int pos) {
    normalize(x, x, gain, DIM, 1e-5f);
    rotate(g, x, pos);
}

static int draft_kv(Glimmer *g, int layer, const float *x, int pos) {
    GlDraft *d = g->draft;
    GlDraftLayer *l = d->layer + layer;
#ifdef GL_INT4
    float *keys = g->mlp, *values = g->up;
    if (pos < 0 || pos > CONTEXT - g->batch) return -1;
#else
    float *keys = d->keys[layer] + pos * DF_KV;
    float *values = d->values[layer] + pos * DF_KV;
#endif
#ifdef GL_METAL_WALK
    const Matrix *matrices[] = {&l->k, &l->v, &l->q};
    float *outputs[] = {keys, values, g->queries};
    if (wave(g, x, matrices, outputs, pos == g->position ? 3 : 2)) return -1;
#else
    if (project(g, &l->k, x, keys) ||
        project(g, &l->v, x, values)) return -1;
#endif
    for (int t = 0; t < g->batch; t++)
        for (int j = 0; j < DF_KV; j += DIM)
            draft_transform(g, keys + t * DF_KV + j, l->k_norm, pos + t);
#ifdef GL_INT4
    for (int i = 0; i < g->batch * DF_KV; i++) {
        d->keys[layer][pos * DF_KV + i] = salt_b16_bits(keys[i]);
        d->values[layer][pos * DF_KV + i] = salt_b16_bits(values[i]);
    }
#endif
    return 0;
}

static void draft_attention(int worker, void *opaque) {
    Glimmer *g = opaque;
    GlDraft *d = g->draft;
    int pos = g->position, layer = d->layer_id;
    int first = pos >= WINDOW ? pos - WINDOW + 1 : 0;
    int length = pos - first + g->batch;
#ifdef GL_INT4
    /* Keep the retired FFN storage through the fold. */
    SaltAttnKvSpan span = {g->mlp, g->up, length};
#else
    SaltAttnKvSpan span = {d->keys[layer] + first * DF_KV,
                           d->values[layer] + first * DF_KV, length};
#endif
    for (int j = worker; j < g->batch * HEADS; j += g->workers) {
        float *q = g->queries + j * DIM;
        draft_transform(g, q, d->layer[layer].q_norm, pos + j / HEADS);
        SaltAttnHeadFold fold = {.query = q, .output = g->attention + j * DIM,
            .scores = g->pool.asc8 + (size_t)worker * 8 * CONTEXT,
            .row_count = length, .head_dim = DIM, .kv_head = (j % HEADS) / 4,
            .score_scale = 1.0f / salt_sqrtf((float)DIM), .kv_row_stride = DF_KV,
            .spans = &span, .span_count = 1};
        if (salt_attn_head_fold(&fold)) { g->errors[worker] = 1; return; }
    }
}

/* Dynamic coefficients are generated once per sublayer. The previous row
 * is block-local, not a token from the committed target prefix. */
static void convolve(Glimmer *g, const float *base, int post) {
    const float *x = post ? g->projected : g->norm;
    for (int t = 0; t < g->batch; t++) {
        const float *c = g->draft->coef + t * DF_COEF + post * (DF_COEF / 2);
        for (int j = 0; j < H; j++) {
            int i = t * H + j, k = j / 16;
            float z = (base[j] + c[k]) * x[i];
            if (t) z += (base[H + j] + c[H / 16 + k]) * x[i - H];
            if (post) g->states[i] += z;
#ifdef GL_METAL_WALK
            else g->gated[i] = z;
#else
            else g->phase.branches[i] = z;
#endif
        }
    }
}

static int draft_layer(Glimmer *g, int i) {
    GlDraft *d = g->draft;
    GlDraftLayer *l = d->layer + i;
    d->layer_id = i;
#ifdef GL_METAL_WALK
    /* Context tiles and proposal share these same K/V weights. Complete
     * both before releasing this layer; branches retain context features. */
    int n = g->position - d->context_end, rows = g->batch;
    for (int a = 0; a < n; a += MAX_BATCH) {
        g->batch = n - a > MAX_BATCH ? MAX_BATCH : n - a;
        if (draft_kv(g, i, g->phase.branches + a*H, d->context_end + a)) return -1;
    }
    g->batch = rows;
    float *input = g->gated;
#else
    float *input = g->phase.branches;
#endif
    for (int side = 0; side < 2; side++) {
        norm_rows(g, g->states, g->norm, side ? l->post : l->input);
        if (project(g, l->conv + side, g->norm, d->coef)) return -1;
        convolve(g, l->kernel[side], 0);
        if (!side) {
            if (draft_kv(g, i, input, g->position)) return -1;
#ifdef GL_INT4
            int first = g->position >= WINDOW ? g->position - WINDOW + 1 : 0;
            for (int j = first * DF_KV; j < (g->position + g->batch) * DF_KV; j++) {
                g->mlp[j - first * DF_KV] = salt_b16_float(d->keys[i][j]);
                g->up[j - first * DF_KV] = salt_b16_float(d->values[i][j]);
            }
#endif
#ifndef GL_METAL_WALK
            if (project(g, &l->q, input, g->queries)) return -1;
#endif
            if (parallel(g, draft_attention) ||
                project(g, &l->o, g->attention, g->projected)) return -1;
        } else {
#ifdef GL_METAL_WALK
            const Matrix *matrices[] = {&l->gate, &l->up};
            float *outputs[] = {g->mlp, g->up};
            if (wave(g, input, matrices, outputs, 2)) return -1;
#else
            if (project(g, &l->gate, input, g->mlp) || project(g, &l->up, input, g->up)) return -1;
#endif
            if (parallel(g, activate) ||
                project(g, &l->down, g->mlp, g->projected)) return -1;
        }
        convolve(g, l->kernel[side] + 2 * H, 1);
    }
    return 0;
}

static float code_value(uint16_t raw) {
    uint32_t bits = (uint32_t)raw << 16;
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static int draft_path(Glimmer *g) {
    GlDraft *d = g->draft;
    d->candidates[0] = g->selected;
    for (int t = 0; t < g->batch; t++) {
        const float *logits = g->up + t * VOCAB;
        int ids[DF_TOP];
        for (int i = 0; i < VOCAB; i++) {
            if (!isfinite(logits[i])) return -1;
            if (i >= DF_TOP && logits[i] <= logits[ids[DF_TOP - 1]]) continue;
            int k = i < DF_TOP ? i : DF_TOP - 1;
            while (k && logits[i] > logits[ids[k - 1]]) {
                ids[k] = ids[k - 1];
                k--;
            }
            ids[k] = i;
        }
        salt_simd_bf16_matvec(d->selector, DF_RANK, H, g->norm + t * H, NULL, d->code);
#if defined(GL_RESIDENT) && defined(GL_INT4)
        memcpy(d->prev, d->predecessor_rows + (size_t)d->candidates[t]*DF_RANK, sizeof d->prev);
#else
        if (gl_read(d->predecessor, d->candidates[t] * sizeof d->prev,
                    d->prev, sizeof d->prev)) return -1;
#endif
        float best = 0;
        for (int i = 0; i < DF_TOP; i++) {
            int id = ids[i];
#if defined(GL_RESIDENT) && defined(GL_INT4)
            memcpy(d->next, d->successor_rows + (size_t)id*DF_RANK, sizeof d->next);
#else
            if (gl_read(d->successor, id * sizeof d->next, d->next, sizeof d->next)) return -1;
#endif
            float edge = 0;
            for (int j = 0; j < DF_RANK; j++)
                edge += code_value(d->prev[j]) * d->code[j] * code_value(d->next[j]);
            float score = logits[id] + edge;
            if (!isfinite(score)) return -1;
            if (!i || score > best) {
                best = score;
                d->candidates[t + 1] = id;
            }
        }
    }
    return 0;
}

int gl_dflash_propose(Glimmer *g, int rows) {
    if (!g->assisted || rows < 2 || rows > DF_ROWS || g->position > GL_POSITIONS - rows ||
        g->rotation.next != LAYERS || g->rotation.held != -1 || !g->retained_head) return -1;
    GlDraft *d = g->draft;
    int n = g->position - d->context_end;
    if (n < 1 || n >= WINDOW || d->context_end < 0) return -1;
#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_GRAPH)
#ifdef GL_METAL_GRAPH
    if (g->metal.ready) {
#else
    if (g->cuda.ready) {
#endif
        if (embedding(g, g->selected, g->states) || embedding(g, DF_MASK, g->states + H)) return -1;
        for (int j = 2; j < rows; j++) memcpy(g->states + j * H, g->states + H, H * sizeof(float));
#ifdef GL_METAL_GRAPH
        return gl_metal_propose(g, rows);
#else
        return gl_graph_propose(g, rows);
#endif
    }
#endif
    g->drafting = 1;
#ifdef GL_METAL_WALK
    if (gl_draft_rotation_begin(g)) return -1;
#endif
    /* All earlier draft-only rows at or after context_end are stale. Only
     * update the cache with verified target features, never draft states. */
    for (int a = 0; a < n; a += MAX_BATCH) {
        g->batch = n - a > MAX_BATCH ? MAX_BATCH : n - a;
        if (project(g, &d->fc, d->features + a * DF_INPUT, g->projected)) return -1;
#ifdef GL_METAL_WALK
        norm_rows(g, g->projected, g->phase.branches + a*H, d->hidden_norm);
#else
        norm_rows(g, g->projected, g->norm, d->hidden_norm);
        for (int i = 0; i < DF_LAYERS; i++)
            if (draft_kv(g, i, g->norm, d->context_end + a)) return -1;
#endif
    }
#ifndef GL_METAL_WALK
    d->context_end = g->position;
#endif
    g->batch = rows;
    /* Raw token embeddings: the target-only embedding RMSNorm is not part
     * of this checkpoint. Its selector uses the raw shared head as well. */
    if (embedding(g, g->selected, g->states) || embedding(g, DF_MASK, g->states + H)) return -1;
    for (int j = 2; j < rows; j++) memcpy(g->states + j * H, g->states + H, H * sizeof(float));
    for (int i = 0; i < DF_LAYERS; i++) {
#ifdef GL_METAL_WALK
        if (gl_rotation_enter(&g->rotation, i, 2)) return -1;
#endif
        if (draft_layer(g, i)) return -1;
#ifdef GL_METAL_WALK
        if (gl_rotation_leave(&g->rotation, i)) return -1;
#endif
    }
#ifdef GL_METAL_WALK
    d->context_end = g->position;
    d->stats.weight_bytes += DF_LAYERS * (DF_LAYER_BYTES - 4u * DF_COEF * H);
#endif
    g->batch = rows - 1;
    norm_rows(g, g->states + H, g->norm, d->norm);
    if (project(g, &g->head, g->norm, g->up) || draft_path(g)) return -1;
    g->drafting = 0;
    return 0;
}
