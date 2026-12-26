#include "glimmer.h"
#include "salt/manifest.h"
#include <stddef.h>
#ifdef GL_SESSION_V1
#include <stdio.h>
#endif
#ifdef GL_METAL_TREE
#include "salt/bitmath.h"
#include <math.h>
#endif
#include <string.h>

/* PREFILL callbacks consume the same immutable ordered cells as decode. */
int gl_compile(Glimmer *g) {
    SaltTextTokenCell cells[CELL_CAP];
    int layer = -1;
    uint32_t n = 0;
#define CELL(kind, src, dst, bytes, flags) do { \
    if (n >= CELL_CAP) return -1; \
    cells[n] = (SaltTextTokenCell){SALT_TEXT_TOKEN_##kind, layer, 0, \
        (int)n - 1, n + 1, flags, offsetof(Glimmer, src), \
        offsetof(Glimmer, dst), bytes}; \
    n++; \
} while (0)
#define OP(kind, src, dst, width) CELL(kind, src, dst, (width) * sizeof(float), 0)
    OP(EMBED, token, states, H);
    for (layer = 0; layer < LAYERS; layer++) {
        OP(LAYER_ATTENTION_PARENT, states, states, 0);
        OP(INPUT_NORM, states, norm, H);
        CELL(QKV, norm, queries, (2 * Q + 2 * KV) * sizeof(float),
             SALT_TEXT_TOKEN_CELL_TENTATIVE_WRITE);
        OP(QK_TRANSFORM_KV_STAGE, keys, keys, KV);
        OP(ATTENTION, queries, attention, Q);
        OP(O_PROJECTION, attention, projected, H);
        OP(ATTENTION_RESIDUAL, projected, phase.branches, H);
        g->attention_end[layer] = n;
        OP(LAYER_FEED_FORWARD_PARENT, phase.branches, phase.branches, 0);
        OP(POST_ATTN_NORM, phase.branches, norm, H);
        OP(DENSE_GATE_UP, norm, mlp, 2 * F);
        OP(DENSE_ACTIVATION, mlp, mlp, F);
        OP(DENSE_DOWN, mlp, projected, H);
        OP(LAYER_RESIDUAL, projected, states, H);
        g->layer_end[layer] = n;
    }
    layer = -1;
    OP(FINAL_NORM, states, norm, H);
    OP(HEAD, norm, logits, VOCAB);
    OP(SOFTCAP, logits, logits, VOCAB);
    CELL(FINALIZE, logits, selected, sizeof g->selected, 0);
#undef OP
#undef CELL
    SaltTextTokenProgramDesc desc = {cells, n, LAYERS, 0};
    g->scratch = (SaltTextPrefillScratch){g->states, g->phase.branches, CONTEXT * H};
    g->prefill = (SaltTextPrefillPlan){.n_layers = LAYERS, .hidden = H,
        .max_batch = CONTEXT, .scratch = &g->scratch,
        .resource_policy = SALT_TEXT_RELEASE_PER_LAYER};
    return n != CELL_CAP || salt_text_token_program_compile(&g->program, &desc,
                                                            g->cells, sizeof g->cells);
}

static int extent(Glimmer *g, uint32_t end) {
    if (end > g->program.cell_count || g->cursor >= end) return -1;
    while (g->cursor < end) {
        if (gl_operation(g, g->program.cells + g->cursor)) return -1;
        g->cursor++;
    }
    return 0;
}

/* One engine layer visit for the whole prompt. Attention tiles advance
 * chronologically, FFN tiles reuse the same bank, and only prompt planes
 * span the context. Restore the logical row count for final publication. */
static int prompt_extent(Glimmer *g, uint32_t end) {
    uint32_t begin = g->cursor;
    int origin = g->start;
    int rc = 0;
    for (int off = 0; off < g->walk_rows; off += g->batch) {
        g->tile = off;
        g->start = origin + off;
        g->batch = g->walk_rows - off;
        /* No tile may straddle the local write ring. The first tile
         * of an appended suffix may start partway through a B512 row set. */
        int room = MAX_BATCH - g->start % MAX_BATCH;
        if (g->batch > room) g->batch = room;
        g->cursor = begin;
        rc = extent(g, end);
        if (rc) break;
    }
    g->tile = 0;
    g->start = origin;
    g->batch = g->walk_rows;
    return rc;
}

static int embed(void *ctx, const int *ids, int batch, float *states) {
    Glimmer *g = ctx;
    if (states != g->states || batch < 1 || batch > CONTEXT) return -1;
    /* Absolute position comes from the token ledger. The hidden planes
     * always begin at row zero of the new chunk, even after restore. */
    ptrdiff_t origin = ids - GL_PROMPT(g);
    if (origin < 0 || origin > g->count - batch) return -1;
    g->start = (int)origin;
    g->cursor = 0;
    g->ids = ids;
    g->walk_rows = g->batch = batch;
    return extent(g, 1);
}

static int attention(void *ctx, int layer, int pos, int batch, const float *x, float *y) {
    Glimmer *g = ctx;
    if (pos != g->start || batch != g->walk_rows || x != g->states || y != g->phase.branches) return -1;
    return prompt_extent(g, g->attention_end[layer]);
}

static int ffn(void *ctx, int layer, int pos, int batch, const float *x, float *y) {
    Glimmer *g = ctx;
    if (pos != g->start || batch != g->walk_rows || x != g->phase.branches || y != g->states) return -1;
    return prompt_extent(g, g->layer_end[layer]);
}

static int final(void *ctx, const float *last, float *logits) {
    Glimmer *g = ctx;
    if (last != g->states + (g->batch - 1) * H || logits != g->logits ||
        g->start + g->batch != g->count) return -1;
    return extent(g, g->program.cell_count);
}

static int publish_prompt(void *ctx, int pos) {
    Glimmer *g = ctx;
    if (pos != g->count || g->cursor != g->program.cell_count || gl_memory(g, NULL)) return -1;
    g->position = pos;
    return 0;
}

static int begin(void *ctx, const SaltTextTokenProgram *p, const SaltTextTokenExecution *x) {
    Glimmer *g = ctx;
    if (p != &g->program || x->source_position != (uint32_t)g->position ||
        x->transition_generation != g->generation || g->position >= GL_POSITIONS ||
        x->input_token_id != g->selected) return -1;
    g->cursor = 0;
    g->start = g->position;
    g->walk_rows = g->batch = 1;
    g->token = x->input_token_id;
    g->ids = &g->token;
    return 0;
}

static SaltTextTokenCellResult cell(void *ctx, const SaltTextTokenProgram *p,
        const SaltTextTokenExecution *x, const SaltTextTokenCell *c, uint32_t index) {
    Glimmer *g = ctx;
    if (g->cursor != index || c != p->cells + index ||
        x->source_position != (uint32_t)g->position || gl_operation(g, c))
        return SALT_TEXT_TOKEN_CELL_FAILED;
    g->cursor++;
    return SALT_TEXT_TOKEN_CELL_OK;
}

static int barrier(void *ctx, const SaltTextTokenProgram *p, const SaltTextTokenExecution *x,
                   const SaltTextTokenCell *c, uint32_t index) {
    Glimmer *g = ctx;
    return g->cursor != index + 1 || c != p->cells + index || (uint32_t)g->position != x->source_position;
}

static int finish(void *ctx, const SaltTextTokenProgram *p, const SaltTextTokenExecution *x) {
    Glimmer *g = ctx;
    return g->cursor != p->cell_count || (uint32_t)g->position != x->source_position || gl_memory(g, NULL);
}

static int discard(void *ctx, const SaltTextTokenProgram *p, const SaltTextTokenExecution *x,
                   SaltTextTokenStatus status, uint32_t completed) {
    /* No retry after failed execution: the child is retired with the turn. */
    Glimmer *g = ctx;
    (void)status;
    return completed > p->cell_count || x->source_position != (uint32_t)g->position;
}

static int publish(void *ctx, const SaltTextTokenProgram *p,
                   const SaltTextTokenExecution *x, uint32_t pos) {
    Glimmer *g = ctx;
    if (pos != x->source_position + 1 || g->cursor != p->cell_count) return -1;
    g->position = (int)pos;
    return 0;
}

/* Darwin's allocation-free process counter includes filesystem readahead.
 * Never substitute the plan's logical bytes when the counter is absent. */
static int64_t disk_counter(void) {
#ifdef __APPLE__
    SaltIoSnapshot io;
    if (!salt_io_snapshot(&io) && io.process_read_bytes_valid && io.process_read_bytes <= INT64_MAX)
        return (int64_t)io.process_read_bytes;
#endif
    return -1;
}

static int64_t disk_delta(int64_t before, int64_t after) {
    return before >= 0 && after >= before ? after - before : -1;
}

#ifdef GL_METAL_TREE
/* The primary eight positions stay intact. Each extra node consumes one
 * available parent edge, in descending conditional path probability.
 * All scores come from the draft; no target logits are consulted here. */
static int tree_children(GlDraftTree *tree, int node) {
    int depth = (int)tree->path[node][0];
    if (depth == DF_ROWS - 1) return 0;
    int row = depth ? 1 + (depth - 1) * DF_TOP + tree->choice[node] : 0;
    const float *edge = tree->edge[row];
    float peak = edge[0], sum = 0.f;
    for (int k = 1; k < DF_TOP; k++) if (edge[k] > peak) peak = edge[k];
    for (int k = 0; k < DF_TOP; k++) sum += salt_expf(edge[k] - peak);
    if (!(sum > 0.f) || !isfinite(sum)) return -1;
    float base = tree->cost[node] + salt_logf(sum);
    for (int k = 0; k < DF_TOP; k++) tree->next[node][k] = base + (peak - edge[k]);
    return 0;
}

int gl_tree_expand(Glimmer *g) {
    GlDraftTree *tree = &g->metal.tree;
    GlDraft *d = g->draft;
    tree->path[0][0] = tree->path[0][1] = 0;
    tree->parent[0] = -1;
    tree->cost[0] = 0.f;
    if (tree_children(tree, 0)) return -1;
    for (int node = 1; node < DF_NODES; node++) {
        int parent = -1, choice = -1;
        float cost = INFINITY;
        if (node < DF_ROWS) {
            parent = node - 1;
            for (int k = 0; k < DF_TOP; k++) {
                if (d->shortlist[parent][k] == d->candidates[node]) {
                    choice = k;
                    cost = tree->next[parent][k];
                    break;
                }
            }
        } else {
            /* Ties prefer earlier physical parents, then shortlist order. */
            for (int j = 0; j < node; j++) {
                if (tree->path[j][0] == DF_ROWS - 1) continue;
                for (int k = 0; k < DF_TOP; k++) {
                    if (tree->next[j][k] < cost) {
                        cost = tree->next[j][k];
                        parent = j;
                        choice = k;
                    }
                }
            }
        }
        if (parent < 0 || choice < 0 || !isfinite(cost)) return -1;
        int depth = (int)tree->path[parent][0] + 1;
        tree->parent[node] = parent;
        tree->choice[node] = choice;
        tree->cost[node] = cost;
        tree->next[parent][choice] = INFINITY;
        tree->path[node][0] = (uint32_t)depth;
        for (int k = 1; k <= depth; k++) tree->path[node][k] = tree->path[parent][k];
        tree->path[node][depth + 1] = (uint32_t)node;
        d->candidates[node] = d->shortlist[depth - 1][choice];
        if (tree_children(tree, node)) return -1;
    }
    return 0;
}

/* All candidate seats lie beyond live history. Only winning off-spine
 * rows need relocation. Parents precede children, so packing from left to
 * right cannot overwrite a future source. Move compact bytes, never repack. */
static void tree_promote(Glimmer *g, int node, int depth) {
    const int local = g->position % RING;
    for (int side = 0; side < 2; side++) {
        for (int l = 0; l < 39; l++) {
            uint16_t *kv = g->cached[side].local[l] + local * KV;
            memcpy(kv + depth * KV, kv + node * KV, KV * sizeof *kv);
        }
        for (int l = 0; l < 13; l++) {
            SaltFractionalBlock32 *kv = g->cached[side].global[l] + g->position * (KV / 32);
            memcpy(kv + depth * (KV / 32), kv + node * (KV / 32), (KV / 32) * sizeof *kv);
        }
    }
    float *features = g->draft->features;
    memcpy(features + depth * DF_INPUT, features + node * DF_INPUT, DF_INPUT * sizeof *features);
}

static int tree_resolve(Glimmer *g, int *out) {
    GlDraft *d = g->draft;
    const GlDraftTree *tree = &g->metal.tree;
    if (!gl_tree_eligible(g->position, DF_ROWS) || d->context_end != g->position) return -1;
    int node = 0, used = 0, sides = 0;
    while (node >= 0 && used < DF_ROWS) {
        if (tree->path[node][0] != (uint32_t)used || (unsigned)d->predictions[node] >= VOCAB) return -1;
        if (node != used) {
            tree_promote(g, node, used);
            sides++;
        }
        int next = out[used++] = d->predictions[node];
        if (next == 200001 || next == 200008) break;
        int child = -1;
        for (int j = node + 1; j < DF_NODES; j++) {
            if (tree->parent[j] == node && d->candidates[j] == next) {
                child = j;
                break;
            }
        }
        node = child;
    }
    g->selected = out[used - 1];
    d->stats.trees++;
    d->stats.side_blocks += sides != 0;
    d->stats.side_rows += sides;
    return used;
}
#endif

/* The known pending root is input zero. Only the next matching input may
 * advance the prefix. A correction (or full-hit bonus) is emitted but is
 * not consumed until the next traversal. Position is the visibility fence
 * for both target KV and feature capture; no rejected row is a parent. */
int gl_dflash_resolve(Glimmer *g, int rows, int *out) {
    if (!g->assisted || rows < 2 || (rows > DF_ROWS && rows != DF_NODES) || !out ||
        g->position > GL_POSITIONS - rows || g->draft->candidates[0] != g->selected) return -1;
    GlDraft *d = g->draft;
    int used = 0;
#ifdef GL_METAL_TREE
    if (rows == DF_NODES) {
        used = tree_resolve(g, out);
        if (used < 1) return -1;
    } else
#endif
    while (used < rows && d->candidates[used] == g->selected) {
        g->selected = d->predictions[used];
        out[used++] = g->selected;
        if (g->selected == 200001 || g->selected == 200008) break;
    }
    g->position += used;
    d->stats.blocks++;
    d->stats.rows += rows;
    d->stats.committed += used;
    if (rows > d->stats.max_width) d->stats.max_width = rows;
    return used;
}

static int verify_block(Glimmer *g, int rows, int *out) {
    GlDraft *d = g->draft;
    uint64_t start = salt_manifest_now_ns();
    if (gl_dflash_propose(g, rows) || d->candidates[0] != g->selected) return -1;
#ifdef GL_METAL_TREE
    if (gl_tree_eligible(g->position, rows)) rows = DF_NODES;
#endif
    uint64_t ready = salt_manifest_now_ns();
    d->stats.draft_ns += ready - start;
    g->generation++;
    g->cursor = g->tile = 0;
    g->ids = d->candidates;
    g->start = g->position;
    g->batch = g->walk_rows = rows;
    g->verifying = 1;
    int rc = extent(g, g->program.cell_count);
    g->verifying = 0;
    if (rc || gl_memory(g, NULL) || g->position != g->start) return -1;
    int used = gl_dflash_resolve(g, rows, out);
    d->stats.target_ns += salt_manifest_now_ns() - ready;
    return used;
}

/* A one-row first step (ring edge or output tail) appends its taps
 * before the first proposal can consume any prompt features. Reserve
 * that row by discarding only the history outside that first window. */
int gl_dflash_window_start(int prompt, int cap) {
    int end = prompt;
    if (cap > 1 && (cap == 2 || prompt % RING == RING - 1)) end++;
    return end >= WINDOW ? end - WINDOW + 1 : 0;
}

/* Publish only resolved target tokens, never the unverified draft suffix. */
static int emit_tokens(const Glimmer *g, int begin_row, int end_row) {
#ifdef GL_SESSION_V1
    if (g->session.stream) {
        if (fputs("TOK", stdout) == EOF) return -1;
        for (int i = begin_row; i < end_row; ++i)
            if (printf(" %d", g->output[i]) < 0) return -1;
        if (putchar('\n') == EOF || fflush(stdout)) return -1;
    }
#else
    (void)g; (void)begin_row; (void)end_row;
#endif
    return 0;
}

/* Native HTTP and the offline restored-position sample use the same
 * pending root, proposer, target, correction and visibility transitions. */
static int generate_tail(Glimmer *g, uint64_t first, int64_t middle) {
    static const SaltTextTokenExecutorOps token_ops = {begin, cell, barrier, finish, discard, publish, NULL};
    SaltTextTokenExecutor executor = {&token_ops, g, 0};
    g->decoding = 1;
    int count = 0;
    g->output[count++] = g->selected;
    if (emit_tokens(g, 0, count)) return -1;
    while (count < g->cap && g->selected != 200001 && g->selected != 200008) {
        if (g->assisted) {
            int rows = g->cap - count;
            if (rows > DF_ROWS) rows = DF_ROWS;
            /* Keep the existing contiguous local KV write contract. The
             * extra MAX_BATCH ring rows protect all still-visible history. */
            int left = RING - g->position % RING;
            if (rows > left) rows = left;
            if (rows > 1) {
                int used = verify_block(g, rows, g->output + count);
                if (used < 1 || emit_tokens(g, count, count + used)) return -1;
                count += used;
                continue;
            }
            g->draft->stats.ordinary++;
        }
        SaltTextTokenExecution x = {++g->generation, (uint32_t)g->position, g->selected};
        SaltTextTokenResult r;
        if (salt_text_token_execute(&g->program, &executor, &x, &r) ||
            r.status != SALT_TEXT_TOKEN_COMMITTED || r.result_position != (uint32_t)g->position)
            return -1;
        g->output[count++] = g->selected;
        if (emit_tokens(g, count - 1, count)) return -1;
    }
    g->decode_ns = salt_manifest_now_ns() - first;
    g->rotation.traffic[1].disk_bytes = disk_delta(middle, disk_counter());
    return count;
}

int gl_generate(void *context) {
    static const SaltTextPrefillOps prompt_ops = {.embed = embed, .attention = attention,
        .feed_forward = ffn, .finish = final, .publish_position = publish_prompt};
    Glimmer *g = context;
    int origin = 0;
#ifdef GL_SESSION_V1
    if (g->session.turns) origin = g->position;
#endif
    g->position = g->start = origin;
    g->tile = g->decoding = 0;
#ifdef GL_INT4
    g->visited = g->quantized_rows = g->local_rows = g->global_rows = 0;
    g->gpu_vision = g->gpu_draft = 0;
#ifdef GL_METAL_GRAPH
    memset(&g->metal.stats, 0, sizeof g->metal.stats);
#endif
#endif
    g->rotation.traffic[0] = g->rotation.traffic[1] = (GlTraffic){0};
#ifdef GL_DRAFT_WALK
    g->rotation.draft_traffic = (GlTraffic){0};
#endif
#ifdef GL_CUDA_GRAPH
    g->cuda.launches = 0;
    for (int i = 0; i < 3; i++) g->cuda.waits[i] = g->cuda.visits[i] = 0;
#endif
    g->device.completed[0] = g->device.completed[1] = 0;
    g->device.waves[0] = g->device.waves[1] = 0;
    if (g->assisted) {
        g->draft->stats = (GlDraftStats){0};
        int first = gl_dflash_window_start(g->count, g->cap);
        if (origin) {
            /* [first,context_end) already has draft K/V. Only pending tap
             * rows still inside the next proposal window need carrying.
             * On Metal, a suffix large enough to reuse the draft K/V plane
             * as branch scratch has already displaced all old draft rows. */
            int old = g->draft->context_end;
            if (old < 0 || old > origin || origin - old >= WINDOW) return -1;
            if (first < old) first = old;
            if (first > old && first < origin)
                memmove(g->draft->features, g->draft->features + (size_t)(first - old)*DF_INPUT,
                        (size_t)(origin - first)*DF_INPUT*sizeof(float));
        }
        g->draft->context_end = first;
    }
    g->prefill.transition_generation = ++g->generation;
    int64_t before = disk_counter();
    uint64_t t = salt_manifest_now_ns();
    if (salt_text_prefill_execute(&g->prefill, &prompt_ops, g, origin, GL_PROMPT(g) + origin,
                                  g->count - origin, g->logits)) return -1;
    uint64_t first = salt_manifest_now_ns();
    g->prefill_ns = first - t;
    int64_t middle = disk_counter();
    g->rotation.traffic[0].disk_bytes = disk_delta(before, middle);
    return generate_tail(g, first, middle);
}

#ifdef GL_PREFILL_STAGES
#include "prefill_stages.inc"
#endif
