#include "runtime.h"
#include "sha256.h"
#include "salt/manifest.h"
#include "salt/sampling.h"
#include "salt/text_verify.h"
#include <stddef.h>
#include <string.h>

/* One operation order for the prompt, single token and causal target block. */
int q4_compile(Q4Engine *e) {
    SaltTextTokenCell cells[Q4_TOKEN_MAX_CELLS];
    uint32_t n = 0, linear = 0, full = 0;
    int layer = -1;
#define CELL(kind_, unit_, flags_, src_, dst_, bytes_) do { \
    if (n >= Q4_TOKEN_MAX_CELLS) return -1; \
    cells[n] = (SaltTextTokenCell){SALT_TEXT_TOKEN_##kind_, layer, unit_, \
        (int)n - 1, n + 1, flags_, offsetof(Q4Engine, src_), \
        offsetof(Q4Engine, dst_), bytes_}; \
    n++; \
} while (0)
#define MODEL(op, src, dst, width) \
    CELL(MODEL_OP, Q4_TOKEN_##op, 0, src, dst, (width) * sizeof(float))
    CELL(EMBED, 0, 0, token, mixed, Q4_H * sizeof(float));
    MODEL(HYPER_EXPAND, mixed, states, Q4_W);
    for (int t = 0; t < Q4_SPEC_WIDTH; t++) e->row[t].transition.ple = &e->row[t].ple;
    for (layer = 0; layer < (int)Q4_TEXT_LAYERS; layer++) {
        int ple = layer + 1 == (int)e->config.ple_layer;
        CELL(LAYER_ATTENTION_PARENT, 0, 0, states, states, 0);
        if (ple) {
            CELL(MODEL_OP, Q4_TOKEN_PLE, SALT_TEXT_TOKEN_CELL_TENTATIVE_WRITE,
                 states, augmented, Q4_W * sizeof(float));
            MODEL(ATTENTION_MIX, augmented, mixed, Q4_H);
        } else {
            MODEL(ATTENTION_MIX, states, mixed, Q4_H);
        }
        if (e->config.full_attention[layer]) {
            if (full >= sizeof e->row[0].full / sizeof *e->row[0].full) return -1;
            for (int t = 0; t < Q4_SPEC_WIDTH; t++)
                e->row[t].transition.full[layer] = &e->row[t].full[full];
            full++;
            CELL(MODEL_OP, Q4_TOKEN_QSA, SALT_TEXT_TOKEN_CELL_TENTATIVE_WRITE,
                 mixed, branch, Q4_H * sizeof(float));
        } else {
            if (linear >= sizeof e->row[0].linear / sizeof *e->row[0].linear) return -1;
            for (int t = 0; t < Q4_SPEC_WIDTH; t++)
                e->row[t].transition.linear[layer] = &e->row[t].linear[linear];
            linear++;
            CELL(MODEL_OP, Q4_TOKEN_DELTA_NET, SALT_TEXT_TOKEN_CELL_TENTATIVE_WRITE,
                 mixed, branch, Q4_H * sizeof(float));
        }
        MODEL(ATTENTION_INJECT, branch, branches, Q4_W);
        e->attention_end[layer] = n;
        CELL(LAYER_FEED_FORWARD_PARENT, 0, 0, branches, branches, 0);
        MODEL(MOE_MIX, branches, mixed, Q4_H);
        CELL(ROUTER, 0, 0, mixed, work.moe.scores, Q4_ROUTED_EXPERTS * sizeof(float));
        CELL(TOPK, 0, 0, work.moe.scores, work.moe.choices, sizeof(Q4RouterChoice));
        CELL(EXPERT_RESOURCE_CHECK, 0, SALT_TEXT_TOKEN_CELL_RESOURCE_CHECK,
             work.moe.choices, work.moe.offset, sizeof e->work.moe.offset);
        CELL(EXPERT_GATE_UP, 0, 0, mixed, work.moe.gate, Q4_K * Q4_F * sizeof(float));
        CELL(EXPERT_ACTIVATION, 0, 0, work.moe.gate, work.moe.gate,
             Q4_K * Q4_F * sizeof(float));
        CELL(EXPERT_DOWN, 0, 0, work.moe.gate, work.moe.output, Q4_K * Q4_H * sizeof(float));
        CELL(EXPERT_COMBINE, 0, 0, work.moe.output, branch, Q4_H * sizeof(float));
        MODEL(MOE_INJECT, branch, states, Q4_W);
        e->layer_end[layer] = n;
    }
    layer = -1;
    MODEL(FINAL_MIX, states, mixed, Q4_H);
    CELL(HEAD, 0, 0, mixed, logits, Q4_VOCAB * sizeof(float));
    CELL(FINALIZE, 0, 0, logits, selected, sizeof e->selected);
#undef MODEL
#undef CELL
    if (n != Q4_TOKEN_CELL_COUNT) return -1;
    SaltTextTokenProgramDesc desc = {cells, n, Q4_TEXT_LAYERS, 0};
    e->scratch = (SaltTextPrefillScratch){e->states, e->branches, Q4_WALK_ROWS * Q4_W};
    e->prefill = (SaltTextPrefillPlan){.n_layers = Q4_TEXT_LAYERS, .hidden = Q4_W,
        .max_batch = Q4_WALK_ROWS, .scratch = &e->scratch,
        .resource_policy = SALT_TEXT_RELEASE_PER_LAYER};
    return salt_text_token_program_compile(&e->program, &desc, e->cells, sizeof e->cells);
}

static int load_bank(Q4Engine *e, unsigned layer) {
    return q4_prefill_rotation_load(&e->rotation, &e->bin, &e->source, &e->slots,
        e->arena, e->rotation.weight_bytes, Q4_PROCESS_LIMIT_BYTES, layer);
}

static int operation(Q4Engine *e, const SaltTextTokenCell *c) {
    static const SaltSamplerConfig greedy = {.abi = SALT_SAMPLER_GREEDY_V1};
    int l = c->layer;
    float *states = e->states + (size_t)q4_tile_offset(e) * Q4_W;
    float *branches = e->branches + (size_t)q4_tile_offset(e) * Q4_W;
    if (l >= 0 && (uint32_t)l != e->layers_done) return -1;
    switch (c->kind) {
    case SALT_TEXT_TOKEN_EMBED:
        for (int i = 0; i < e->batch; i++)
            if (q4_embedding_decode_token(&e->bin, &e->source, e->tokens[i],
                    &e->token_row, e->mixed + i * Q4_H, Q4_H)) return -1;
        return 0;
    case SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT:
        e->layer = l;
        if (q4_tile_offset(e)) return 0;
        if (q4_prefill_rotation_wait(&e->rotation, l)) return -1;
        if (Q4_WHOLE_PROMPT && e->prefill_active) return 0;
        return (unsigned)l + 1 < Q4_TEXT_LAYERS ? load_bank(e, l + 1) : 0;
    case SALT_TEXT_TOKEN_LAYER_FEED_FORWARD_PARENT:
        return e->layer == l ? 0 : -1;
    case SALT_TEXT_TOKEN_ROUTER: return q4_route(e);
    case SALT_TEXT_TOKEN_TOPK: return q4_select_experts(e);
    case SALT_TEXT_TOKEN_EXPERT_RESOURCE_CHECK:
        if (e->prefill_active && !e->rotation.routed_prefill) {
            if (Q4_OVERLAP_SHARED && !e->rotation.sparse) {
                /* Grouping uses router IDs and input rows, not the bank.
                 * The shared branch borrows gate/up before their first use. */
                if (q4_group(e) || q4_prefill_shared(e)) return -1;
                return q4_tile_offset(e) ? 0 : q4_prefill_rotation_wait_experts(&e->rotation, l);
            }
            if (!Q4_SPLIT_INPUTS || e->rotation.sparse) {
                if (q4_prefill_rotation_wait_experts(&e->rotation, l)) return -1;
            } else if (q4_prefill_rotation_wait_inputs(&e->rotation, l)) return -1;
        }
        return q4_group(e);
    case SALT_TEXT_TOKEN_EXPERT_GATE_UP:
    case SALT_TEXT_TOKEN_EXPERT_ACTIVATION:
    case SALT_TEXT_TOKEN_EXPERT_DOWN: {
        if (Q4_SPLIT_INPUTS && c->kind == SALT_TEXT_TOKEN_EXPERT_DOWN && e->prefill_active &&
            !e->rotation.routed_prefill && !e->rotation.sparse &&
            q4_prefill_rotation_wait_experts(&e->rotation, l)) return -1;
        int rc = q4_experts(e, c->kind);
        if (c->kind == SALT_TEXT_TOKEN_EXPERT_DOWN) q4_expert_release(&e->lease);
        return rc;
    }
    case SALT_TEXT_TOKEN_EXPERT_COMBINE: return q4_combine(e);
    case SALT_TEXT_TOKEN_HEAD:
        return q4_project(e, &e->source.head, e->prefill_active ? 1 : e->batch,
                          e->mixed, e->logits);
    case SALT_TEXT_TOKEN_FINALIZE:
        if (e->prefill_active || e->batch == 1)
            return salt_sampler_select(&greedy, e->logits, Q4_VOCAB,
                                       e->position + e->batch - 1u, &e->selected);
        for (int t = 0; t < e->batch; t++)
            if (salt_sampler_select(&greedy, e->logits + t * Q4_VOCAB, Q4_VOCAB,
                                    e->position + t, &e->predictions[t])) return -1;
        return 0;
    case SALT_TEXT_TOKEN_MODEL_OP:
        switch (c->unit) {
        case Q4_TOKEN_HYPER_EXPAND:
            for (int i = 0; i < e->batch; i++)
                if (q4_hyper_expand(&e->config, e->mixed + i * Q4_H, Q4_H,
                                    states + i * Q4_W, Q4_W)) return -1;
            return 0;
        case Q4_TOKEN_PLE: return q4_augment(e);
        case Q4_TOKEN_ATTENTION_MIX:
            if (q4_mix(e, &e->source.trunk[l].attention_hyper,
                (unsigned)l + 1 == e->config.ple_layer ? e->augmented : states, 0)) return -1;
#ifdef Q4_DFLASH
            /* Preserve the five target taps until the next draft. */
            if (l >= 20 && l <= 36 && !(l % 4))
                for (int i = 0; i < e->batch; i++)
                    memcpy(e->features + (i * 5 + (l - 20) / 4) * Q4_H,
                           e->mixed + i * Q4_H, Q4_H * sizeof(float));
#endif
            return 0;
        case Q4_TOKEN_DELTA_NET: return q4_delta(e);
        case Q4_TOKEN_QSA: return q4_attention(e);
        case Q4_TOKEN_ATTENTION_INJECT:
            return q4_inject(e, (unsigned)l + 1 == e->config.ple_layer ?
                             e->augmented : states, branches);
        case Q4_TOKEN_MOE_MIX:
            return q4_mix(e, &e->source.trunk[l].mlp_hyper, branches, 0);
        case Q4_TOKEN_MOE_INJECT:
            if (q4_inject(e, branches, states)) return -1;
#if Q4_WHOLE_PROMPT
            if (e->prefill_active && e->tile_offset + e->batch < e->prompt_rows) return 0;
#endif
            if (q4_prefill_rotation_complete(&e->rotation, l) ||
                (Q4_WHOLE_PROMPT && e->prefill_active &&
                 (unsigned)l + Q4_BANKS < Q4_TEXT_LAYERS && load_bank(e, l + Q4_BANKS)) ||
                q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL)) return -1;
            e->layers_done++;
            return 0;
        case Q4_TOKEN_FINAL_MIX:
            if (e->layers_done != Q4_TEXT_LAYERS) return -1;
            return q4_mix(e, &e->source.final_hyper,
                          e->states + (e->prefill_active ? e->batch - 1 : 0) * Q4_W, 1);
        default: return -1;
        }
    default: return -1;
    }
}

static int extent(Q4Engine *e, uint32_t end) {
    if (end > e->program.cell_count || end <= e->cursor) return -1;
    while (e->cursor < end) {
        const SaltTextTokenCell *c = &e->program.cells[e->cursor];
        uint64_t start = salt_manifest_now_ns();
        int rc = operation(e, c);
        salt_manifest_record(SALT_MANIFEST_EVENT_CPU_CELL, salt_manifest_current_execution(),
            salt_manifest_current_phase(), e->cursor,
            Q4_WHOLE_PROMPT && e->prefill_active && e->cursor < e->layer_end[Q4_TEXT_LAYERS - 1]
                ? (uint32_t)e->batch : 1u, (uint32_t)c->layer,
            c->kind, rc, start, salt_manifest_now_ns(), e->generation,
            c->destination_bytes);
        if (rc) return -1;
        e->cursor++;
    }
    return 0;
}

/* The portable driver visits EMBED, then ATTENTION/FFN once per layer.
 * Repeat just that compiled extent across consecutive prompt rows. Its
 * inputs and outputs live in the two prompt planes; all other work is
 * tile-local. Restore the logical extent before finish/publish or failure. */
static int prompt_extent(Q4Engine *e, uint32_t end) {
#if Q4_WHOLE_PROMPT
    const int *ids = e->tokens;
    const uint32_t begin = e->cursor;
    int rc = 0;
    for (int off = 0; off < e->prompt_rows; off += Q4_BATCH) {
        e->tile_offset = off;
        e->tokens = ids + off;
        e->batch = e->prompt_rows - off;
        if (e->batch > Q4_BATCH) e->batch = Q4_BATCH;
        e->cursor = begin;
        rc = extent(e, end);
        if (rc) break;
    }
    e->tokens = ids;
    e->batch = e->prompt_rows;
    e->tile_offset = 0;
    return rc;
#else
    return extent(e, end);
#endif
}

static int embed(void *ctx, const int *ids, int batch, float *states) {
    Q4Engine *e = ctx;
    if (e->states != states || e->batch != batch || e->tokens != ids ||
        load_bank(e, 0)) return -1;
#if Q4_WHOLE_PROMPT
    for (unsigned l = 1; l < Q4_BANKS; ++l)
        if (load_bank(e, l)) return -1;
#endif
    return prompt_extent(e, 2);
}

static int attention(void *ctx, int l, int pos, int n, const float *x, float *y) {
    Q4Engine *e = ctx;
    if (pos != (int)e->position || n != e->batch || x != e->states || y != e->branches) return -1;
    return prompt_extent(e, e->attention_end[l]);
}

static int ffn(void *ctx, int l, int pos, int n, const float *x, float *y) {
    Q4Engine *e = ctx;
    if (pos != (int)e->position || n != e->batch || x != e->branches || y != e->states) return -1;
    return prompt_extent(e, e->layer_end[l]);
}

static int finish_prompt(void *ctx, const float *last, float *logits) {
    Q4Engine *e = ctx;
    if (last != e->states + (e->batch - 1) * Q4_W || logits != e->logits) return -1;
    return extent(e, e->program.cell_count);
}

static int publish_prompt(void *ctx, int position) {
    Q4Engine *e = ctx;
    if (position != (int)e->position + e->batch || e->layers_done != Q4_TEXT_LAYERS ||
        e->cursor != e->program.cell_count) return -1;
    e->position = (uint32_t)position;
    return 0;
}

static int begin(void *ctx, const SaltTextTokenProgram *program,
                 const SaltTextTokenExecution *x) {
    Q4Engine *e = ctx;
    if (program != &e->program || x->source_position != e->position ||
        x->transition_generation != e->generation || e->position >= Q4_CONTEXT ||
        e->prefill_active) return -1;
    e->token = x->input_token_id;
    e->row[0].transition.input_token_id = (uint32_t)e->token;
    e->tokens = &e->token;
    e->batch = 1;
    e->layers_done = e->cursor = 0;
    if (q4_prefill_rotation_reset(&e->rotation, 0)) return -1;
    return load_bank(e, 0);
}

static SaltTextTokenCellResult cell(void *ctx, const SaltTextTokenProgram *program,
        const SaltTextTokenExecution *x, const SaltTextTokenCell *c, uint32_t index) {
    Q4Engine *e = ctx;
    if (e->cursor != index || c != &program->cells[index] ||
        e->position != x->source_position || operation(e, c))
        return SALT_TEXT_TOKEN_CELL_FAILED;
    e->cursor++;
    return SALT_TEXT_TOKEN_CELL_OK;
}

static int barrier(void *ctx, const SaltTextTokenProgram *program,
        const SaltTextTokenExecution *x, const SaltTextTokenCell *c, uint32_t index) {
    Q4Engine *e = ctx;
    return e->position == x->source_position && e->cursor == index + 1 &&
           c == &program->cells[index] ? 0 : -1;
}

static int finish(void *ctx, const SaltTextTokenProgram *program,
                  const SaltTextTokenExecution *x) {
    Q4Engine *e = ctx;
    return e->position == x->source_position && e->layers_done == Q4_TEXT_LAYERS &&
           e->cursor == program->cell_count && e->row[0].ple.ready ? 0 : -1;
}

static int discard(void *ctx, const SaltTextTokenProgram *program,
                   const SaltTextTokenExecution *x, SaltTextTokenStatus status,
                   uint32_t completed) {
    Q4Engine *e = ctx;
    (void)status;
    e->row[0].ple.ready = 0;
    return completed <= program->cell_count && e->position == x->source_position ? 0 : -1;
}

static int publish(void *ctx, const SaltTextTokenProgram *program,
                   const SaltTextTokenExecution *x, uint32_t position) {
    Q4Engine *e = ctx;
    if (finish(ctx, program, x) || position != e->position + 1) return -1;
    return q4_state_token_commit(&e->config, &e->state_plan, e->state,
        e->state_plan.total_bytes, &e->position, &e->row[0].transition);
}

static int terminal(const Q4Engine *e, int token) {
    return (uint32_t)token == e->config.eos_token || token == 248046;
}

#if defined(Q4_MTP) || defined(Q4_DFLASH)
#include "draft.inc"
#else
/* Root was already chosen by the target. The remaining inputs are a
 * contiguous suffix from this request, never ranks of one logit vector. */
static int propose(Q4Engine *e, const int *ids, int n, const int *out, int count,
                   int remaining) {
    uint32_t match;
    int limit = remaining < Q4_SPEC_WIDTH ? remaining : Q4_SPEC_WIDTH;
    if (limit < 2) return 1;
    int rows = salt_text_history_refill_candidates(ids, n, out, count - 1,
        e->selected, Q4_VOCAB, limit, e->candidates, Q4_SPEC_WIDTH, &match);
    if (rows < 1 || rows > limit || e->candidates[0] != e->selected) return -1;
    if (match < 2) return 1;
    for (int i = 1; i < rows; i++)
        if (terminal(e, e->candidates[i])) return i;
    return rows;
}
#endif

static int observe(Q4Engine *e, int row, int i) {
    return i < 0 || i >= Q4_MAX_OUTPUT ||
        salt_sha256_bytes(e->logits + row * Q4_VOCAB, Q4_VOCAB * sizeof(float),
                          e->witness[i]) ||
        salt_sha256_bytes(e->state, e->state_plan.total_bytes, e->witness[i] + 32);
}

/* One traversal, not a sequence of token executions. No live writes until
 * the last cell returns. The output at the first mismatch is the correction;
 * it is not consumed here, just like the final prediction on a full hit. */
static int verify_block(Q4Engine *e, int rows, int *out, int count) {
    uint32_t source = e->position;
    if (rows < 2 || rows > Q4_SPEC_WIDTH || source + rows > Q4_CONTEXT) return -1;
    e->tokens = e->candidates;
    e->batch = rows;
    e->layers_done = e->cursor = 0;
    for (int i = 0; i < rows; i++) {
        e->row[i].ple.ready = 0;
        e->row[i].transition.input_token_id = (uint32_t)e->tokens[i];
    }
    uint32_t run = salt_manifest_execution_begin(SALT_MANIFEST_PHASE_TARGET,
        ++e->generation, source, rows, rows, SALT_MANIFEST_BACKEND_CPU);
    int rc = -1, used = 0;
    if (q4_prefill_rotation_reset(&e->rotation, 0) || load_bank(e, 0) ||
        extent(e, e->program.cell_count) || e->position != source) goto done;
    while (used < rows && e->tokens[used] == e->selected) {
        if (q4_state_token_commit(&e->config, &e->state_plan, e->state,
                e->state_plan.total_bytes, &e->position, &e->row[used].transition))
            goto done;
        e->selected = e->predictions[used];
        if (e->proof && observe(e, used, count + used)) goto done;
        out[used++] = e->selected;
        if (terminal(e, e->selected)) break;
    }
    if (!used || e->position != source + used) goto done;
    e->blocks++;
    e->verified_rows += rows;
    e->committed_rows += used;
    rc = 0;
done:
    for (int i = 0; i < rows; i++) e->row[i].ple.ready = 0;
    salt_manifest_execution_end_basic(run, rc, e->position, used, 1, 1, 0);
    return rc ? -1 : used;
}

typedef struct {
    Q4Engine *engine;
    const int *ids;
    int n, *out, cap;
} Q4Generation;

static int generate_team(void *context) {
    const Q4Generation *call = context;
    Q4Engine *e = call->engine;
    const int *ids = call->ids;
    int n = call->n, *out = call->out, cap = call->cap;
    static const SaltTextPrefillOps prompt_ops = {
        .embed = embed, .attention = attention, .feed_forward = ffn,
        .finish = finish_prompt, .publish_position = publish_prompt
    };
    static const SaltTextTokenExecutorOps token_ops = {
        begin, cell, barrier, finish, discard, publish, NULL
    };
    SaltTextTokenExecutor executor = {&token_ops, e, 0};
    uint32_t run;
    uint64_t start, end;
    int rc = -1, count = 0;
    if (!ids || !out || n < 1 || n > Q4_CONTEXT || cap < 1 || cap > Q4_MAX_OUTPUT ||
        cap > Q4_CONTEXT - n || e->lease.owner) return -1;
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= Q4_VOCAB) return -1;
    /* Only immutable weights survive. No request inherits another's rows. */
    memset(e->state, 0, e->state_plan.total_bytes);
    q4_ple_history_reset(&e->hash, e->hashes);
    if (q4_state_ple_metadata_write(&e->state_plan, e->state,
            e->state_plan.total_bytes, e->hashes, 0, 0)) return -1;
    e->reused = e->seeded = e->prefetched = e->corrections = 0;
    e->misses = e->position = e->layers_done = e->cursor = 0;
    e->blocks = e->verified_rows = e->committed_rows = 0;
#if defined(Q4_MTP) || defined(Q4_DFLASH)
    e->draft_end = e->short_until = 0;
    e->next_width = Q4_SPEC_WIDTH;
#endif
    e->prefill_layers = 0;
    e->indexed_rows = 0;
    e->prefill_active = 1;
    e->prefill.transition_generation = ++e->generation;
    start = salt_manifest_now_ns();
    run = salt_manifest_execution_begin(SALT_MANIFEST_PHASE_PREFILL,
        e->generation, 0, n, 1, SALT_MANIFEST_BACKEND_CPU);
#if Q4_WHOLE_PROMPT
    e->prompt_rows = n;
    e->tile_offset = 0;
#endif
    /* A whole-prompt walk spans the admitted context. Legacy policies
     * continue to start one independent walk per compute chunk. */
    for (int offset = 0; offset < n; offset += Q4_WALK_ROWS) {
        e->batch = n - offset < Q4_WALK_ROWS ? n - offset : Q4_WALK_ROWS;
        e->tokens = ids + offset;
        e->layers_done = e->cursor = 0;
        if (q4_expert_begin_prefill(&e->experts, &e->slots) ||
            q4_prefill_rotation_reset(&e->rotation, (uint32_t)e->batch * Q4_K)) {
            rc = -1;
            break;
        }
        rc = salt_text_prefill_execute(&e->prefill, &prompt_ops, e, offset,
                                       e->tokens, e->batch, e->logits);
        if (rc) break;
        e->prefill_layers += e->rotation.next_complete;
#if defined(Q4_MTP) || defined(Q4_DFLASH)
        /* Consume the committed chunk before its target taps are overwritten.
         * The next prompt ID is known for MTP's shifted embedding. The final
         * chunk stays in place for propose(), just as for a short prompt. */
        if (cap > 2 && offset + e->batch < n) {
            if (e->draft_end != offset || e->position != (uint32_t)(offset + e->batch) ||
                draft_prefix(e, offset, e->batch, ids[offset + e->batch])) {
                rc = -1;
                break;
            }
            e->draft_end = (int)e->position;
        }
#endif
    }
    end = salt_manifest_now_ns();
    salt_manifest_execution_end_basic(run, rc, e->position, rc ? 0 : n, 1, 1, 0);
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, run, SALT_MANIFEST_PHASE_PREFILL,
        0, n, UINT32_MAX, 0, rc, start, end, e->generation, e->prefill_layers);
    if (rc || e->position != (uint32_t)n) return -1;
    e->prefill_ns = end - start;

    e->prefill_active = 0;
    start = end;
    if (e->proof && observe(e, 0, count)) return -1;
    out[count++] = e->selected;
    while (count < cap && !terminal(e, e->selected)) {
        SaltTextTokenResult result;
#if defined(Q4_MTP) || defined(Q4_DFLASH)
        int rows = propose(e, cap - count);
#else
        int rows = propose(e, ids, n, out, count, cap - count);
#endif
        if (rows < 1) return -1;
        if (rows > 1) {
            int accepted = verify_block(e, rows, out + count, count);
            if (accepted < 1) return -1;
#ifdef Q4_DFLASH
            e->next_width = accepted == rows && (int)e->position >= e->short_until
                          ? Q4_SPEC_WIDTH : 2;
#endif
            count += accepted;
            continue;
        }
        SaltTextTokenExecution x = {++e->generation, e->position, e->selected};
        if (salt_text_token_execute(&e->program, &executor, &x, &result) ||
            result.status != SALT_TEXT_TOKEN_COMMITTED ||
            result.result_position != e->position) return -1;
        if (e->proof && observe(e, 0, count)) return -1;
        out[count++] = e->selected;
    }
    end = salt_manifest_now_ns();
    e->decode_ns = end - start;
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE,
        n, count, UINT32_MAX, 0, 0, start, end, e->generation, count - 1);
    return count;
}

int q4_generate(Q4Engine *e, const int *ids, int n, int *out, int cap) {
    /* Worker zero interprets the same program. Nested run_n calls publish
     * synchronous phases to this team, including during selected reads. */
    Q4Generation call = {e, ids, n, out, cap};
    int rc = salt_attn_pool_team_run(&e->pool, generate_team, &call);
    q4_expert_release(&e->lease); /* aborted team, all consumers joined */
    return rc;
}
