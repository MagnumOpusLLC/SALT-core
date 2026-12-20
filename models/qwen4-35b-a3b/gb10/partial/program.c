#include "runtime.h"
#include "sha256.h"
unsigned char witness[Q4_MAX_OUTPUT][64];
static int observe(Q4Engine *e, int row, int i) {
    if (!e->proof) return 0;
    if (gpu_observe(e->gpu,e->state,e->logits,row)) return -1;
    return i < 0 || i >= Q4_MAX_OUTPUT || salt_sha256_bytes(e->logits + row * Q4_VOCAB, Q4_VOCAB * sizeof(float), witness[i]) ||
        salt_sha256_bytes(e->state, e->state_plan.total_bytes, witness[i] + 32);
}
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
    for (int t = 0; t < (int)(sizeof e->row / sizeof e->row[0]); t++) e->row[t].transition.ple = &e->row[t].ple;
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
            for (int t = 0; t < (int)(sizeof e->row / sizeof e->row[0]); t++)
                e->row[t].transition.full[layer] = &e->row[t].full[full];
            full++;
            CELL(MODEL_OP, Q4_TOKEN_QSA, SALT_TEXT_TOKEN_CELL_TENTATIVE_WRITE,
                 mixed, branch, Q4_H * sizeof(float));
        } else {
            if (linear >= sizeof e->row[0].linear / sizeof *e->row[0].linear) return -1;
            for (int t = 0; t < (int)(sizeof e->row / sizeof e->row[0]); t++)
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
    e->scratch = (SaltTextPrefillScratch){e->states, e->branches, Q4_BATCH * Q4_W};
    e->prefill = (SaltTextPrefillPlan){.n_layers = Q4_TEXT_LAYERS, .hidden = Q4_W,
        .max_batch = Q4_BATCH, .scratch = &e->scratch,
        .resource_policy = SALT_TEXT_RELEASE_PER_LAYER};
    return salt_text_token_program_compile(&e->program, &desc, e->cells, sizeof e->cells);
}

/* The shared branch is already encoded in the graph. No CUDA calls from
 * its host node; the existing persistent readers own disjoint destinations. */
static int shared_encoded(void *ctx) { (void)ctx; return 0; }
static int read_misses(void *ctx, uint32_t l, uint32_t count,
        const uint32_t *ids, const uint64_t *offsets, const uint64_t *ready) {
    Q4DecodeReadWork work = {ctx, shared_encoded, NULL};
    (void)ready;
    return q4_rotation_read_many(&work, l, count, ids, offsets);
}

int q4_input_rows(void *owner, const int *ids, int n, int previous,
                  Q4TokenRowSeat *tokens, Q4PleRowSeat (*ple)[Q4_PLE_TABLES]) {
    Q4Engine *e = owner;
    if (previous < 0 || previous > Q4_BATCH || n < 1 || n > Q4_BATCH) return -1;
    if (previous) e->hashes[0] = e->hashes[previous];
    else q4_ple_history_reset(&e->hash, e->hashes);
    for (int i = 0; i < n; i++) {
        uint64_t rows[Q4_PLE_TABLES];
        e->hashes[i+1] = e->hashes[i];
        if (q4_ple_hash_step(&e->hash, &e->hashes[i+1], ids[i], rows) ||
            q4_bin_read_embedding_row(&e->bin, &e->source, ids[i], tokens+i) ||
            q4_bin_read_ple_rows(&e->bin, &e->source, rows, ple[i])) return -1;
    }
    return 0;
}

int q4_input_draft(void *owner, int id, Q4TokenRowSeat *row) {
    Q4Engine *e = owner;
    return q4_bin_read_embedding_row(&e->bin, &e->source, id, row);
}

static int begin_layer(Q4Engine *e, unsigned l) {
    Q4PrefillRotation *r = &e->rotation;
    const Q4ExpertSlotPlan *p = &e->slots;
    if (!l) {
        if (e->prefill_active && q4_expert_begin_prefill(&e->experts,p)) return -1;
        if (q4_prefill_rotation_reset(r,e->prefill_active ? e->batch*Q4_K : 0)) return -1;
    } else if (q4_prefill_rotation_complete(r,l-1)) return -1;
    if (q4_prefill_rotation_load(r,&e->bin,&e->source,p,e->arena,r->arena_bytes,
            Q4_PROCESS_LIMIT_BYTES,l) || q4_prefill_rotation_wait(r,l)) return -1;
    return 0;
}

void q4_service_dense(void *arg) {
    SeatJob *j = arg;
    j->failed = begin_layer(j->owner, j->layer);
}

static int serve_union(Q4Engine *e, SeatJob *j) {
    Q4PrefillRotation *r = &e->rotation;
    const Q4ExpertSlotPlan *p = &e->slots;
    unsigned l = j->layer, seen[256] = {0}, count = 0;
    int32_t ids[256];
    uint64_t offsets[256];
    Q4DecodeLayerResidency *res = &e->experts.layer[l];
    if (l < r->retained_layers ? begin_layer(e,l) : j->failed) return -1;
    for (int row=0;row<e->batch;row++) for (int rank=0;rank<Q4_K;rank++) {
        unsigned id = j->choice[row].expert[rank];
        if (id>=256) return -1;
        if (!seen[id]++) ids[count++] = (int32_t)id;
    }
    j->count=count;
    if (!e->prefill_active) {
        if (q4_decode_residency_acquire_union(p,l,ids,count,p->arena_bytes,res,
                offsets,&j->misses,read_misses,r)) return -1;
        for (unsigned i=0;i<count;i++) j->offset[ids[i]]=offsets[i];
    } else {
        /* Reuse persistent hits. Seed vacant non-bank seats, then serve
         * every remaining ID from the corresponding rotating bank. */
        unsigned active[256], dest[256], n=0, cursor=0;
        for (unsigned k=0;k<p->decode_seats_per_layer;k++) {
            int id=res->expert[k];
            if (id<0 || !seen[id]) continue;
            if (q4_expert_decode_offset(p,l,k,&j->offset[id])) return -1;
            seen[id]=0;
        }
        for (unsigned id=0;id<256;id++) if (seen[id]) {
            active[n]=id; offsets[n]=UINT64_MAX; dest[n]=256;
            while (cursor<p->decode_seats_per_layer) {
                unsigned k=cursor++;
                uint64_t off;
                if (q4_expert_decode_offset(p,l,k,&off)) return -1;
                if (off<p->prefill_bank_offset[1]+p->prefill_bank_bytes || res->expert[k]>=0) continue;
                offsets[n]=off; dest[n]=k; break;
            }
            n++;
        }
        if (n && q4_prefill_rotation_misses(r,l,n,active,offsets,NULL)) return -1;
        j->misses=n;
        for (unsigned i=0;i<n;i++) {
            unsigned id=active[i];
            if (dest[i]<256) {
                res->expert[dest[i]]=(int32_t)id;
                j->offset[id]=offsets[i];
                e->seeded++;
            } else if (q4_expert_prefill_offset(p,l,id,&j->offset[id])) return -1;
        }
        e->reused+=count-n;
    }
    return 0;
}

void q4_service_seats(void *arg) {
    SeatJob *j=arg;
    j->start=salt_manifest_now_ns();
    j->failed=serve_union(j->owner,j);
    j->end=salt_manifest_now_ns();
}

static int complete(Q4Engine *e) {
    Done d;
    uint64_t t = salt_manifest_now_ns();
    if (gpu_complete(e->gpu, e->prefill_active, &d) || d.error ||
        d.rows != (unsigned)e->batch || d.position != e->position + d.rows ||
        d.delta != 30 || d.attention != 10 || d.ple != 1 || d.mix != 81 ||
        d.layers != Q4_TEXT_LAYERS) return -1;
    if (q4_prefill_rotation_complete(&e->rotation,d.layers-1)) return -1;
    uint64_t end = salt_manifest_now_ns();
    salt_manifest_record(e->prefill_active ? SALT_MANIFEST_EVENT_CUDA_WAIT : SALT_MANIFEST_EVENT_CUDA_GRAPH,
        0, 0, 0, d.rows, UINT32_MAX, 92, 0, t, end, e->generation,
        e->prefill_active ? d.layers : e->graph_nodes);
    for (unsigned i=0; i<d.layers; i++) {
        if (d.unique[i]<Q4_K || d.unique[i]>Q4_ROUTED_EXPERTS || d.unique[i]>d.rows*Q4_K) return -1;
        const SeatJob *j=gpu_jobs(e->gpu)+i;
        if (j->failed || j->count!=d.unique[i] || j->misses>j->count || j->end<j->start) return -1;
        if (!e->prefill_active) e->misses+=j->misses;
        salt_manifest_record(SALT_MANIFEST_EVENT_RESOURCE, 0, 0, 0, d.unique[i], i,
            SALT_TEXT_TOKEN_EXPERT_RESOURCE_CHECK, 0, j->start, j->end,
            e->generation, j->misses*e->slots.expert_bytes);
    }
    e->layers_done=d.layers;
    int outputs=e->prefill_active?1:e->batch;
    for(int i=0;i<outputs;i++){
        if((unsigned)d.selected[i]>=Q4_VOCAB)return -1;
        e->predictions[i]=d.selected[i];
    }
    if(outputs==1)e->selected=d.selected[0];
    return 0;
}

static int extent(Q4Engine *e, uint32_t end) {
    if (end > e->program.cell_count || end <= e->cursor) return -1;
    while (e->cursor < end) {
        const SaltTextTokenCell *c = &e->program.cells[e->cursor];
        uint64_t start = salt_manifest_now_ns();
        int rc = gpu_encode(e->gpu, c, e->batch);
        salt_manifest_record(SALT_MANIFEST_EVENT_SUBMIT, salt_manifest_current_execution(),
            salt_manifest_current_phase(), e->cursor, 1, (uint32_t)c->layer,
            c->kind, rc, start, salt_manifest_now_ns(), e->generation,
            c->destination_bytes);
        if (rc) return -1;
        e->cursor++;
    }
    return 0;
}

static int embed(void *ctx, const int *ids, int batch, float *states) {
    Q4Engine *e = ctx;
    if (e->states != states || e->batch != batch || e->tokens != ids ||
        gpu_input(e->gpu, ids, batch, e->position, 1)) return -1;
    return extent(e, 2);
}

static int attention(void *ctx, int l, int pos, int n, const float *x, float *y) {
    Q4Engine *e = ctx;
    if (pos != (int)e->position || n != e->batch || x != e->states || y != e->branches) return -1;
    return extent(e, e->attention_end[l]);
}

static int ffn(void *ctx, int l, int pos, int n, const float *x, float *y) {
    Q4Engine *e = ctx;
    if (pos != (int)e->position || n != e->batch || x != e->branches || y != e->states) return -1;
    return extent(e, e->layer_end[l]);
}

static int finish_prompt(void *ctx, const float *last, float *logits) {
    Q4Engine *e = ctx;
    if (last != e->states + (e->batch - 1) * Q4_W || logits != e->logits) return -1;
    return extent(e, e->program.cell_count) || complete(e);
}

static int publish_prompt(void *ctx, int position) {
    Q4Engine *e = ctx;
    if (position != (int)e->position + e->batch || e->layers_done != Q4_TEXT_LAYERS ||
        e->cursor != e->program.cell_count) return -1;
    if (gpu_publish(e->gpu, 1)) return -1;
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
    return gpu_input(e->gpu, e->tokens, 1, e->position, 0);
}

static SaltTextTokenCellResult cell(void *ctx, const SaltTextTokenProgram *program,
        const SaltTextTokenExecution *x, const SaltTextTokenCell *c, uint32_t index) {
    Q4Engine *e = ctx;
    if (e->cursor != index || c != &program->cells[index] ||
        e->position != x->source_position || program != &e->program)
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
    return e->position == x->source_position && e->cursor == program->cell_count ? complete(e) : -1;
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
    if (program != &e->program || e->layers_done != Q4_TEXT_LAYERS ||
        x->source_position != e->position || position != e->position + 1) return -1;
    if (gpu_publish(e->gpu, 1)) return -1;
    e->position = position;
    return 0;
}

static int terminal(const Q4Engine *e, int token) {
    return (uint32_t)token == e->config.eos_token || token == 248046;
}

/* Score parallel masked rows, walk one conditional path; only the target owns acceptance. */
static int propose(Q4Engine *e, int remaining, int opening, uint32_t *short_until) {
    int rows = remaining < Q4_SPEC_WIDTH ? remaining : Q4_SPEC_WIDTH;
    if (rows < 2) return 1;
    e->candidates[0] = e->selected;
    for (int i = 1; i < rows; i++) e->candidates[i] = -1;
    uint64_t begin_ns = salt_manifest_now_ns();
    int raw = rows;
    int confident = gpu_dflash(e->gpu, e->selected, e->position, rows - 1, &e->candidates[1]);
    if (confident < 2 || confident > raw) return -1;
    /* A weak opening with a predicted stop has a short amortization window.
     * The stop is a width hint only; expire it at the predicted boundary. */
    if (rows > 4 && confident < 4) {
        rows = 4;
        for (int i = 2; opening && i < raw; i++) {
            if (!terminal(e, e->candidates[i])) continue;
            *short_until = e->position + (uint32_t)i;
            rows = 2;
            break;
        }
    }
    for (int i = 2; i < rows; i++)
        if (terminal(e, e->candidates[i])) { rows = i; break; }
    uint64_t end_ns = salt_manifest_now_ns();
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE,
        e->position, confident, UINT32_MAX, 95, 0, end_ns, end_ns, raw, rows);
    if (opening && *short_until) {
        uint32_t offset = *short_until - e->position;
        salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE,
            e->position, offset, UINT32_MAX, 96, 0, end_ns, end_ns,
            *short_until, e->candidates[offset]);
    }
    for (int i = 1; i < rows; i++)
        salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE,
            e->position, i, UINT32_MAX, i == 1 ? 93 : 94, 0,
            i == 1 ? begin_ns : end_ns, end_ns, e->candidates[i-1], e->candidates[i]);
    return rows;
}

/* The pending root was already selected. Each later input is authorized by
 * the preceding TARGET row. Its first mismatch is the new pending token. */
static int verify_block(Q4Engine *e, int rows, int *out, int count) {
    uint32_t source = e->position;
    if (rows < 2 || rows > Q4_SPEC_WIDTH || source + rows > Q4_CONTEXT ||
        e->candidates[0] != e->selected || e->prefill_active) return -1;
    e->tokens = e->candidates;
    e->batch = rows;
    e->layers_done = e->cursor = 0;
    uint32_t run = salt_manifest_execution_begin(SALT_MANIFEST_PHASE_TARGET,
        ++e->generation, source, rows, rows, SALT_MANIFEST_BACKEND_GPU);
    int rc = -1, used = 0;
    if (gpu_input(e->gpu, e->tokens, rows, source, 0) || complete(e)) goto done;
    used = 1;
    while (used < rows && !terminal(e, e->predictions[used - 1]) &&
           e->tokens[used] == e->predictions[used - 1]) used++;
    if (gpu_publish(e->gpu, used)) goto done;
    e->position = source + used;
    e->selected = e->predictions[used - 1];
    for (int i = 0; i < used; i++) {
        if (observe(e, i, count + i)) goto done;
        out[count + i] = e->predictions[i];
    }
    e->blocks++;
    e->verified_rows += rows;
    e->committed_rows += used;
    rc = 0;
done:
    salt_manifest_execution_end_basic(run, rc, e->position, rc ? 0 : used, 1, 1, 0);
    return rc ? -1 : used;
}

int q4_generate(Q4Engine *e, const int *ids, int n, int *out, int cap) {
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
    int rc, count = 0;
    uint32_t short_until = 0;
    int width = 1; /* serial target control; keep bounded build's workspace */
    if (!ids || !out || n < 1 || n > Q4_CONTEXT || cap < 1 || cap > Q4_MAX_OUTPUT || cap > Q4_CONTEXT - n) return -1;
    e->reused = e->seeded = e->prefetched = e->corrections = 0;
    e->misses = e->position = e->layers_done = e->cursor = 0;
    e->blocks = e->verified_rows = e->committed_rows = 0;
    e->tokens = ids;
    e->batch = n;
    e->prefill_active = 1;
    e->prefill.transition_generation = ++e->generation;
    start = salt_manifest_now_ns();
    run = salt_manifest_execution_begin(SALT_MANIFEST_PHASE_PREFILL,
        e->generation, 0, n, 1, SALT_MANIFEST_BACKEND_GPU);
    for (int offset = 0; offset < n; offset += Q4_BATCH) {
        e->batch = n - offset < Q4_BATCH ? n - offset : Q4_BATCH;
        e->tokens = ids + offset;
        e->layers_done = e->cursor = 0;
        rc = salt_text_prefill_execute(&e->prefill, &prompt_ops, e, offset,
                                       e->tokens, e->batch, e->logits);
        if (rc) break;
        /* Consume committed taps before the next batch reuses feature storage. */
        if (width > 1 && e->position < (uint32_t)n && gpu_dflash(e->gpu, e->selected,
                (int)e->position, 0, NULL)) { rc = -1; break; }
    }
    end = salt_manifest_now_ns();
    salt_manifest_execution_end_basic(run, rc, e->position, rc ? 0 : n, 1, 1, 0);
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, run, SALT_MANIFEST_PHASE_PREFILL,
        0, n, UINT32_MAX, 0, rc, start, end, e->generation, e->layers_done);
    if (rc || e->position != (uint32_t)n) return -1;
    e->prefill_ns = end - start;
    e->prefill_layers = e->layers_done;
    e->prefill_active = 0;
    start = end;
    if (observe(e, 0, count)) return -1;
    out[count++] = e->selected;
    while (count < cap && !terminal(e, e->selected)) {
        SaltTextTokenResult result;
        int left = cap - count;
        int rows = propose(e, left < width ? left : width, count == 1, &short_until);
        if (rows < 1) return -1;
        if (rows > 1) {
            int accepted = verify_block(e, rows, out, count);
            if (accepted < 1) return -1;
            /* Only verified progress advances the request past a draft horizon. */
            width = accepted == rows && e->position >= short_until ? Q4_SPEC_WIDTH : 2;
            /* Count accepted extra IDs, never roots. Narrow while recovery is weak;
             * fully accepted pairs can earn wide proposals again. */
            if (e->blocks >= 8 && 20 * (e->committed_rows - e->blocks) <
                                  9 * (e->verified_rows - e->blocks)) width = 2;
            count += accepted;
            continue;
        }
        SaltTextTokenExecution x = {++e->generation, e->position, e->selected};
        if (salt_text_token_execute(&e->program, &executor, &x, &result) ||
            result.status != SALT_TEXT_TOKEN_COMMITTED ||
            result.result_position != e->position) return -1;
        if (observe(e, 0, count)) return -1;
        out[count++] = e->selected;
    }
    end = salt_manifest_now_ns();
    e->decode_ns = end - start;
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE,
        n, count, UINT32_MAX, 0, 0, start, end, e->generation, count - 1);
    return count;
}
