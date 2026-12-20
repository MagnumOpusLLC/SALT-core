#include "runtime.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"
#include "salt/manifest.h"
#include <string.h>

static void router_rows(int tid, void *ctx) {
    Q4Engine *e = ctx;
    Q4MoeWork *m = &e->work.moe;
    const uint16_t *router = (const uint16_t *)(const void *)
        e->source.trunk[e->layer].router.data;
    int width = Q4_ROUTED_EXPERTS / Q4_WORKERS;
    int first = tid * width;
    for (int i = 0; i < e->batch; i++)
        salt_bf16_matvec(router + first * Q4_H, width, Q4_H,
                         e->mixed + i * Q4_H, NULL,
                         m->scores + i * Q4_ROUTED_EXPERTS + first);
}

int q4_route(Q4Engine *e) {
    const Q4BinTensor *router = &e->source.trunk[e->layer].router;
    if (!router->data || router->bytes != Q4_ROUTED_EXPERTS * Q4_H * sizeof(uint16_t))
        return -1;
    return q4_parallel(e, router_rows);
}

int q4_select_experts(Q4Engine *e) {
    Q4MoeWork *m = &e->work.moe;
    memset(m->start, 0, sizeof m->start);
    for (int i = 0; i < e->batch; i++) {
        if (q4_router_topk(m->scores + i * Q4_ROUTED_EXPERTS,
                           Q4_ROUTED_EXPERTS, Q4_K, &m->choices[i])) return -1;
        for (int k = 0; k < Q4_K; k++) m->start[m->choices[i].expert[k] + 1]++;
    }
    return 0;
}

static int shared_expert(void *context);

/* The shared projection borrows gate/up first. Then the existing workers
 * can finish protected hits into their final jobs while readers fill misses. */
static int compute_ready(void *context) {
    Q4Engine *e = context;
    Q4MoeWork *m = &e->work.moe;
    if (shared_expert(e)) return -1;
    if (!m->count) return 0;
    uint64_t begin = salt_manifest_now_ns();
    if (q4_experts(e, SALT_TEXT_TOKEN_EXPERT_GATE_UP) ||
        q4_experts(e, SALT_TEXT_TOKEN_EXPERT_ACTIVATION) ||
        q4_experts(e, SALT_TEXT_TOKEN_EXPERT_DOWN)) return -1;
    salt_manifest_record(SALT_MANIFEST_EVENT_EXTENT,
        salt_manifest_current_execution(), salt_manifest_current_phase(),
        0, m->count, e->layer, SALT_TEXT_TOKEN_EXPERT_DOWN, 0,
        begin, salt_manifest_now_ns(), e->generation, SALT_MANIFEST_STAGE_EXPERT_COMPUTE);
    return 0;
}

static int read_misses(void *context, uint32_t layer, uint32_t count,
                       const uint32_t *ids, const uint64_t *destinations,
                       const uint64_t *ready) {
    Q4Engine *e = context;
    Q4MoeWork *m = &e->work.moe;
    Q4DecodeReadWork work = {&e->rotation, compute_ready, e};
    m->count = 0;
    for (unsigned k = 0; k < m->demand_count; k++) {
        if (ready[k] == UINT64_MAX) continue;
        unsigned id = m->demand[k];
        m->offset[id] = ready[k];
        m->active[m->count++] = id;
    }
    if (m->count + count != m->demand_count ||
        q4_rotation_read_many(&work, layer, count, ids, destinations)) return -1;
    /* The ordinary three cells now owe only the just-loaded experts. */
    for (unsigned j = 0; j < count; j++) m->active[j] = ids[j];
    m->count = count;
    return 0;
}

/* A bank holds component planes; retained seats hold one packed expert.
 * Never copy between layouts. Read directly to the final destination. */
static int prefill_group(Q4Engine *e, uint32_t *reads) {
    Q4MoeWork *m = &e->work.moe;
    Q4PrefillRotation *r = &e->rotation;
    Q4DecodeLayerResidency *layer = &e->experts.layer[e->layer];
    const Q4ExpertSlotPlan *p = &e->slots;
    unsigned char *prior = e->experts.previous[e->layer];
    unsigned missing = 0, next = 0;
    if (!q4_tile_offset(e)) memset(prior, 0, Q4_ROUTED_EXPERTS);
    for (unsigned k = 0; k < m->count; k++) {
        unsigned id = m->active[k];
        prior[id] = 1;
        m->offset[id] = UINT64_MAX;
        if (!r->routed_prefill && !r->sparse) continue;
        for (unsigned i = 0; i < p->decode_seats_per_layer; i++) {
            if (layer->expert[i] != (int32_t)id) continue;
            if (q4_expert_decode_offset(p, e->layer, i, &m->offset[id]) ||
                q4_expert_borrow(layer, i, &e->lease)) return -1;
            e->reused++;
            break;
        }
        if (m->offset[id] != UINT64_MAX || (r->sparse && r->hinted[e->layer][id])) continue;
        while (e->experts.retain && next < p->decode_seats_per_layer) {
            uint64_t off;
            unsigned seat = next++;
            if (layer->expert[seat] >= 0 || layer->readers[seat]) continue;
            if (q4_expert_decode_offset(p, e->layer, seat, &off)) return -1;
            if (off < Q4_BANKS * p->prefill_bank_bytes) continue;
            m->offset[id] = off;
            break;
        }
        m->missing[missing] = id;
        m->destination[missing++] = m->offset[id];
    }
    /* The shared branch uses only the dense trunk and mixed inputs. The
     * existing selected join drains all readers even if the branch fails. */
    Q4DecodeReadWork work = {r, shared_expert, e};
    int overlap = Q4_SELECTED_SHARED && r->routed_prefill;
    if (missing) {
        if (q4_prefill_rotation_misses(r, e->layer, missing, m->missing,
                                      m->destination, overlap ? &work : NULL)) return -1;
    } else if (overlap && shared_expert(e)) return -1;
    /* Publish only after every fragment and every reader has joined. */
    for (unsigned k = 0; k < missing; k++) {
        if (m->destination[k] == UINT64_MAX) continue;
        unsigned seat = (unsigned)((m->destination[k] - p->decode_layer_offset[e->layer]) /
                                    p->decode_stride);
        layer->expert[seat] = (int32_t)m->missing[k];
        layer->used_at[seat] = ++layer->clock;
        if (q4_expert_borrow(layer, seat, &e->lease)) return -1;
        e->seeded++;
    }
    unsigned ahead = r->sparse ? r->hint_count[e->layer] :
                     r->routed_prefill ? 0u : Q4_ROUTED_EXPERTS;
    /* One physical bank transfer; later tiles only consume its weights. */
    if (q4_tile_offset(e)) ahead = 0;
    e->prefetched += ahead;
    e->corrections += missing;
    *reads = ahead + missing;
    return 0;
}

int q4_group(Q4Engine *e) {
    Q4MoeWork *m = &e->work.moe;
    uint64_t begin = salt_manifest_now_ns();
    uint32_t misses = 0;
    m->count = 0;
    for (unsigned id = 0; id < Q4_ROUTED_EXPERTS; id++) {
        m->cursor[id] = m->start[id];
        m->start[id + 1] += m->start[id];
        if (m->start[id] == m->start[id + 1]) continue;
        m->active[m->count++] = id;
    }
    if (e->lease.owner || (e->prefill_active && prefill_group(e, &misses))) return -1;
    for (int i = 0; i < e->batch; i++) {
        for (int k = 0; k < Q4_K; k++) {
            unsigned job = m->cursor[m->choices[i].expert[k]]++;
            m->rank_job[i * Q4_K + k] = job;
            if (e->batch > 1)
                memcpy(m->input + job * Q4_H, e->mixed + i * Q4_H,
                       Q4_H * sizeof(float));
        }
    }
    const unsigned selected = m->count;
    if (!e->prefill_active) {
        uint64_t offsets[Q4_SPEC_WIDTH * Q4_K];
        if (e->batch > Q4_SPEC_WIDTH || selected < Q4_K) return -1;
        /* The first packed job identifies each expert's first occurrence.
         * Reserve the entire union before overwriting any live hit. */
        m->demand_count = 0;
        for (int i = 0; i < e->batch; i++)
            for (int k = 0; k < Q4_K; k++) {
                int id = m->choices[i].expert[k];
                if (m->rank_job[i * Q4_K + k] == m->start[id])
                    m->demand[m->demand_count++] = id;
            }
        if (m->demand_count != selected ||
            q4_decode_residency_acquire_union(&e->slots, e->layer, m->demand, selected,
                e->slots.arena_bytes, &e->experts.layer[e->layer], offsets, &misses,
                read_misses, e)) return -1;
        if (!misses && shared_expert(e)) return -1;
        unsigned spilled = 0;
        for (unsigned k = 0; k < selected; k++) {
            m->offset[m->demand[k]] = offsets[k];
            if (Q4_SPILL_SEATS && offsets[k] >= e->slots.spill_offset) {
                /* The existing exclusive group lease spans the down join.
                 * High bits refer to transient seats, never persistent readers. */
                if (spilled == Q4_SPILL_SEATS ||
                    offsets[k] != e->slots.spill_offset + spilled * e->slots.expert_bytes)
                    return -1;
                e->lease.owner = &e->experts.layer[e->layer];
                e->lease.mask |= UINT64_C(1) << (Q4_DECODE_LAYER_SEATS + spilled);
                spilled++;
                continue;
            }
            unsigned seat = (unsigned)((offsets[k] - e->slots.decode_layer_offset[e->layer]) /
                                       e->slots.decode_stride);
            if (q4_expert_borrow(&e->experts.layer[e->layer], seat, &e->lease)) return -1;
        }
        unsigned active = e->slots.decode_seats_per_layer;
        if (spilled != (selected > active ? selected - active : 0u)) return -1;
        if (spilled) salt_manifest_record(SALT_MANIFEST_EVENT_STAGE,
            salt_manifest_current_execution(), salt_manifest_current_phase(),
            active * Q4_TEXT_LAYERS, spilled, e->layer, SALT_MANIFEST_STAGE_EXPERT_FETCH,
            0, begin, salt_manifest_now_ns(), e->generation, spilled * e->slots.expert_bytes);
        e->misses += misses;
    }
    salt_manifest_record(SALT_MANIFEST_EVENT_RESOURCE,
        salt_manifest_current_execution(), salt_manifest_current_phase(),
        0, selected, e->layer, SALT_TEXT_TOKEN_EXPERT_RESOURCE_CHECK, 0,
        begin, salt_manifest_now_ns(), e->generation,
        misses * e->source.expert_bytes);
    return 0;
}

static void activate(float *gate, const float *up, int count) {
    for (int j = 0; j < count; j++) {
        float sigmoid = 1.0f / (1.0f + salt_expf(-gate[j]));
        float silu = gate[j] * sigmoid;
        gate[j] = silu * up[j];
    }
}

Q4Projection q4_expert_projection(const Q4Engine *e, unsigned id, int projection,
                                  int batch, const float *x, float *y) {
    const Q4ExpertSeatSegment *s = e->source.expert_seat[projection];
    const unsigned char *v, *scale, *bias;
    if (e->prefill_active && e->work.moe.offset[id] == UINT64_MAX) {
        /* The bank keeps the bin's expert-major rows inside each component.
         * No readv scatter or repack into individual seats for PREFILL. */
        const Q4BinAffine *a = &e->source.layer[e->layer][projection];
        v = a->values.data + id * s[0].bytes;
        scale = a->scales.data + id * s[1].bytes;
        bias = a->biases.data + id * s[2].bytes;
    } else {
        const unsigned char *seat = e->arena + e->work.moe.offset[id];
        v = seat + s[0].offset;
        scale = seat + s[1].offset;
        bias = seat + s[2].offset;
    }
    return (Q4Projection){
        (const uint32_t *)(const void *)v,
        (const uint16_t *)(const void *)scale,
        (const uint16_t *)(const void *)bias, x, y,
        projection == 2 ? Q4_H : Q4_F, projection == 2 ? Q4_F : Q4_H, batch
    };
}

static int expert_projection(const Q4Engine *e, unsigned id, int tid,
                             int projection, int batch, const float *x, float *y) {
    Q4Projection p = q4_expert_projection(e, id, projection, batch, x, y);
    if (e->batch == 1 && e->work.moe.count == Q4_K) return q4_multiply(&p, 0, p.rows);
    return q4_multiply(&p, p.rows * tid / Q4_WORKERS,
                       p.rows * (tid + 1) / Q4_WORKERS);
}

static void expert_worker(int tid, void *ctx) {
    Q4Engine *e = ctx;
    Q4MoeWork *m = &e->work.moe;
    /* Full B1 owns one expert per worker. Partial B1 waves use the same
     * disjoint output-row split as PREFILL, but only for their active jobs. */
    int whole = e->batch == 1 && m->count == Q4_K;
    if (e->expert_op == SALT_TEXT_TOKEN_EXPERT_ACTIVATION) {
        if (!e->prefill_active && !whole) {
            /* Hits and misses run separately. Never activate another
             * wave's jobs, even when one expert owns multiple rows. */
            for (unsigned j = 0; j < m->count; j++) {
                unsigned id = m->active[j];
                int n = (int)(m->start[id + 1] - m->start[id]) * Q4_F;
                int first = n * tid / Q4_WORKERS;
                unsigned at = m->start[id] * Q4_F + first;
                activate(m->gate + at, m->up + at, n * (tid + 1) / Q4_WORKERS - first);
            }
            return;
        }
        int count = e->batch * Q4_K * Q4_F;
        int first = count * tid / Q4_WORKERS;
        activate(m->gate + first, m->up + first,
                 count * (tid + 1) / Q4_WORKERS - first);
        return;
    }
    for (unsigned j = whole ? (unsigned)tid : 0u; j < m->count;
         j += whole ? Q4_WORKERS : 1) {
        unsigned id = m->active[j], at = m->start[id];
        int batch = (int)(m->start[id + 1] - at);
        const float *x = e->batch == 1 ? e->mixed : m->input + at * Q4_H;
        float *gate = m->gate + at * Q4_F, *up = m->up + at * Q4_F;
        if (e->expert_op == SALT_TEXT_TOKEN_EXPERT_GATE_UP) {
            if (expert_projection(e, id, tid, 0, batch, x, gate) ||
                expert_projection(e, id, tid, 1, batch, x, up)) e->error[tid] = -1;
        } else if (expert_projection(e, id, tid, 2, batch, gate, m->output + at * Q4_H)) {
            e->error[tid] = -1;
        }
        if (e->error[tid]) return;
    }
}

int q4_experts(Q4Engine *e, SaltTextTokenCellKind op) {
    e->expert_op = op;
#if Q4_METAL
    if (q4_use_metal(e) && op != SALT_TEXT_TOKEN_EXPERT_ACTIVATION)
        return q4_metal_experts(e, op);
#endif
    return q4_parallel(e, expert_worker);
}

/* During DECODE the shared expert borrows gate/up before the routed
 * projections. Only shared and shared_weight survive until the combine. */
static int shared_expert(void *context) {
    Q4Engine *e = context;
    uint64_t begin = salt_manifest_now_ns();
    Q4MoeWork *m = &e->work.moe;
    const Q4TrunkLayerSource *w = &e->source.trunk[e->layer];
    int n = e->batch;
    const Q4ProjectionTarget inputs[] = {
        {&w->shared_gate, m->gate}, {&w->shared_up, m->up},
        {&w->shared_expert_gate, m->shared_weight}
    };
    if (q4_project_mixed(e, inputs, 3)) return -1;
    activate(m->gate, m->up, n * Q4_F);
    if (q4_project(e, &w->shared_down, n, m->gate, m->shared)) return -1;
    salt_manifest_record(SALT_MANIFEST_EVENT_EXTENT,
        salt_manifest_current_execution(), salt_manifest_current_phase(),
        0, n, e->layer, SALT_TEXT_TOKEN_EXPERT_COMBINE, Q4_TOKEN_SHARED_EXPERT,
        begin, salt_manifest_now_ns(), e->generation, 0);
    return 0;
}

int q4_prefill_shared(Q4Engine *e) {
    return shared_expert(e);
}

int q4_combine(Q4Engine *e) {
    Q4MoeWork *m = &e->work.moe;
    int n = e->batch;
    int early = e->rotation.routed_prefill ? Q4_SELECTED_SHARED :
                Q4_OVERLAP_SHARED && !e->rotation.sparse;
    if (e->prefill_active && !early && shared_expert(e)) return -1;
    for (int i = 0; i < n; i++) {
        float *out = e->branch + i * Q4_H;
        memset(out, 0, Q4_H * sizeof(float));
        for (int k = 0; k < Q4_K; k++) {
            const float *v = m->output + m->rank_job[i * Q4_K + k] * Q4_H;
            for (int j = 0; j < Q4_H; j++) {
                float term = m->choices[i].weight[k] * v[j];
                out[j] += term;
            }
        }
        float weight = 1.0f / (1.0f + salt_expf(-m->shared_weight[i]));
        for (int j = 0; j < Q4_H; j++) {
            float term = weight * m->shared[i * Q4_H + j];
            out[j] += term;
        }
    }
    return 0;
}
