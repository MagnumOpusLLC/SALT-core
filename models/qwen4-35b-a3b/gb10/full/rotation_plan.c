/* Only unretained dense components rotate. Only PREFILL rotates
 * expert layers; DECODE uses the same space as layer-local selected seats. */
#include "prefill_rotation.h"
#include "memory_plan.h"
#include "decode_residency.h"
#include <string.h>

typedef struct {
    Q4BinTensor *part[Q4_LAYER_PARTS];
    unsigned count;
    size_t bytes;
} Parts;

/* Source offsets need not be naturally aligned. Pack only whole components,
 * in file order, at aligned addresses in the destination bank. */
static int tensor(Parts *p, Q4BinTensor *t) {
    unsigned i = p->count;
    if (i >= Q4_LAYER_PARTS || !t->bytes || t->bytes % sizeof(uint32_t) ||
        t->bytes > SIZE_MAX - p->bytes || t->offset > UINT64_MAX - t->bytes)
        return -1;
    while (i && p->part[i - 1]->offset > t->offset) {
        p->part[i] = p->part[i - 1];
        i--;
    }
    p->part[i] = t;
    p->count++;
    p->bytes += (size_t)t->bytes;
    return 0;
}

static int affine(Parts *p, Q4BinAffine *a) {
    return tensor(p, &a->values) || tensor(p, &a->scales) || tensor(p, &a->biases);
}

static int hyper(Parts *p, Q4HyperSource *h) {
    return tensor(p, &h->norm) || affine(p, &h->mix_up) || affine(p, &h->mix_down);
}

static int dense_parts(Parts *p, Q4TrunkLayerSource *w,
                       const Q4BinTextConfig *cfg, unsigned layer) {
    if (hyper(p, &w->attention_hyper) || hyper(p, &w->mlp_hyper) ||
        tensor(p, &w->router) || affine(p, &w->shared_gate) ||
        affine(p, &w->shared_up) || affine(p, &w->shared_down) ||
        affine(p, &w->shared_expert_gate)) return -1;
    if (cfg->full_attention[layer]) {
        Q4AttentionSource *a = &w->attention;
        if (affine(p, &a->q) || affine(p, &a->k) || affine(p, &a->v) ||
            affine(p, &a->output) || affine(p, &a->index_qk) ||
            tensor(p, &a->q_norm) || tensor(p, &a->k_norm) ||
            tensor(p, &a->index_q_norm) || tensor(p, &a->index_k_norm)) return -1;
    } else {
        Q4DeltaSource *d = &w->delta;
        if (affine(p, &d->a) || affine(p, &d->b) || affine(p, &d->qkv) ||
            affine(p, &d->z) || affine(p, &d->output) || tensor(p, &d->a_log) ||
            tensor(p, &d->dt_bias) || tensor(p, &d->conv) || tensor(p, &d->norm))
            return -1;
    }
    if (layer + 1 == cfg->ple_layer) {
        Q4PleBlockSource *b = &w->ple;
        if (affine(p, &b->key) || affine(p, &b->value) || tensor(p, &b->conv) ||
            tensor(p, &b->norm_conv) || tensor(p, &b->norm_key) ||
            tensor(p, &b->norm_query)) return -1;
    }
    return 0;
}

/* Keep small components everywhere. Retain whole additional layers in
 * traversal order so each retained layer removes a reader submission. */
static int split_dense(Parts *rolling, Parts *fixed, Q4TrunkLayerSource *w,
                       const Q4BinTextConfig *cfg, unsigned layer, unsigned prefix) {
    Parts all = {0};
    if (dense_parts(&all, w, cfg, layer)) return -1;
    for (unsigned i = 0; i < all.count; i++) {
        Q4BinTensor *t = all.part[i];
        if ((i && all.part[i - 1]->offset + all.part[i - 1]->bytes > t->offset) ||
            tensor(layer < prefix || t->bytes <= 256u * 1024u ? fixed : rolling, t))
            return -1;
    }
    return fixed->bytes ? 0 : -1;
}

int q4_rotation_layout(Q4PrefillRotation *r, Q4BinSourceBook *s,
                       const Q4BinTextConfig *cfg, uint64_t weight_budget,
                       int dense_first, Q4ExpertSlotPlan *slots) {
    Parts terminal = {0}, embedding = {0};
    size_t large[Q4_TEXT_LAYERS], total, rolling = 0, stride = 0;
    if (!r || r->started || !s || !cfg || cfg->layers != Q4_TEXT_LAYERS ||
        !slots || !weight_budget || weight_budget >= Q4_PROCESS_LIMIT_BYTES ||
        weight_budget > SIZE_MAX || affine(&terminal, &s->head) ||
        hyper(&terminal, &s->final_hyper) || affine(&embedding, &s->embedding) ||
        embedding.bytes > SIZE_MAX - terminal.bytes) return -1;
    total = terminal.bytes + embedding.bytes;
    for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
        Parts dense = {0}, fixed = {0};
        if (split_dense(&dense, &fixed, &s->trunk[l], cfg, l, 0) ||
            fixed.bytes > SIZE_MAX - total ||
            dense.bytes > SIZE_MAX - total - fixed.bytes) return -1;
        large[l] = dense.bytes;
        total += dense.bytes + fixed.bytes;
    }
    if (total != s->text_source_bytes) return -1;
    if (!dense_first || total > weight_budget || s->ple_source_bytes > weight_budget - total ||
        q4_expert_slot_plan_init(s, Q4_ROUTED_EXPERTS,
            weight_budget - total - s->ple_source_bytes, slots)) return -1;
    r->retained_layers = Q4_TEXT_LAYERS;
    r->retained_bytes = total - embedding.bytes - terminal.bytes;
    r->terminal_bytes = terminal.bytes;
    r->weight_bytes = slots->arena_bytes + total + s->ple_source_bytes;
    return 0;
    /* Starting with no rolling banks matters: retaining the final layers
     * can cost less than retaining a shorter prefix plus two large banks.
     * Each feasible prefix already pays the full disjoint TARGET union and
     * both PREFILL banks (one shared arena). Spend the rest on whole seats. */
    for (unsigned prefix = Q4_TEXT_LAYERS; ; prefix--) {
        size_t fixed = total - embedding.bytes - rolling; /* includes head */
        if ((dense_first || !prefix) && fixed <= weight_budget &&
            stride <= (weight_budget - fixed) / 2u) {
            size_t trunk = fixed + 2u * stride;
            for (unsigned n = Q4_DECODE_LAYER_SEATS; n >= 8u * Q4_SPEC_WIDTH; n--) {
                if (q4_expert_slot_plan_init(s, n, weight_budget - trunk, slots)) continue;
                r->retained_layers = prefix;
                r->rolling_bytes = rolling;
                r->trunk_stride = stride;
                r->retained_bytes = fixed - terminal.bytes;
                r->terminal_bytes = terminal.bytes;
                r->weight_bytes = (size_t)slots->arena_bytes + trunk;
                return 0;
            }
        }
        if (!prefix) return -1;
        rolling += large[prefix - 1u];
        if (large[prefix - 1u] > stride) stride = large[prefix - 1u];
    }
}

/* Claimable expert slices still have immutable, disjoint destinations.
 * Coalesce only contiguous source/destination pairs. Dense work retains
 * its fixed worker partition; expert streams split at 8 MiB boundaries. */
static int bind_parts(const Q4Bin *bin, const Parts *p, Q4ReadPlan *plan,
                      unsigned char *base, size_t capacity, int experts) {
    size_t at = 0, within = 0;
    unsigned part = 0, n = 0;
    if (!p->bytes || p->bytes > capacity || (uintptr_t)base % sizeof(uint32_t))
        return -1;
    for (unsigned i = 0; i < p->count; i++) {
        Q4BinTensor *t = p->part[i];
        if (t->offset > bin->payload_end || t->bytes > bin->payload_end - t->offset ||
            (i && p->part[i - 1]->offset + p->part[i - 1]->bytes > t->offset))
            return -1;
        t->data = base + at;
        at += (size_t)t->bytes;
    }
    at = 0;
    for (unsigned w = 0; w < Q4_PREFILL_READERS; w++) {
        size_t end = p->bytes / Q4_PREFILL_READERS * (w + 1u);
        if (w + 1u == Q4_PREFILL_READERS) end = p->bytes;
        plan->first[w] = n;
        while (at < end) {
            if (part >= p->count) return -1;
            const Q4BinTensor *t = p->part[part];
            size_t take = (size_t)t->bytes - within;
            if (take > end - at) take = end - at;
            const size_t chunk = 8u * 1024u * 1024u;
            if (experts && take > chunk - at % chunk) take = chunk - at % chunk;
            if (n > plan->first[w] && (!experts || at % chunk) &&
                    plan->slices[n - 1].offset +
                    plan->slices[n - 1].bytes == t->offset + within) {
                plan->slices[n - 1].bytes += take;
            } else {
                if (n >= Q4_LAYER_PARTS + Q4_PREFILL_READERS) return -1;
                plan->slices[n++] = (Q4ReadSlice){t->offset + within, take, base + at};
            }
            at += take;
            within += take;
            if (within == t->bytes) { part++; within = 0; }
        }
    }
    plan->first[Q4_PREFILL_READERS] = n;
    return part == p->count && !within ? 0 : -1;
}

/* Stable partition of existing claims only. A slice spanning more than
 * one plane must be in the early set if either input consumes any byte. */
static unsigned order_expert_reads(Q4ReadPlan *p, const Q4BinAffine *a) {
    unsigned early = 0;
    for (unsigned i = 0; i < p->first[Q4_PREFILL_READERS]; i++) {
        Q4ReadSlice s = p->slices[i];
        int input = 0;
        for (int j = 0; j < 2; j++) {
            const Q4BinTensor *t[] = {&a[j].values, &a[j].scales, &a[j].biases};
            for (int k = 0; k < 3; k++)
                if (s.offset < t[k]->offset + t[k]->bytes &&
                    t[k]->offset < s.offset + s.bytes) input = 1;
        }
        if (!input) continue;
        if (i != early) memmove(p->slices + early + 1, p->slices + early,
                                (i - early) * sizeof s);
        p->slices[early++] = s;
    }
    return early;
}

static int bind_fixed(const Q4Bin *bin, const Parts *p, unsigned char *base) {
    Q4ReadPlan plan;
    if (bind_parts(bin, p, &plan, base, p->bytes, 0)) return -1;
    for (unsigned i = 0; i < plan.first[Q4_PREFILL_READERS]; i++) {
        const Q4ReadSlice *slice = &plan.slices[i];
        if (q4_bin_read_slice(bin, slice->offset, slice->bytes, slice->dst) ||
            q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL)) return -1;
    }
    return 0;
}

int q4_rotation_bind(Q4PrefillRotation *r, Q4BinSourceBook *s,
                     const Q4BinTextConfig *cfg, const Q4ExpertSlotPlan *slots,
                     const Q4Bin *bin, unsigned char *arena, size_t capacity) {
    Parts terminal = {0}, tables = {0};
    if (!s || affine(&tables, &s->embedding)) return -1;
    for (unsigned i = 0; i < Q4_PLE_TABLES; i++)
        if (affine(&tables, &s->ple[i])) return -1;
    size_t used = 0, rolling = 0;
    if (!r || r->started || !s || !cfg || !slots || !bin || !arena ||
        r->retained_layers > Q4_TEXT_LAYERS || !r->terminal_bytes ||
        r->weight_bytes != capacity ||
        slots->arena_bytes > capacity || r->terminal_bytes > capacity - slots->arena_bytes ||
        r->trunk_stride > (capacity - slots->arena_bytes - r->terminal_bytes) / 2u ||
        tables.bytes > capacity - slots->arena_bytes - r->terminal_bytes ||
        r->retained_bytes != capacity - slots->arena_bytes - tables.bytes - r->terminal_bytes -
                             2u * r->trunk_stride)
        return -1;
    unsigned char *dense = arena + slots->arena_bytes;
    unsigned char *retained = dense + 2u * r->trunk_stride;
    for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
        Parts trunk = {0}, fixed = {0}, expert = {0};
        size_t bank = slots->decode_layer_offset[l];
        if (l * slots->prefill_bank_bytes != bank || bank > slots->arena_bytes ||
            slots->prefill_bank_bytes > slots->arena_bytes - bank ||
            split_dense(&trunk, &fixed, &s->trunk[l], cfg, l, r->retained_layers) ||
            trunk.bytes > r->rolling_bytes - rolling ||
            fixed.bytes > r->retained_bytes - used ||
            bind_fixed(bin, &fixed, retained + used)) return -1;
        used += fixed.bytes;
        rolling += trunk.bytes;
        for (unsigned i = 0; i < Q4_EXPERT_PROJECTIONS; i++)
            if (affine(&expert, &s->layer[l][i])) return -1;
        if (expert.bytes != slots->prefill_bank_bytes ||
            bind_fixed(bin, &expert, arena + bank) ||
            (trunk.bytes && bind_parts(bin, &trunk, &r->dense[l],
                dense + (l & 1u) * r->trunk_stride, r->trunk_stride, 0))) return -1;
        if (Q4_SPLIT_INPUTS) {
            r->inputs[l] = order_expert_reads(&r->experts[l], s->layer[l]);
            if (!r->inputs[l]) return -1;
        }
        if (!trunk.bytes) r->dense[l] = (Q4ReadPlan){0};
    }
    if (used != r->retained_bytes || rolling != r->rolling_bytes ||
        affine(&terminal, &s->head) ||
        hyper(&terminal, &s->final_hyper) || terminal.bytes != r->terminal_bytes)
        return -1;
    return bind_fixed(bin, &terminal, retained + used) ||
           bind_fixed(bin, &tables, retained + used + terminal.bytes);
}
