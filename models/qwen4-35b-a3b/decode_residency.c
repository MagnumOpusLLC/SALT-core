#include "decode_residency.h"

#include <stdint.h>
#include <string.h>

void q4_decode_residency_reset(Q4DecodeLayerResidency *residency,
                               uint32_t layer_count) {
    if (!residency || layer_count > Q4_TEXT_LAYERS) return;
    memset(residency, 0, layer_count * sizeof *residency);
    for (uint32_t layer = 0; layer < layer_count; layer++) {
        for (uint32_t seat = 0; seat < Q4_DECODE_LAYER_SEATS; seat++)
            residency[layer].expert[seat] = -1;
    }
}

int q4_expert_borrow(Q4DecodeLayerResidency *layer, uint32_t seat, Q4ExpertLease *lease) {
    if (!layer || !lease || seat >= Q4_DECODE_LAYER_SEATS || seat >= 64u ||
        layer->expert[seat] < 0 || layer->readers[seat] == UINT32_MAX ||
        (lease->owner && lease->owner != layer)) return -1;
    uint64_t bit = UINT64_C(1) << seat;
    if (!(lease->mask & bit)) layer->readers[seat]++;
    lease->owner = layer;
    lease->mask |= bit;
    return 0;
}

void q4_expert_release(Q4ExpertLease *lease) {
    if (!lease || !lease->owner) return;
    for (unsigned i = 0; i < Q4_DECODE_LAYER_SEATS; i++)
        if (lease->mask & (UINT64_C(1) << i)) lease->owner->readers[i]--;
    *lease = (Q4ExpertLease){0};
}

/* Reserve all banks before starting any reader. Invalidate only aliases,
 * never a retained seat. A live borrower defers destructive admission. */
int q4_expert_begin_prefill(Q4ExpertSpace *space, const Q4ExpertSlotPlan *plan) {
    if (!space || !plan || !plan->decode_seats_per_layer ||
        plan->decode_seats_per_layer > Q4_DECODE_LAYER_SEATS ||
        plan->prefill_bank_bytes > plan->arena_bytes / Q4_BANKS) return -1;
    for (unsigned pass = 0; pass < 2; pass++) {
        for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
            Q4DecodeLayerResidency *r = &space->layer[l];
            unsigned first = plan->decode_seats_per_layer;
            for (unsigned i = 0; i < plan->decode_seats_per_layer; i++) {
                uint64_t off;
                if (q4_expert_decode_offset(plan, l, i, &off)) return -1;
                if (space->retain && off >= Q4_BANKS * plan->prefill_bank_bytes) {
                    if (i < first) first = i;
                    continue;
                }
                if (r->readers[i]) return -1;
                if (pass) r->expert[i] = -1;
            }
            if (pass) r->next = first < plan->decode_seats_per_layer ? first : 0;
        }
    }
    if (!space->retain) q4_decode_residency_reset(space->layer, Q4_TEXT_LAYERS);
    return 0;
}

int q4_decode_residency_acquire_union(const Q4ExpertSlotPlan *plan, uint32_t layer,
        const int32_t *experts, uint32_t count, size_t arena_bytes,
        Q4DecodeLayerResidency *residency, uint64_t *offsets, uint32_t *misses,
        Q4DecodeReadMany read_many, void *context) {
    uint64_t positions[Q4_DECODE_LAYER_SEATS], found[8 * Q4_SPEC_WIDTH];
    uint64_t destinations[8 * Q4_SPEC_WIDTH];
    uint32_t ids[8 * Q4_SPEC_WIDTH], seats[8 * Q4_SPEC_WIDTH];
    unsigned char protected_seat[Q4_DECODE_LAYER_SEATS] = {0};
    uint32_t read_count = 0, spilled = 0;
    const uint32_t active = plan ? plan->decode_seats_per_layer : 0u;
    if (!plan || !experts || !count || count > 8u * Q4_SPEC_WIDTH || !read_many || !residency ||
        !offsets || !misses || layer >= Q4_TEXT_LAYERS ||
        active + Q4_SPILL_SEATS < 8u * Q4_SPEC_WIDTH || active > Q4_DECODE_LAYER_SEATS ||
        !plan->expert_bytes || plan->expert_bytes > SIZE_MAX ||
        residency->next >= active) return -1;
    for (uint32_t rank = 0; rank < count; rank++) {
        int32_t id = experts[rank];
        if (id < 0 || (uint32_t)id >= Q4_ROUTED_EXPERTS) return -1;
        for (uint32_t prior = 0; prior < rank; prior++)
            if (id == experts[prior]) return -1;
    }
#if Q4_SPILL_SEATS > 0
    if (plan->spill_offset > arena_bytes ||
        Q4_SPILL_SEATS > (arena_bytes - plan->spill_offset) / plan->expert_bytes ||
        plan->spill_offset / plan->expert_bytes != active * Q4_TEXT_LAYERS) return -1;
#endif
    /* Refuse incomplete/aliased geometry before changing any seat. */
    for (uint32_t seat = 0; seat < active; seat++) {
        if (q4_expert_decode_offset(plan, layer, seat, &positions[seat]) ||
            positions[seat] > arena_bytes ||
            (Q4_SPILL_SEATS && positions[seat] >= plan->spill_offset) ||
            plan->expert_bytes > arena_bytes - positions[seat] ||
            residency->expert[seat] < -1 ||
            residency->expert[seat] >= (int32_t)Q4_ROUTED_EXPERTS) return -1;
        if (residency->readers[seat]) protected_seat[seat] = 1;
        if (residency->expert[seat] < 0) continue;
        for (uint32_t prior = 0; prior < seat; prior++)
            if (residency->expert[seat] == residency->expert[prior]) return -1;
    }
    /* A hit listed last must not be evicted by an earlier miss. */
    for (uint32_t rank = 0; rank < count; rank++)
        for (uint32_t seat = 0; seat < active; seat++)
            if (residency->expert[seat] == experts[rank]) {
                protected_seat[seat] = 1u;
                break;
            }
    for (uint32_t rank = 0; rank < count; rank++) {
        uint32_t seat = active;
        for (uint32_t j = 0; j < active; j++)
            if (residency->expert[j] == experts[rank]) {
                seat = j;
                break;
            }
        if (seat == active) {
            for (uint32_t j = 0; j < active; j++) {
                uint32_t candidate = (residency->next + j) % active;
                if (!protected_seat[candidate] &&
                    residency->expert[candidate] == -1) {
                    seat = candidate;
                    break;
                }
            }
            if (seat == active)
                for (uint32_t j = 0; j < active; j++) {
                    uint32_t candidate = (residency->next + j) % active;
                    if (!protected_seat[candidate] &&
                        (seat == active ||
                         residency->used_at[candidate] < residency->used_at[seat]))
                        seat = candidate;
                }
            if (seat == active) {
                /* All retained hits are protected, including later ranks.
                 * Only excess misses may use the shared tail. */
                if (spilled == Q4_SPILL_SEATS || active + spilled >= count) return -1;
                seats[rank] = active;
                found[rank] = UINT64_MAX;
                ids[read_count] = (uint32_t)experts[rank];
                destinations[read_count++] = plan->spill_offset + spilled * plan->expert_bytes;
                spilled++;
                continue;
            }
            residency->expert[seat] = -1; /* Partial read is never ready. */
            ids[read_count] = (uint32_t)experts[rank];
            destinations[read_count] = positions[seat];
            residency->next = (seat + 1u) % active;
            read_count++;
            found[rank] = UINT64_MAX;
        } else {
            found[rank] = positions[seat];
        }
        seats[rank] = seat;
        protected_seat[seat] = 1u;
    }
    /* One join for the entire miss list. Nothing can refer to a partly
     * overwritten victim, including when a different reader failed. */
    if (read_count && read_many(context, layer, read_count, ids, destinations, found))
        return -1;
    /* Misses were reserved in rank order. Publish only after the join. */
    for (uint32_t rank = 0, j = 0; rank < count; rank++) {
        if (found[rank] == UINT64_MAX) {
            if (seats[rank] == active) {
                found[rank] = destinations[j++]; /* no persistent identity or LRU */
                continue;
            }
            residency->expert[seats[rank]] = (int32_t)ids[j];
            found[rank] = destinations[j++];
        }
        /* Keep higher router ranks longer within a single use epoch.
         * The replacement clock now spans independent requests. */
        residency->used_at[seats[rank]] = residency->clock + count - rank;
    }
    residency->clock += count;
    memcpy(offsets, found, count * sizeof *found);
    *misses = read_count;
    return 0;
}

int q4_decode_residency_acquire_many(const Q4ExpertSlotPlan *plan, uint32_t layer,
        const Q4RouterChoice *choice, size_t arena_bytes,
        Q4DecodeLayerResidency *residency, uint64_t offsets[8], uint32_t *misses,
        Q4DecodeReadMany read_many, void *context) {
    if (!choice) return -1;
    return q4_decode_residency_acquire_union(plan, layer, choice->expert, 8u,
        arena_bytes, residency, offsets, misses, read_many, context);
}

typedef struct {
    const Q4Bin *bin;
    const Q4BinSourceBook *source;
    unsigned char *arena;
} SerialReader;

static int serial_read(void *context, uint32_t layer, uint32_t count,
                       const uint32_t *ids, const uint64_t *offsets,
                       const uint64_t ready[8]) {
    SerialReader *s = context;
    (void)ready;
    for (uint32_t i = 0; i < count; i++)
        if (q4_bin_read_expert(s->bin, s->source, layer, ids[i],
                s->arena + offsets[i], (size_t)s->source->expert_bytes)) return -1;
    return 0;
}

int q4_decode_residency_acquire(const Q4Bin *bin,
                                const Q4BinSourceBook *source,
                                const Q4ExpertSlotPlan *plan,
                                uint32_t layer, const Q4RouterChoice *choice,
                                void *arena, size_t arena_bytes,
                                Q4DecodeLayerResidency *residency,
                                uint64_t offsets[8], uint32_t *misses) {
    SerialReader reader = {bin, source, arena};
    if (!bin || !source || !plan || !arena || source->expert_bytes != plan->expert_bytes)
        return -1;
    return q4_decode_residency_acquire_many(plan, layer, choice, arena_bytes,
            residency, offsets, misses, serial_read, &reader);
}
