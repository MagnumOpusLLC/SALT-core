#include "resource_plan.h"

#include <stdint.h>

int q4_expert_slot_plan_init(const Q4BinSourceBook *source,
                             uint32_t decode_seats_per_layer,
                             uint64_t expert_arena_cap_bytes,
                             Q4ExpertSlotPlan *out) {
    Q4ExpertSlotPlan plan = {0};
    uint64_t decode_bytes;
    if (!source || !out || !source->expert_bytes ||
        source->expert_bytes > UINT64_MAX / Q4_ROUTED_EXPERTS ||
        source->layer_bytes != source->expert_bytes * Q4_ROUTED_EXPERTS ||
        source->layer_bytes > UINT64_MAX / Q4_BANKS ||
        !decode_seats_per_layer || decode_seats_per_layer > Q4_ROUTED_EXPERTS ||
        source->expert_bytes > UINT64_MAX /
            (Q4_TEXT_LAYERS * decode_seats_per_layer + Q4_SPILL_SEATS))
        return -1;
    decode_bytes = source->expert_bytes * Q4_TEXT_LAYERS *
                   decode_seats_per_layer;
    plan.spill_offset = decode_bytes;
    decode_bytes += Q4_SPILL_SEATS * source->expert_bytes;
    plan.expert_bytes = source->expert_bytes;
    plan.prefill_bank_bytes = source->layer_bytes;
    for (unsigned i = 0; i < Q4_BANKS; ++i)
        plan.prefill_bank_offset[i] = i * source->layer_bytes;
    plan.arena_bytes = Q4_BANKS * source->layer_bytes;
    if (decode_bytes > plan.arena_bytes) {
        if (Q4_WHOLE_PROMPT) return -1;
        plan.arena_bytes = decode_bytes;
    }
    if (plan.arena_bytes > expert_arena_cap_bytes) return -1;
    plan.decode_seats_per_layer = decode_seats_per_layer;
    plan.decode_stride = source->expert_bytes;
    for (uint32_t layer = 0; layer < Q4_TEXT_LAYERS; layer++)
        plan.decode_layer_offset[layer] =
            (uint64_t)layer * decode_seats_per_layer * source->expert_bytes;
    *out = plan;
    return 0;
}

/* Same number of seats, transposed at startup. The first seats filled by
 * each layer are above the two banks. DECODE still owns its full width. */
int q4_expert_stripe(Q4ExpertSlotPlan *p) {
    if (!p || !p->decode_seats_per_layer || !p->expert_bytes ||
        p->expert_bytes > p->arena_bytes / Q4_TEXT_LAYERS / p->decode_seats_per_layer)
        return -1;
    p->decode_stride = Q4_TEXT_LAYERS * p->expert_bytes;
    for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++)
        p->decode_layer_offset[l] = l * p->expert_bytes;
    return 0;
}

int q4_expert_prefill_offset(const Q4ExpertSlotPlan *plan,
                             uint32_t layer, uint32_t expert,
                             uint64_t *byte_offset) {
    uint64_t at;
    if (!plan || !byte_offset || layer >= Q4_TEXT_LAYERS ||
        expert >= Q4_ROUTED_EXPERTS ||
        !plan->expert_bytes ||
        plan->prefill_bank_bytes != Q4_ROUTED_EXPERTS * plan->expert_bytes)
        return -1;
    at = plan->prefill_bank_offset[layer % Q4_BANKS] +
         (uint64_t)expert * plan->expert_bytes;
    if (at > plan->arena_bytes ||
        plan->expert_bytes > plan->arena_bytes - at) return -1;
    *byte_offset = at;
    return 0;
}

int q4_expert_decode_offset(const Q4ExpertSlotPlan *plan,
                            uint32_t layer, uint32_t seat,
                            uint64_t *byte_offset) {
    uint64_t at;
    if (!plan || !byte_offset || layer >= Q4_TEXT_LAYERS ||
        !plan->expert_bytes || !plan->decode_seats_per_layer ||
        seat >= plan->decode_seats_per_layer) return -1;
    at = plan->decode_layer_offset[layer];
    if (!plan->decode_stride || at > plan->arena_bytes ||
        seat > (plan->arena_bytes - at) / plan->decode_stride) return -1;
    at += (uint64_t)seat * plan->decode_stride;
    if (at > plan->arena_bytes ||
        plan->expert_bytes > plan->arena_bytes - at) return -1;
    *byte_offset = at;
    return 0;
}
