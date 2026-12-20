/* Model-owned, initialization-only expert arena address plan. No allocation. */
#ifndef SALT_QWEN4_RESOURCE_PLAN_H
#define SALT_QWEN4_RESOURCE_PLAN_H

#include "bin.h"

/* Two rolling banks overlay only the low-address part of one expert arena.
 * A striped plan spreads the surviving seats over all layers.
 * This plan computes fixed byte offsets; it does not admit total process RSS,
 * allocate storage, load weights or authorize model execution. */
typedef struct Q4ExpertSlotPlan {
    uint64_t expert_bytes;
    uint64_t arena_bytes;
    uint64_t prefill_bank_bytes;
    uint64_t prefill_bank_offset[2];
    /* Front of the same arena: nonpersistent destinations for wide unions. */
    uint64_t spill_bytes;
    uint64_t decode_stride;
    uint64_t decode_layer_offset[Q4_TEXT_LAYERS];
    uint32_t decode_seats_per_layer;
} Q4ExpertSlotPlan;

int q4_expert_slot_plan_init(const Q4BinSourceBook *source,
                             uint32_t decode_seats_per_layer,
                             uint64_t expert_arena_cap_bytes,
                             Q4ExpertSlotPlan *out);
int q4_expert_stripe(Q4ExpertSlotPlan *plan);
int q4_expert_prefill_offset(const Q4ExpertSlotPlan *plan,
                             uint32_t layer, uint32_t expert,
                             uint64_t *byte_offset);
int q4_expert_decode_offset(const Q4ExpertSlotPlan *plan,
                            uint32_t layer, uint32_t seat,
                            uint64_t *byte_offset);

#endif
