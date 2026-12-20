/* Model-owned, initialization-only expert arena address plan. No allocation. */
#ifndef SALT_QWEN4_RESOURCE_PLAN_H
#define SALT_QWEN4_RESOURCE_PLAN_H

#include "bin.h"

#if defined(Q4_SPEC_WIDTH) && Q4_SPEC_WIDTH == 8
#define Q4_SPILL_SEATS 40u
#else
#define Q4_SPILL_SEATS 0u
#endif

#ifndef Q4_WHOLE_PROMPT
#define Q4_WHOLE_PROMPT 0
#endif
#if Q4_WHOLE_PROMPT
#define Q4_BANKS 3u
#else
#define Q4_BANKS 2u
#endif
/* Rolling banks and decode seats overlay one expert arena.
 * A striped plan spreads the surviving seats over all layers.
 * This plan computes fixed byte offsets; it does not admit total process RSS,
 * allocate storage, load weights or authorize model execution. */
typedef struct Q4ExpertSlotPlan {
    uint64_t expert_bytes;
    uint64_t arena_bytes;
    uint64_t prefill_bank_bytes;
    uint64_t prefill_bank_offset[Q4_BANKS];
    uint64_t spill_offset; /* nonpersistent tail; shared by serial layers */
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
