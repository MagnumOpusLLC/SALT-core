/* Fixed, persistent selected-expert DECODE seats; PREFILL uses rotation. */
#ifndef SALT_QWEN4_DECODE_RESIDENCY_H
#define SALT_QWEN4_DECODE_RESIDENCY_H

#include "resource_plan.h"
#include "router_topk.h"

#ifndef Q4_SPEC_WIDTH
#define Q4_SPEC_WIDTH 1
#endif
#if Q4_SPEC_WIDTH != 1 && Q4_SPEC_WIDTH != 2 && Q4_SPEC_WIDTH != 4 && Q4_SPEC_WIDTH != 8
#error Unsupported Qwen4 verification width
#endif
/* Metadata capacity only; startup resolves the active per-layer stride. */
#if Q4_SPEC_WIDTH == 8
#define Q4_DECODE_LAYER_SEATS 24u
#elif !defined(Q4_DECODE_LAYER_SEATS)
#define Q4_DECODE_LAYER_SEATS (38u - (Q4_SPEC_WIDTH - 1u))
#endif
#if Q4_DECODE_LAYER_SEATS + Q4_SPILL_SEATS > 64
#error Expert lease mask capacity exceeded
#endif
#if Q4_DECODE_LAYER_SEATS + Q4_SPILL_SEATS < 8 * Q4_SPEC_WIDTH
#error Insufficient seats for disjoint routes in a verification block
#endif

typedef struct Q4DecodeLayerResidency {
    int32_t expert[Q4_DECODE_LAYER_SEATS];
    uint32_t next;
    uint64_t used_at[Q4_DECODE_LAYER_SEATS], clock;
    uint32_t readers[Q4_DECODE_LAYER_SEATS];
} Q4DecodeLayerResidency;

/* Engine-owned model resources only. The single scheduler serializes
 * metadata changes; readers retain immutable offsets through their fence. */
typedef struct {
    Q4DecodeLayerResidency layer[Q4_TEXT_LAYERS];
    unsigned char previous[Q4_TEXT_LAYERS][Q4_ROUTED_EXPERTS];
    int retain, lookahead;
} Q4ExpertSpace;

typedef struct {
    Q4DecodeLayerResidency *owner;
    uint64_t mask;
} Q4ExpertLease;

int q4_expert_begin_prefill(Q4ExpertSpace *space, const Q4ExpertSlotPlan *plan);
int q4_expert_borrow(Q4DecodeLayerResidency *layer, uint32_t seat, Q4ExpertLease *lease);
void q4_expert_release(Q4ExpertLease *lease);
/* Cold initialization only, or the explicit request-local control. */
void q4_decode_residency_reset(Q4DecodeLayerResidency *residency,
                               uint32_t layer_count);

/* During the synchronous miss read only protected hits are consumable.
 * ready[rank] is their arena offset, or UINT64_MAX for a missing rank. */
typedef int (*Q4DecodeReadMany)(void *context, uint32_t layer, uint32_t count,
                                const uint32_t *experts, const uint64_t *offsets,
                                const uint64_t *ready);
/* Unique experts, in first-use order, from all rows sharing one layer. */
int q4_decode_residency_acquire_union(const Q4ExpertSlotPlan *plan, uint32_t layer,
        const int32_t *experts, uint32_t count, size_t arena_bytes,
        Q4DecodeLayerResidency *residency, uint64_t *offsets, uint32_t *misses,
        Q4DecodeReadMany read_many, void *context);
int q4_decode_residency_acquire_many(const Q4ExpertSlotPlan *plan, uint32_t layer,
        const Q4RouterChoice *choice, size_t arena_bytes,
        Q4DecodeLayerResidency *residency, uint64_t offsets[8], uint32_t *misses,
        Q4DecodeReadMany read_many, void *context);

/* Source is the authenticated bin FD. The plan and arena are initialization-
 * owned. Preserve selected hits before filling misses; publish an expert tag
 * only after its bytes land. On error, caller must abort the token; output
 * offsets are withheld, and the failing seat is marked unready. No allocation,
 * repack, secondary source or full-layer load occurs here. */
int q4_decode_residency_acquire(const Q4Bin *bin,
                                const Q4BinSourceBook *source,
                                const Q4ExpertSlotPlan *plan,
                                uint32_t layer, const Q4RouterChoice *choice,
                                void *arena, size_t arena_bytes,
                                Q4DecodeLayerResidency *residency,
                                uint64_t offsets[8], uint32_t *misses);

#endif
