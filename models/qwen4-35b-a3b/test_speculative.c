/* Weight-free selected-seat regression. Build with the runtime's Q4_SPEC_WIDTH
 * and link decode_residency.c + resource_plan.c with dead stripping. */
#include "decode_residency.h"
#include <assert.h>
#include <stdio.h>

static Q4BinSourceBook book;
static Q4DecodeLayerResidency seats;
enum { WIDTH = 8 * Q4_SPEC_WIDTH, LAYER = 39 };

#if Q4_SPILL_SEATS > 0
static int read_spill(void *context, uint32_t layer, uint32_t count,
                      const uint32_t *ids, const uint64_t *offsets,
                      const uint64_t *ready) {
    const Q4ExpertSlotPlan *p = context;
    assert(layer == LAYER && count == WIDTH);
    for (unsigned i = 0; i < count; i++) {
        assert(ids[i] == i && ready[i] == UINT64_MAX);
        if (i < p->decode_seats_per_layer)
            assert(offsets[i] == p->decode_layer_offset[layer] + i * p->decode_stride);
        else
            assert(offsets[i] == p->spill_offset + (i - p->decode_seats_per_layer) * p->expert_bytes);
    }
    return 0;
}

static void check_spill(void) {
    int32_t ids[WIDTH];
    uint64_t offsets[WIDTH];
    Q4ExpertSlotPlan p;
    uint32_t misses = 0;
    assert(!q4_expert_slot_plan_init(&book, Q4_DECODE_LAYER_SEATS, UINT64_C(6000000000), &p));
    assert(!q4_expert_stripe(&p));
    for (int i = 0; i < WIDTH; i++) ids[i] = i;
    q4_decode_residency_reset(&seats, 1);
    assert(q4_decode_residency_acquire_union(&p, LAYER, ids, WIDTH,
        p.arena_bytes - 1, &seats, offsets, &misses, read_spill, &p) == -1);
    assert(!seats.clock && !misses);
    assert(!q4_decode_residency_acquire_union(&p, LAYER, ids, WIDTH,
        p.arena_bytes, &seats, offsets, &misses, read_spill, &p));
    assert(misses == WIDTH && offsets[Q4_DECODE_LAYER_SEATS] == p.spill_offset);
    assert(offsets[WIDTH - 1] + p.expert_bytes == p.arena_bytes);
}
#else
static int read_union(void *context, uint32_t layer, uint32_t count,
                      const uint32_t *ids, const uint64_t *offsets,
                      const uint64_t *ready) {
    int *fail = context;
    assert(layer == LAYER && count == WIDTH / 2);
    for (unsigned i = 0; i < count; i++) {
        assert(ids[i] == 128 + i && ready[i] == UINT64_MAX);
        assert(ready[i + count] != UINT64_MAX);
        for (unsigned j = 0; j < count; j++) {
            assert(offsets[i] != ready[count + j]);
            assert(i == j || offsets[i] != offsets[j]);
        }
    }
    return *fail ? -1 : 0;
}

static void check(unsigned active) {
    int32_t ids[WIDTH];
    uint64_t offsets[WIDTH];
    Q4ExpertSlotPlan plan;
    uint32_t misses = 0;
    assert(!q4_expert_slot_plan_init(&book, active,
                                     UINT64_C(6000000000), &plan));
    q4_decode_residency_reset(&seats, 1);
    for (unsigned i = 0; i < active; i++) seats.expert[i] = (int32_t)i;
    for (unsigned i = active; i < Q4_DECODE_LAYER_SEATS; i++) seats.expert[i] = 128;
    assert(plan.arena_bytes == (active * Q4_TEXT_LAYERS > 2u * Q4_ROUTED_EXPERTS ?
        active * Q4_TEXT_LAYERS * book.expert_bytes : 2u * book.layer_bytes));
    /* The last half of the union hits the oldest seats. Early misses must
     * not evict them, even on a failed join followed by a retry. */
    for (int i = 0; i < WIDTH / 2; i++) {
        ids[i] = 128 + i;
        ids[i + WIDTH / 2] = i;
    }
    for (int fail = 1; fail >= 0; fail--) {
        int rc = q4_decode_residency_acquire_union(&plan, LAYER, ids, WIDTH,
            plan.arena_bytes, &seats, offsets, &misses, read_union, &fail);
        assert(rc == -fail);
        for (int i = 0; i < WIDTH / 2; i++) assert(seats.expert[i] == i);
        if (fail) {
            for (unsigned i = 0; i < active; i++) assert(seats.expert[i] < 128);
            assert(!seats.clock && !misses);
        }
    }
    assert(misses == WIDTH / 2 && seats.clock == WIDTH);
    for (unsigned i = 0; i < WIDTH; i++) {
        uint64_t relative = offsets[i] - plan.decode_layer_offset[LAYER];
        assert(relative % plan.expert_bytes == 0);
        assert(relative / plan.expert_bytes < active);
        assert(seats.expert[relative / plan.expert_bytes] == ids[i]);
    }
    int fail = 1;
    assert(!q4_decode_residency_acquire_union(&plan, LAYER, ids, WIDTH,
        plan.arena_bytes, &seats, offsets, &misses, read_union, &fail));
    assert(!misses);
    assert(seats.next < active);
    for (unsigned i = active; i < Q4_DECODE_LAYER_SEATS; i++) assert(seats.expert[i] == 128);
    plan.decode_seats_per_layer = WIDTH - 1u;
    assert(q4_decode_residency_acquire_union(&plan, LAYER, ids, WIDTH,
        plan.arena_bytes, &seats, offsets, &misses, read_union, &fail) == -1);
}

#endif

static void sharing(void) {
    static Q4ExpertSpace space;
    Q4ExpertSlotPlan p;
    Q4ExpertLease a = {0}, b = {0};
    unsigned char seen[Q4_TEXT_LAYERS * Q4_DECODE_LAYER_SEATS] = {0};
    assert(!q4_expert_slot_plan_init(&book, Q4_DECODE_LAYER_SEATS,
                                     UINT64_C(6000000000), &p));
    assert(!q4_expert_stripe(&p));
    space.retain = 1;
    for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
        for (unsigned i = 0; i < p.decode_seats_per_layer; i++) {
            uint64_t off;
            assert(!q4_expert_decode_offset(&p, l, i, &off));
            assert(off % p.expert_bytes == 0 && !seen[off / p.expert_bytes]++);
            space.layer[l].expert[i] = (int)i;
        }
    }
    Q4DecodeLayerResidency *r = &space.layer[LAYER];
    assert(!q4_expert_borrow(r, 0, &a));
    assert(q4_expert_begin_prefill(&space, &p) && space.layer[0].expert[0] == 0);
    q4_expert_release(&a);
    unsigned keep = p.decode_seats_per_layer - 1u;
    assert(!q4_expert_borrow(r, keep, &a) && !q4_expert_borrow(r, keep, &b));
    assert(!q4_expert_begin_prefill(&space, &p));
    for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
        for (unsigned i = 0; i < p.decode_seats_per_layer; i++) {
            uint64_t off;
            assert(!q4_expert_decode_offset(&p, l, i, &off));
            assert(space.layer[l].expert[i] == (off < 2*p.prefill_bank_bytes ? -1 : (int)i));
        }
    }
    q4_expert_release(&a);
    assert(r->readers[keep] == 1 && r->expert[keep] == (int)keep);
    q4_expert_release(&b);
    assert(!r->readers[keep] && r->expert[keep] == (int)keep);
}

int main(void) {
    book.expert_bytes = 1769472;
    book.layer_bytes = Q4_ROUTED_EXPERTS * book.expert_bytes;
#if Q4_SPILL_SEATS > 0
    check_spill();
#else
    for (unsigned n = WIDTH; n <= Q4_DECODE_LAYER_SEATS; n++) check(n);
#endif
    sharing();
    printf("PASS X%d: striped overlay, two borrowers, %d selected experts, %u spill seats\n",
           Q4_SPEC_WIDTH, WIDTH, Q4_SPILL_SEATS);
    return 0;
}
