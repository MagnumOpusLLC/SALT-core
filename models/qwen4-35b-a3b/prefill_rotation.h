/* Fixed-bank PREFILL expert rotation over the authenticated bin. */
#ifndef SALT_QWEN4_PREFILL_ROTATION_H
#define SALT_QWEN4_PREFILL_ROTATION_H

#include "decode_residency.h"
#include <pthread.h>

#ifndef Q4_SPLIT_INPUTS
#define Q4_SPLIT_INPUTS 0
#endif
#ifndef Q4_OVERLAP_SHARED
#define Q4_OVERLAP_SHARED 0
#endif
#ifndef Q4_SELECTED_SHARED
#define Q4_SELECTED_SHARED 0
#endif

enum { Q4_WORKERS = 8, Q4_DECODE_READERS = 4,
       Q4_PREFILL_READERS = Q4_WHOLE_PROMPT ? Q4_WORKERS : Q4_DECODE_READERS,
       Q4_LAYER_PARTS = 64 };
/* Gemma rotation's fixed reader slices, split at the original MLX component
 * boundaries: a Qwen4 layer is not a contiguous file extent. */
typedef struct {
    uint64_t offset;
    size_t bytes;
    unsigned char *dst;
} Q4ReadSlice;
typedef struct {
    Q4ReadSlice slices[Q4_LAYER_PARTS + Q4_PREFILL_READERS];
    unsigned first[Q4_PREFILL_READERS + 1];
} Q4ReadPlan;

typedef struct {
    uint64_t begin, end, bytes;
    unsigned count;
} Q4ReadTick;
typedef struct Q4RotationWorker {
    struct Q4PrefillRotation *rotation;
    unsigned id;
} Q4RotationWorker;

/* The caller owns the arena and schedules the load beside the preceding
 * layer's compute. This module owns readiness and refuses reuse of a bank
 * until its previous consumer has completed. No allocation or payload copy
 * outside the supplied arena is permitted. */
typedef struct Q4PrefillRotation {
    Q4ReadPlan dense[Q4_TEXT_LAYERS], experts[Q4_TEXT_LAYERS];
    uint32_t retained_layers;
    size_t rolling_bytes; /* logical dense reads per traversal, not bank capacity */
    size_t trunk_stride, retained_bytes, terminal_bytes, weight_bytes;
    /* The next bank can start before the engine records this bank's reads. */
    Q4ReadTick ticks[Q4_BANKS][Q4_PREFILL_READERS][2];
    uint32_t selected[Q4_ROUTED_EXPERTS], selected_count;
    uint64_t destinations[Q4_ROUTED_EXPERTS];
    /* Borrow the grouped IDs only until this layer's resource join. */
    const unsigned *active;
    /* Optional prior working-set hints, never router decisions. During
     * lookahead the owning scheduler freezes this layer until reader join. */
    Q4ExpertSpace *space;
    unsigned hint_count[Q4_TEXT_LAYERS];
    unsigned char hinted[Q4_TEXT_LAYERS][Q4_ROUTED_EXPERTS];
    int prefill, routed_prefill, sparse;
    uint32_t next_load, next_complete;
    uint32_t ready_layer[Q4_BANKS];
    unsigned char ready[Q4_BANKS];
    unsigned char failed;
    /* Each component becomes readable only after all participating readers finish
     * that component of the same layer. ready[] covers the whole bank. */
    pthread_t readers[Q4_PREFILL_READERS];
    Q4RotationWorker worker_args[Q4_PREFILL_READERS];
    pthread_mutex_t mutex;
    pthread_cond_t condition;
    const Q4Bin *bin;
    const Q4BinSourceBook *source;
    const Q4ExpertSlotPlan *plan;
    void *arena;
    size_t arena_bytes;
    uint64_t process_limit_bytes, pass;
    uint64_t read_begin_ns, read_begin_bytes;
    uint32_t pending_layer, generation, completed_workers, next_slice;
    /* Full banks only. A claim is not completion: the last successful
     * gate/up read publishes that bank's first consumer boundary. */
    unsigned inputs[Q4_TEXT_LAYERS], outstanding[Q4_BANKS];
#if Q4_WHOLE_PROMPT
    unsigned char copied[Q4_BANKS], dense_done[Q4_BANKS];
    uint32_t published;
#endif
    unsigned char reader_count, dense_workers;
    unsigned char pending, stopping, started;
} Q4PrefillRotation;

void q4_prefill_rotation_init(Q4PrefillRotation *rotation);
int q4_rotation_layout(Q4PrefillRotation *r, Q4BinSourceBook *source,
                       const Q4BinTextConfig *config, uint64_t weight_budget,
                       int dense_first, Q4ExpertSlotPlan *slots);
int q4_rotation_bind(Q4PrefillRotation *r, Q4BinSourceBook *source,
                     const Q4BinTextConfig *config, const Q4ExpertSlotPlan *slots,
                     const Q4Bin *bin, unsigned char *arena, size_t capacity);
int q4_prefill_rotation_start(Q4PrefillRotation *rotation,
                              const Q4Bin *bin, const Q4BinSourceBook *source,
                              const Q4ExpertSlotPlan *plan, void *arena,
                              size_t arena_bytes, uint64_t limit_bytes);
/* Zero prompt routing jobs selects ordinary decode. */
int q4_prefill_rotation_reset(Q4PrefillRotation *rotation, uint32_t prompt_jobs);
int q4_prefill_rotation_fill(Q4PrefillRotation *rotation, uint32_t layer,
                             unsigned count, const unsigned *active);

void q4_prefill_rotation_close(Q4PrefillRotation *rotation);
int q4_prefill_rotation_load(Q4PrefillRotation *rotation,
                             const Q4Bin *bin, const Q4BinSourceBook *source,
                             const Q4ExpertSlotPlan *plan,
                             void *arena, size_t arena_bytes,
                             uint64_t process_limit_bytes, uint32_t layer);
int q4_prefill_rotation_wait(Q4PrefillRotation *rotation, uint32_t layer);
int q4_prefill_rotation_wait_inputs(Q4PrefillRotation *rotation, uint32_t layer);
int q4_prefill_rotation_wait_experts(Q4PrefillRotation *rotation, uint32_t layer);
/* Borrowed only for the synchronous selected-seat acquisition. */
typedef struct {
    Q4PrefillRotation *rotation;
    int (*shared)(void *context);
    void *context;
} Q4DecodeReadWork;
int q4_prefill_rotation_misses(Q4PrefillRotation *rotation, uint32_t layer,
                               unsigned count, const unsigned *active,
                               const uint64_t *offsets, const Q4DecodeReadWork *work);
int q4_rotation_read_many(void *context, uint32_t layer, uint32_t count,
                          const uint32_t *experts, const uint64_t *offsets);
int q4_prefill_rotation_complete(Q4PrefillRotation *rotation, uint32_t layer);

#endif
