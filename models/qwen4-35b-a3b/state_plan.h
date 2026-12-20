/* Qwen4 live-state F32 rows and scalar metadata; offsets only, no allocation. */
#ifndef SALT_QWEN4_STATE_PLAN_H
#define SALT_QWEN4_STATE_PLAN_H

#include "bin.h"
#include "delta_conv.h"
#include "delta_recurrent.h"
#include "delta_step.h"
#include "attention_first.h"
#include "ple.h"
#include <stddef.h>

/* One position for each full-attention K/V row AND its QSA raw index key;
 * one fixed matrix/conv ring for each linear layer; PLE conv/history only at
 * the configured PLE layer. No duplicated K/V or recurrent state owner. */
typedef struct Q4StatePlan {
    uint32_t context;
    uint64_t layer_offset[Q4_TEXT_LAYERS];
    uint64_t layer_bytes[Q4_TEXT_LAYERS];
    /* Absolute byte offsets. The other layer kind has UINT64_MAX entries.
     * Each attention range is independently contiguous over context rows. */
    uint64_t key_offset[Q4_TEXT_LAYERS];
    uint64_t value_offset[Q4_TEXT_LAYERS];
    uint64_t index_key_offset[Q4_TEXT_LAYERS];
    uint64_t matrix_offset[Q4_TEXT_LAYERS];
    uint64_t conv_offset[Q4_TEXT_LAYERS];
    uint64_t ple_conv_offset, ple_conv_bytes;
    uint64_t ple_head_offset, ple_step_offset; /* byte slots; not a native struct */
    uint64_t ngram_history_offset, ngram_history_bytes;
    uint64_t total_bytes;
} Q4StatePlan;

/* Refuses overflow and unsupported geometry without publishing any offsets.
 * This is the fixed canonical payload geometry for one session, not a
 * whole-process RSS upper bound or an executable KV transition. */
int q4_state_plan_init(const Q4BinTextConfig *config, uint32_t context,
                       Q4StatePlan *out);

/* Borrow contiguous K/V/index histories from a preallocated state. The
 * session authority supplies committed_rows; this view cannot commit them.
 * A refused view leaves all output pointers unchanged. */
int q4_state_full_history_view(const Q4StatePlan *plan, const void *state,
                               size_t state_bytes, uint32_t layer,
                               size_t committed_rows, const float **keys,
                               const float **values, const float **index_keys);

/* Write one accepted QSA row to its preassigned state offsets. Only the
 * session controller may advance committed position after all layers succeed.
 * Refusal leaves state untouched. */
int q4_state_full_row_write(const Q4StatePlan *plan, void *state,
                            size_t state_bytes, uint32_t layer,
                            uint32_t position,
                            const Q4AttentionFirstResult *tentative);

/* Borrow a linear layer's fixed recurrent matrix and convolution history
 * from the same caller-owned canonical state. No copy or publication. */
int q4_state_linear_history_view(const Q4StatePlan *plan, const void *state,
                                 size_t state_bytes, uint32_t layer,
                                 const float **matrix,
                                 const Q4DeltaConvHistory **history);

/* Store one accepted linear-layer transition in the canonical matrix/ring
 * seats. This does not advance position or publish a token; the caller must
 * withhold this write until the complete token is accepted. */
int q4_state_linear_write(const Q4StatePlan *plan, void *state,
                          size_t state_bytes, uint32_t layer,
                          const float next_matrix[Q4_DELTA_MATRIX_FLOATS],
                          const Q4DeltaConvHistory *next_history);

/* PLE ring metadata and two-token n-gram history use canonical little-endian
 * byte slots, not native struct layout. The large convolution rows remain in
 * their existing state seat. Neither operation publishes a token. */
int q4_state_ple_metadata_read(const Q4StatePlan *plan, const void *state,
                               size_t state_bytes, Q4PleHistory *hash,
                               uint32_t *head, uint64_t *step);
/* Borrow committed PLE rows and decode the separate canonical metadata.
 * Refusal preserves the output view and hash. */
int q4_state_ple_history_view(const Q4StatePlan *plan, const void *state,
                              size_t state_bytes, Q4PleHistory *hash,
                              Q4PleConvView *view);
int q4_state_ple_metadata_write(const Q4StatePlan *plan, void *state,
                                size_t state_bytes, const Q4PleHistory *hash,
                                uint32_t head, uint64_t step);

/* Apply one accepted PLE convolution row and its next metadata to the
 * preassigned state seats. Validate the old head/step/hash before any write;
 * the session controller still owns whole-token acceptance and position. */
int q4_state_ple_row_write(const Q4StatePlan *plan, void *state,
                           size_t state_bytes,
                           const Q4PleHistory *parent_hash,
                           const Q4PleHistory *next_hash,
                           const Q4PleConvUpdate *update);

/* All 40 layers are computed into tentative seats before this call. Every
 * source and destination is validated before the first state write. The
 * committed position becomes visible only after all writes complete. */
typedef struct Q4StateTokenTransition {
    const Q4DeltaStepSeat *linear[Q4_TEXT_LAYERS];
    const Q4AttentionFirstResult *full[Q4_TEXT_LAYERS];
    const Q4PleLayerSeat *ple;
    uint32_t input_token_id;
} Q4StateTokenTransition;

int q4_state_token_commit(const Q4BinTextConfig *config,
                          const Q4StatePlan *plan, void *state,
                          size_t state_bytes, uint32_t *committed_position,
                          const Q4StateTokenTransition *transition);

#endif
