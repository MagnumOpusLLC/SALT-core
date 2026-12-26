#ifndef SALT_GPU_CUDA_Q4_PLAN_H
#define SALT_GPU_CUDA_Q4_PLAN_H

#include "salt/tensorops.h"

/* Dense affine Q4/g64 only. These are physical realizations, not encodings.
 * An admitted profile is fixed at build/initialization; only complete_count
 * and the already bound matrix geometry select a tile at dispatch. */
typedef enum SaltQ4Kernel {
    SALT_Q4_INVALID, SALT_Q4_PAIR, SALT_Q4_BATCH64, SALT_Q4_BATCH512,
    SALT_Q4_TILE6, SALT_Q4_ROW, SALT_Q4_TILE8, SALT_Q4_PACKED8,
    SALT_Q4_FIXED, SALT_Q4_PANEL2, SALT_Q4_PANEL4
} SaltQ4Kernel;

typedef enum SaltQ4Layout {
    SALT_Q4_WARP, SALT_Q4_SIX, SALT_Q4_PANEL
} SaltQ4Layout;

typedef struct SaltQ4Policy {
    SaltQ4Layout layout;
    uint32_t narrow_cols;  /* 0, or an instantiated fixed reduction extent */
    uint32_t narrow_rows;
    uint32_t panel_rows, panel_cols; /* two-output tile, either orientation */
    SaltQ4Kernel eight;    /* optional fixed, non-circular eight-row control */
} SaltQ4Policy;

/* Compact launch parameters for a single bounded bank. Not an address
 * registry: these offsets are relative to one supplied bank and work view. */
typedef struct SaltQ4Offsets {
    uint32_t values, scales, biases, input, output, rows, cols, batch;
} SaltQ4Offsets;

static inline SaltQ4Kernel salt_q4_select(const SaltQ4Policy *policy,
        const SaltTensorDeviceBatch *batch, int circular) {
    const SaltTensorDesc *d = batch->tensor_table;
    const uint32_t n = batch->complete_count;
    if (!d || batch->tensor_count != 1 || batch->selector_offset != SALT_TENSOR_NO_OFFSET ||
        batch->first_complete || !n || !d->rows || !d->cols ||
        d->storage.encoding != SALT_TENSOR_ENCODING_AFFINE_Q4 || d->storage.group_size != 64 ||
        batch->input_stride != sizeof(float) * d->cols ||
        batch->destination_stride != sizeof(float) * d->rows)
        return SALT_Q4_INVALID;
    if (policy->layout == SALT_Q4_WARP && !circular) {
        if (n >= 8 && n <= 64 && !(d->cols % 64)) return SALT_Q4_BATCH64;
        return n >= 8 && n <= 512 ? SALT_Q4_BATCH512 : SALT_Q4_PAIR;
    }
    if (policy->layout == SALT_Q4_SIX && !circular) return SALT_Q4_TILE6;
    if (policy->layout != SALT_Q4_PANEL || d->cols % 64 || (circular && n > 8))
        return SALT_Q4_INVALID;
    if (!circular && n <= 8 && d->rows == policy->narrow_rows &&
        d->cols == policy->narrow_cols) return SALT_Q4_FIXED;
    if (n == 1) return SALT_Q4_ROW;
    if (!circular && n == 8) return policy->eight;
    if (n < 16) return SALT_Q4_TILE8;
    if ((d->rows == policy->panel_rows && d->cols == policy->panel_cols) ||
        (d->cols == policy->panel_rows && d->rows == policy->panel_cols))
        return SALT_Q4_PANEL2;
    return SALT_Q4_PANEL4;
}
#endif
