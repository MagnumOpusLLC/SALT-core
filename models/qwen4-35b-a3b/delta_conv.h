/* One bounded causal DeltaNet convolution step over the authenticated bin. */
#ifndef SALT_QWEN4_DELTA_CONV_H
#define SALT_QWEN4_DELTA_CONV_H

#include "bin.h"
#include "delta_input.h"

#define Q4_DELTA_CONV_TAPS 4u
#define Q4_DELTA_CONV_HISTORY (Q4_DELTA_CONV_TAPS - 1u)

typedef struct Q4DeltaConvWeightSeat {
    unsigned char raw[Q4_DELTA_QKV_WIDTH * Q4_DELTA_CONV_TAPS * 2u];
} Q4DeltaConvWeightSeat;

typedef struct Q4DeltaConvHistory {
    float row[Q4_DELTA_CONV_HISTORY][Q4_DELTA_QKV_WIDTH];
} Q4DeltaConvHistory;

/* history is oldest-to-newest RAW qkv, not activated convolution output.
 * The caller owns distinct fixed weight, tentative output, prior state and
 * next-state seats. Publish next_state only as part of a completed recurrent
 * transition; this partial operator cannot commit a token or state. */
int q4_delta_conv_step(const Q4Bin *bin, const Q4BinTextConfig *config,
                       const Q4DeltaSource *source,
                       const float *qkv, size_t qkv_floats,
                       const Q4DeltaConvHistory *history,
                       Q4DeltaConvWeightSeat *weights,
                       float *activated, size_t activated_floats,
                       Q4DeltaConvHistory *next_state);

#endif
