/* Model-owned DeltaNet Q/K/V and decay preparation, not a state commit. */
#ifndef SALT_QWEN4_DELTA_PREPARE_H
#define SALT_QWEN4_DELTA_PREPARE_H

#include "delta_conv.h"

#define Q4_DELTA_KEY_WIDTH 2048u
#define Q4_DELTA_HEAD_WIDTH 128u

/* Bound BF16 parameters, read from the one authenticated bin into a fixed
 * seat. They are not duplicated in an imported tensor artifact. */
typedef struct Q4DeltaGateSeat {
    unsigned char a_log[Q4_DELTA_HEADS * 2u];
    unsigned char dt_bias[Q4_DELTA_HEADS * 2u];
} Q4DeltaGateSeat;

typedef struct Q4DeltaPreparedSeat {
    float q[Q4_DELTA_KEY_WIDTH];
    float k[Q4_DELTA_KEY_WIDTH];
    float v[Q4_DELTA_VALUE_WIDTH];
    float decay[Q4_DELTA_HEADS];
    float beta[Q4_DELTA_HEADS];
} Q4DeltaPreparedSeat;

/* Distinct initialization-owned input, parameter and output seats. The
 * per-head Q/K RMS statistics, scaling, sigmoid beta and decays are prepared
 * without touching live recurrent state. A failure may leave tentative seats
 * partially written; neither output nor state may be published on failure. */
int q4_delta_prepare(const Q4Bin *bin, const Q4BinTextConfig *config,
                     const Q4DeltaSource *source,
                     const float *activated, size_t activated_floats,
                     const Q4DeltaInputSeat *projected,
                     Q4DeltaGateSeat *parameters,
                     Q4DeltaPreparedSeat *prepared);

#endif
