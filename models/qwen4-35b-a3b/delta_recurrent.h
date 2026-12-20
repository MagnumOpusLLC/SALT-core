/* Model-owned, one-token DeltaNet recurrence over caller-owned F32 seats. */
#ifndef SALT_QWEN4_DELTA_RECURRENT_H
#define SALT_QWEN4_DELTA_RECURRENT_H

#include "delta_prepare.h"

#define Q4_DELTA_MATRIX_FLOATS \
    (Q4_DELTA_HEADS * Q4_DELTA_HEAD_WIDTH * Q4_DELTA_HEAD_WIDTH)

typedef struct Q4DeltaRecurrentScratch {
    float delta[Q4_DELTA_HEAD_WIDTH];
} Q4DeltaRecurrentScratch;

#endif
