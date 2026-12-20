/* Model-owned Qwen4 DeltaNet input projections from one authenticated bin. */
#ifndef SALT_QWEN4_DELTA_INPUT_H
#define SALT_QWEN4_DELTA_INPUT_H

#include "bin.h"


#define Q4_DELTA_QKV_WIDTH 8192u
#define Q4_DELTA_VALUE_WIDTH 4096u
#define Q4_DELTA_HEADS 32u

/* Fixed caller-owned seat; no full matrix or recurrent state is loaded. */
typedef struct Q4DeltaInputSeat {
    float qkv[Q4_DELTA_QKV_WIDTH];
    float z[Q4_DELTA_VALUE_WIDTH];
    float b[Q4_DELTA_HEADS];
    float a[Q4_DELTA_HEADS];
} Q4DeltaInputSeat;

#endif
