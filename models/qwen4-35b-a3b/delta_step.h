#ifndef SALT_QWEN4_DELTA_STEP_H
#define SALT_QWEN4_DELTA_STEP_H
#include "delta_recurrent.h"

/* Only the state update survives a layer, not its projection scratch. */
typedef struct Q4DeltaStepSeat {
    Q4DeltaConvHistory next_history;
    float next_matrix[Q4_DELTA_MATRIX_FLOATS];
} Q4DeltaStepSeat;
#endif
