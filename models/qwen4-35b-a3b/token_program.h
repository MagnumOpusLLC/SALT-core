/* Qwen4 semantic token order; the core knows only MODEL_OP + unit. */
#ifndef SALT_QWEN4_TOKEN_PROGRAM_H
#define SALT_QWEN4_TOKEN_PROGRAM_H

#include "bin.h"
#include "salt/text_token.h"

#define Q4_TOKEN_MAX_CELLS (5u + Q4_TEXT_LAYERS * 16u)
#define Q4_TOKEN_CELL_COUNT (5u + Q4_TEXT_LAYERS * 14u + 1u)

typedef enum Q4TokenOperation {
    Q4_TOKEN_HYPER_EXPAND = 1,
    Q4_TOKEN_PLE,
    Q4_TOKEN_ATTENTION_MIX,
    Q4_TOKEN_DELTA_NET,
    Q4_TOKEN_QSA,
    Q4_TOKEN_ATTENTION_INJECT,
    Q4_TOKEN_MOE_MIX,
    Q4_TOKEN_SHARED_EXPERT,
    Q4_TOKEN_MOE_INJECT,
    Q4_TOKEN_FINAL_MIX
} Q4TokenOperation;

#endif
