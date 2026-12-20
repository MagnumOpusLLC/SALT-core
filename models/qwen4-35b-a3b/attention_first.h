/* First causal QSA row: original-bin projections and tentative state only. */
#ifndef SALT_QWEN4_ATTENTION_FIRST_H
#define SALT_QWEN4_ATTENTION_FIRST_H

#include "attention_norm.h"

typedef struct Q4AttentionFirstSeat {
    Q4AttentionInputSeat projected;
    Q4AttentionNormOutput normalized;
    float gated[4096u];
} Q4AttentionFirstSeat;

typedef struct Q4AttentionFirstResult {
    float output[2048u];
    float index_key[128u];
    float key[512u], value[512u];
} Q4AttentionFirstResult;

#endif
