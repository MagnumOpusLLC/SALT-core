/* Qwen4 full-attention raw projections from one authenticated bin. */
#ifndef SALT_QWEN4_ATTENTION_INPUT_H
#define SALT_QWEN4_ATTENTION_INPUT_H

#include "bin.h"

/* Raw Q contains interleaved per-head query and gate halves. Indexer Q/K
 * remains unsplit. All four destinations are caller-owned tentative seats;
 * this stage does not update KV, select sparse blocks or publish a token. */
typedef struct Q4AttentionInputSeat {
    float index_qk[640u];
    float q_gate[8192u];
    float k[512u];
    float v[512u];
} Q4AttentionInputSeat;

#endif
