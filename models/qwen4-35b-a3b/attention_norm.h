/* Qwen4 QSA query/gate split and zero-centered per-head Q/K RMSNorm. */
#ifndef SALT_QWEN4_ATTENTION_NORM_H
#define SALT_QWEN4_ATTENTION_NORM_H

#include "attention_input.h"

/* Load once into an initialization-owned seat, never in the token path. */
typedef struct Q4AttentionNormSeat {
    unsigned char q_weight[512u];
    unsigned char k_weight[512u];
    unsigned ready;
} Q4AttentionNormSeat;

typedef struct Q4AttentionNormOutput {
    float q[4096u];
    float gate[4096u];
    float k[512u];
} Q4AttentionNormOutput;

int q4_attention_norm_load(const Q4Bin *bin, const Q4AttentionSource *source,
                           Q4AttentionNormSeat *seat);
int q4_attention_split_norm(const Q4BinTextConfig *config,
                            const Q4AttentionNormSeat *seat,
                            const Q4AttentionInputSeat *input,
                            Q4AttentionNormOutput *output);
/* In-place partial RoPE on the tentative normalized Q/K; gate is untouched. */
int q4_attention_rope_apply(const Q4BinTextConfig *config,
                            uint32_t position, Q4AttentionNormOutput *output);

#endif
