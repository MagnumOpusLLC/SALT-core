/* Model-owned hyper-connection expansion, before the first layer. */
#ifndef SALT_QWEN4_HYPER_H
#define SALT_QWEN4_HYPER_H

#include "bin.h"


#define Q4_HYPER_LOWRANK 256u
#define Q4_HYPER_INJECT 4u
#define Q4_HYPER_WIDTH 8192u

/* One caller-owned, initialization-budgeted BF16 normalization vector. */
typedef struct Q4HyperNormSeat {
    unsigned char weights[Q4_HYPER_WIDTH * 2u];
} Q4HyperNormSeat;

/* MLX's tile(h, (1, 1, hc_count)): repeat the complete hidden row in
 * contiguous stream order. Both seats must be disjoint and boot-owned.
 * Refuse insufficient capacity without writing to the output. */
int q4_hyper_expand(const Q4BinTextConfig *config,
                    const float *embedding, size_t embedding_floats,
                    float *hyper, size_t hyper_floats);

/* Read only the bound vector from the authenticated bin FD. Normalize each
 * 2048-element stream separately, then apply the flat zero-centered gain.
 * The read and arithmetic never allocate; output is tentative until commit. */
int q4_hyper_read_norm(const Q4Bin *bin, const Q4HyperSource *source,
                       Q4HyperNormSeat *seat);
int q4_hyper_normalize(const Q4BinTextConfig *config,
                       const Q4HyperNormSeat *seat,
                       const float *hyper, size_t hyper_floats,
                       float *normalized, size_t normalized_floats);

void q4_mix_finish(const Q4BinTextConfig *config, const float *normalized,
                   const float *down, const float *up, float *mixed, float *inject,
                   uint32_t first, uint32_t end);
/* Attention residual: stream s receives hyper[s,i] + output[i]*inject[s].
 * Prior and tentative seats are distinct and caller-owned; no publication. */
int q4_hyper_inject(const Q4BinTextConfig *config,
                    const float *hyper, size_t hyper_floats,
                    const float *branch, size_t branch_floats,
                    const float *inject, size_t inject_floats,
                    float *next, size_t next_floats);

#endif
