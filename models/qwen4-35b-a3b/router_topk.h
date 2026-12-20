#ifndef SALT_QWEN4_ROUTER_TOPK_H
#define SALT_QWEN4_ROUTER_TOPK_H

#include <stdint.h>

/* Caller-owned tentative routing result; never a resource/commit authority. */
typedef struct {
    int32_t expert[8];
    float weight[8];
} Q4RouterChoice;

/* Select eight highest finite logits, ties by lower expert ID; normalize only
 * the selected logits using Salt's self-owned exponential. No allocation. */
int q4_router_topk(const float *scores, uint32_t experts, uint32_t topk,
                   Q4RouterChoice *choice);

#endif
