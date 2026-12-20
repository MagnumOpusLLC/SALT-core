#include "router_topk.h"
#include "salt/bitmath.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>

static int overlaps(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t left = (uintptr_t)a, right = (uintptr_t)b;
    if (left > UINTPTR_MAX - an || right > UINTPTR_MAX - bn) return 1;
    return left < right + bn && right < left + an;
}

int q4_router_topk(const float *scores, uint32_t experts, uint32_t topk,
                   Q4RouterChoice *choice) {
    int32_t ids[8];
    float ranked[8], weights[8];
    double sum = 0.0;
    if (!scores || !choice || experts != 256u || topk != 8u ||
        overlaps(scores, (size_t)experts * sizeof *scores,
                 choice, sizeof *choice)) return -1;
    for (uint32_t e = 0; e < experts; e++)
        if (!isfinite(scores[e])) return -1;
    for (uint32_t rank = 0; rank < topk; rank++) {
        ids[rank] = -1;
        ranked[rank] = -INFINITY;
    }
    for (uint32_t e = 0; e < experts; e++) {
        uint32_t rank = 0;
        while (rank < topk && ids[rank] >= 0 &&
               scores[e] <= ranked[rank]) rank++;
        if (rank == topk) continue;
        for (uint32_t move = topk - 1u; move > rank; move--) {
            ids[move] = ids[move - 1u];
            ranked[move] = ranked[move - 1u];
        }
        ids[rank] = (int32_t)e;
        ranked[rank] = scores[e];
    }
    if (ids[topk - 1u] < 0) return -1;
    for (uint32_t rank = 0; rank < topk; rank++) {
        weights[rank] = salt_expf(ranked[rank] - ranked[0]);
        if (!isfinite(weights[rank]) || weights[rank] < 0.0f) return -1;
        sum += (double)weights[rank];
    }
    if (!(sum > 0.0) || !isfinite(sum)) return -1;
    for (uint32_t rank = 0; rank < topk; rank++) {
        choice->expert[rank] = ids[rank];
        choice->weight[rank] = (float)((double)weights[rank] / sum);
    }
    return 0;
}
