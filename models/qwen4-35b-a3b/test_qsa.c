/* Long-context QSA: compare bounded selection against an independent full sort. */
#include "runtime.h"
#include "salt/bitmath.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qsa.inc"

static float values[Q4_CONTEXT/4];
static int rank_group(const void *x, const void *y) {
    unsigned a = *(const unsigned *)x, b = *(const unsigned *)y;
    if (values[a] != values[b]) return values[a] > values[b] ? -1 : 1;
    return (a > b) - (a < b);
}
static void check(unsigned n, unsigned tail, int kind) {
    uint16_t out[2052];
    unsigned ids[Q4_CONTEXT/4];
    unsigned char mark[Q4_CONTEXT/4], expected[Q4_CONTEXT/4] = {0};
    assert(n >= 512 && 4*n+tail <= Q4_CONTEXT);
    for (unsigned i = 0; i < n; i++) {
        ids[i] = i;
        values[i] = kind == 0 ? 0 : kind == 1 ? (float)i :
                    kind == 2 ? (float)(n-i) : (float)((i*2654435761u) % 117u);
    }
    memset(out, 0xff, sizeof out);
    qsort(ids, n, sizeof *ids, rank_group);
    for (unsigned i = 0; i < 512; i++) expected[ids[i]] = 1;
    select_blocks(values, n, tail, out, mark);
    assert(memcmp(mark, expected, n) == 0);
    unsigned k = 0;
    for (unsigned i = 0; i < 4*n; i++)
        if (expected[i/4]) { assert(out[k] == i); k++; }
    for (unsigned i = 0; i < tail; i++) { assert(out[k] == 4*n+i); k++; }
    assert(k == 2048+tail && out[k] == UINT16_MAX);
}
int main(void) {
    unsigned sizes[] = {512,513,514,1024,2048,4351,4352}, tests = 0;
    Q4BinTextConfig cfg = {0};
    unsigned char gain[256];
    float x[512];
    cfg.rms_norm_eps = 1e-6f; cfg.rope_theta = 10000000.0f;
    for (unsigned i = 0; i < 128; i++) { gain[2*i] = 128; gain[2*i+1] = 63; }
    for (unsigned i = 0; i < 512; i++) x[i] = 1.0f;
    index_rotate(x, 4, gain, 1, &cfg);
    float inv = salt_rsqrtf(1.0f + cfg.rms_norm_eps);
    for (unsigned h = 0; h < 4; h++) {
        assert(x[h*128] == inv*salt_cosf(1.0f) - inv*salt_sinf(1.0f));
        assert(x[h*128+32] == inv*salt_cosf(1.0f) + inv*salt_sinf(1.0f));
        for (unsigned j = 64; j < 128; j++) assert(x[h*128+j] == inv);
    }
    for (unsigned i = 0; i < sizeof sizes / sizeof *sizes; i++)
        for (unsigned t = 0; t < 4 && 4*sizes[i]+t <= Q4_CONTEXT; t++)
            for (int z = 0; z < 4; z++) { check(sizes[i], t, z); tests++; }
    printf("QSA: %u selections, ties, tails, four-head partial RoPE PASS\n", tests);
    return 0;
}
