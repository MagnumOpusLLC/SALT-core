/* Host-side selection contract. No CUDA runtime or weight payload. */
#include "gpu_cuda_q4_plan.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    SaltTensorDesc t = {0};
    SaltTensorDeviceBatch b = {0};
    SaltQ4Policy warp = {SALT_Q4_WARP, 0, 0, 0, 0, SALT_Q4_TILE8};
    SaltQ4Policy six = {SALT_Q4_SIX, 0, 0, 0, 0, SALT_Q4_TILE8};
    SaltQ4Policy panel = {SALT_Q4_PANEL, 19968, 6656, 6656, 19968, SALT_Q4_PACKED8};
    t.rows = 6656;
    t.cols = 19968;
    t.storage.encoding = SALT_TENSOR_ENCODING_AFFINE_Q4;
    t.storage.group_size = 64;
    b.tensor_table = &t;
    b.tensor_count = 1;
    b.tensor_stride = sizeof t;
    b.selector_offset = SALT_TENSOR_NO_OFFSET;
    b.input_stride = t.cols * sizeof(float);
    b.destination_stride = t.rows * sizeof(float);
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_INVALID);
    for (b.complete_count = 1; b.complete_count <= 513; ++b.complete_count) {
        unsigned n = b.complete_count;
        assert(salt_q4_select(&warp, &b, 0) == (n < 8 || n > 512 ? SALT_Q4_PAIR :
                n <= 64 ? SALT_Q4_BATCH64 : SALT_Q4_BATCH512));
        assert(salt_q4_select(&six, &b, 0) == SALT_Q4_TILE6);
        assert(salt_q4_select(&panel, &b, 0) == (n <= 8 ? SALT_Q4_FIXED :
                n < 16 ? SALT_Q4_TILE8 : SALT_Q4_PANEL2));
        assert(salt_q4_select(&panel, &b, 1) == (n == 1 ? SALT_Q4_ROW :
                n <= 8 ? SALT_Q4_TILE8 : SALT_Q4_INVALID));
    }
    t.cols = 4096; /* same output width, different reduction */
    b.input_stride = t.cols * sizeof(float);
    b.complete_count = 8;
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_PACKED8);
    b.complete_count = 16;
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_PANEL4);
    b.destination_stride++;
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_INVALID);
    b.destination_stride--;
    b.selector_offset = 0;
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_INVALID);
    b.selector_offset = SALT_TENSOR_NO_OFFSET;
    t.storage.group_size = 32;
    assert(salt_q4_select(&panel, &b, 0) == SALT_Q4_INVALID);
    puts("PASS dense Q4 TensorOps selection: widths 1..513, circular, shape, stride, selector, group");
    return 0;
}
