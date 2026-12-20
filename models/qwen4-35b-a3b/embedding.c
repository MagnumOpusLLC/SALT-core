#include "embedding.h"
#include "salt/kernels.h"

int q4_embedding_decode_token(const Q4Bin *bin,
                               const Q4BinSourceBook *source,
                               uint32_t token, Q4TokenRowSeat *seat,
                               float *output, size_t output_floats) {
    if (!seat || !output || output_floats < 2048u ||
        q4_bin_read_embedding_row(bin, source, token, seat)) return -1;
    salt_q4_decode(seat->values, seat->scales, seat->biases, 2048, output);
    return 0;
}
