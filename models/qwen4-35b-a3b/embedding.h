/* Model-owned selected token embedding; no vocabulary-table residency. */
#ifndef SALT_QWEN4_EMBEDDING_H
#define SALT_QWEN4_EMBEDDING_H

#include "bin.h"

/* Seat and output belong to the initialization-owned activation layout.
 * A failed source read leaves output untouched; the seat is not READY.
 * Uses Salt's existing affine-Q4 arithmetic, not an alternate decoder. */
int q4_embedding_decode_token(const Q4Bin *bin,
                               const Q4BinSourceBook *source,
                               uint32_t token, Q4TokenRowSeat *seat,
                               float *output, size_t output_floats);

#endif
