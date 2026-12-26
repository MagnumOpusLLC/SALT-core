#ifndef SALT_FRACTIONAL_H
#define SALT_FRACTIONAL_H
#include "salt/tensorops.h"
#include <string.h>

/* Canonical rounding at storage boundaries, independent of native FP16 ISA. */
static inline uint16_t salt_b16_bits(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
static inline float salt_b16_float(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}
static inline float salt_b16_round(float x) { return salt_b16_float(salt_b16_bits(x)); }

typedef struct {
    uint16_t scale, offset;
    uint8_t codes[16];
} SaltFractionalBlock32;

#ifdef __cplusplus
extern "C" {
#endif
uint16_t salt_fp16_rne(float x);
int salt_fractional_store32(const float *src, SaltFractionalBlock32 *dst);
void salt_fractional_load32(const SaltFractionalBlock32 *src, float *dst);
/* Per row: cols signed bytes and cols/256 correction sums. Shared by every
 * projection in one wave. All output/scratch capacity belongs to the caller. */
int salt_dynamic_i8(const float *x, int cols, int8_t *codes, int32_t *sums, float *scale);
void salt_fractional_decode(const uint8_t *w, const uint16_t *s, const uint16_t *offset,
                            int cols, float *out);
void salt_fractional_i8_rows(const uint8_t *w, const uint16_t *s, const uint16_t *offset,
                             const int8_t *x, const int32_t *sum, const float *sx,
                             int rows, int cols, int batch, int lo, int hi, float *out);
/* Weight-only: inputs and reconstructed weights round to BF16. Accumulate
 * in eight FP32 lanes; one fixed fold. Signed I8 has no minimum. */
void salt_packed_a16_rows(SaltTensorEncoding encoding, const void *w,
                          const uint16_t *s, const uint16_t *offset, const float *bias,
                          const float *x, int rows, int cols, int batch, int lo, int hi, float *out);
#ifdef __cplusplus
}
#endif
#endif
