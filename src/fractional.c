#include "salt/fractional.h"
#include "salt/kernels.h"
#include <math.h>
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#endif

uint16_t salt_fp16_rne(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof bits);
    unsigned sign = (bits >> 16) & 0x8000u, e = (bits >> 23) & 255u, f = bits & 0x7fffffu;
    if (e > 142) return (uint16_t)(sign | (e == 255 && f ? 0x7e00u : 0x7c00u));
    if (e < 102) return (uint16_t)sign;
    unsigned shift = e < 113 ? 126 - e : 13;
    unsigned m = e < 113 ? (f | 0x800000u) : f;
    unsigned sub = (m + ((1u << (shift - 1)) - 1u) + ((m >> shift) & 1u)) >> shift;
    return (uint16_t)(sign | ((e < 113 ? 0 : (e - 112) << 10) + sub));
}

/* Cast only after bounding the input; no dependency on the libc rounding mode. */
static int quant(float x, int lo, int hi) {
    if (x <= lo) return lo;
    if (x >= hi) return hi;
    int n = (int)x;
    float d = x - n;
    if (d > 0.5f || (d == 0.5f && n % 2)) n++;
    if (d < -0.5f || (d == -0.5f && n % 2)) n--;
    return n;
}

static float step(float span, int levels) {
    float v = span / levels;
    return salt_f16_to_f32(salt_fp16_rne(v < 0x1p-24f ? 0x1p-24f : v));
}

int salt_dynamic_i8(const float *x, int cols, int8_t *codes, int32_t *sums, float *scale) {
    if (!x || !codes || !sums || !scale || cols <= 0 || cols % 256) return -1;
    float peak = 0;
    for (int c = 0; c < cols; c++) {
        if (!isfinite(x[c])) return -1;
        float a = fabsf(x[c]);
        if (a > peak) peak = a;
    }
    *scale = step(peak, 127);
    if (!isfinite(*scale)) return -1;
    for (int c = 0; c < cols; c += 256) {
        int sum = 0;
        for (int j = c; j < c + 256; j++) {
            codes[j] = (int8_t)quant(x[j] / *scale, -127, 127);
            sum += codes[j];
        }
        sums[c / 256] = sum;
    }
    return 0;
}

int salt_fractional_store32(const float *src, SaltFractionalBlock32 *dst) {
    float low = src[0], high = src[0];
    for (int i = 0; i < 32; i++) {
        if (!isfinite(src[i])) return -1;
        if (src[i] < low) low = src[i];
        if (src[i] > high) high = src[i];
    }
    float scale = step(high > low ? high - low : fabsf(high), 15);
    if (!isfinite(scale)) return -1;
    dst->scale = salt_fp16_rne(scale);
    dst->offset = salt_fp16_rne(low / scale);
    float off = salt_f16_to_f32(dst->offset);
    if (!isfinite(off)) return -1;
    for (int j = 0; j < 16; j++) {
        int a = quant(src[2*j] / scale - off, 0, 15);
        int b = quant(src[2*j+1] / scale - off, 0, 15);
        dst->codes[j] = (uint8_t)(a | (b << 4));
    }
    return 0;
}

void salt_fractional_load32(const SaltFractionalBlock32 *src, float *dst) {
    float s = salt_f16_to_f32(src->scale), off = salt_f16_to_f32(src->offset);
    for (int i = 0; i < 16; i++) {
        dst[2*i] = ((src->codes[i] & 15) + off) * s;
        dst[2*i+1] = ((src->codes[i] >> 4) + off) * s;
    }
}

void salt_fractional_decode(const uint8_t *w, const uint16_t *s, const uint16_t *offset,
                            int cols, float *out) {
    for (int j = 0; j < cols; j += 256) {
        float a = salt_f16_to_f32(s[j/256]), b = salt_f16_to_f32(offset[j/256]);
        for (int i = j; i < j + 256; i += 2) {
            out[i] = salt_b16_round(((w[i/2] & 15) + b) * a);
            out[i+1] = salt_b16_round(((w[i/2] >> 4) + b) * a);
        }
    }
}

void salt_fractional_i8_rows(const uint8_t *w, const uint16_t *s, const uint16_t *offset,
                             const int8_t *x, const int32_t *sum, const float *sx,
                             int rows, int cols, int batch, int lo, int hi, float *out) {
    /* A full group is bounded by 256*15*127. Integer lanes may be folded
     * in any order. Fractional correction and scale stay ordered by group. */
    const int groups = cols / 256;
    for (int r = lo; r < hi; r++) {
        for (int t = 0; t < batch; t += 8) {
            int n = batch - t < 8 ? batch - t : 8;
            float acc[8] = {0};
            for (int j = 0; j < groups; j++) {
                size_t g = (size_t)r * groups + j;
                const uint8_t *wg = w + g * 128;
                float scale = salt_f16_to_f32(s[g]), off = salt_f16_to_f32(offset[g]);
                int dot[8] = {0};
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t partial[8] = {0};
                for (int k = 0; k < 128; k += 16) {
                    uint8x16_t packed = vld1q_u8(wg+k);
                    uint8x16x2_t pair = vzipq_u8(vandq_u8(packed, vdupq_n_u8(15)), vshrq_n_u8(packed,4));
                    for (int i = 0; i < n; i++) {
                        const int8_t *a = x + (size_t)(t+i)*cols + j*256 + 2*k;
                        partial[i] = vdotq_s32(partial[i], vreinterpretq_s8_u8(pair.val[0]), vld1q_s8(a));
                        partial[i] = vdotq_s32(partial[i], vreinterpretq_s8_u8(pair.val[1]), vld1q_s8(a+16));
                    }
                }
                for (int i = 0; i < n; i++) dot[i] = vaddvq_s32(partial[i]);
#else
                for (int i = 0; i < n; i++) {
                    const int8_t *a = x + (size_t)(t+i)*cols + j*256;
                    for (int k = 0; k < 128; k++)
                        dot[i] += (wg[k] & 15) * a[2*k] + (wg[k] >> 4) * a[2*k+1];
                }
#endif
                for (int i = 0; i < n; i++) {
                    float correction = off * sum[(size_t)(t+i)*groups + j];
                    acc[i] += ((float)dot[i] + correction) * scale;
                }
            }
            for (int i = 0; i < n; i++) out[(size_t)(t+i)*rows + r] = acc[i] * sx[t+i];
        }
    }
}

void salt_packed_a16_rows(SaltTensorEncoding encoding, const void *w,
                          const uint16_t *s, const uint16_t *offset, const float *bias,
                          const float *x, int rows, int cols, int batch, int lo, int hi, float *out) {
    int fractional = encoding == SALT_TENSOR_ENCODING_FRACTIONAL_Q4;
    int signed8 = encoding == SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
    int width = fractional ? 256 : 32;
    for (int r = lo; r < hi; r++) {
        for (int t = 0; t < batch; t += 8) {
            int n = batch - t < 8 ? batch - t : 8;
            float acc[8][8] = {{0}};
            for (int c = 0; c < cols; c += width) {
                size_t first = (size_t)r * cols + c;
                float a = salt_f16_to_f32(s[first/width]);
                float b = signed8 ? 0.0f : salt_f16_to_f32(offset[first/width]);
                for (int k = 0; k < width; k += 8) {
                    float weights[8];
                    for (int i = 0; i < 8; i++) {
                        size_t at = first + k + i;
                        int q = signed8 ? ((const int8_t *)w)[at] :
                                (((const uint8_t *)w)[at/2] >> ((i & 1)*4)) & 15;
                        weights[i] = salt_b16_round(fractional ? (q+b)*a : q*a+b);
                    }
                    for (int j = 0; j < n; j++) {
                        const float *v = x + (size_t)(t+j)*cols + c + k;
                        for (int i = 0; i < 8; i++) acc[j][i] += weights[i] * salt_b16_round(v[i]);
                    }
                }
            }
            for (int j = 0; j < n; j++) {
                float *v = acc[j];
                float a = (v[0]+v[4]) + (v[2]+v[6]);
                float b = (v[1]+v[5]) + (v[3]+v[7]);
                out[(size_t)(t+j)*rows+r] = salt_b16_round((a+b) + (bias ? bias[r] : 0.0f));
            }
        }
    }
}
