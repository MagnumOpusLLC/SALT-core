/* Proposal-only math. No target state, logits, or token predictions as destinations. */
#include "salt/bitmath.h"
#include <math.h>
#ifdef Q4_MTP
#include "mtp.h"
#else
#include "dflash.h"
#endif
enum { H = Q4_H, W = Q4_W, V = Q4_VOCAB, F = Q4_F };
typedef const unsigned char *Weight;
static inline float bf(Weight a, int i) {
    uint32_t u = ((uint32_t)a[i * 2 + 1] << 24) | ((uint32_t)a[i * 2] << 16);
    float v;
    memcpy(&v, &u, 4);
    return v;
}
static inline float sig(float x) { return 1.f / (1.f + salt_expf(-x)); }
static void norm(const float *x, float *y, Weight w, int n, int cols, int offset) {
    for (int t = 0; t < n; t++, x += cols, y += cols) {
        float a = 0;
        for (int i = 0; i < cols; i++)
            a += x[i] * x[i];
        float inv = salt_rsqrtf(a / cols + 1.e-6f);
        for (int i = 0; i < cols; i++)
            y[i] = x[i] * inv * (offset + bf(w, i));
    }
}
/* Workers own disjoint output rows. Keep a 32-lane draft reduction order. */
static void mm_worker(int tid, void *ctx) {
    Q4Engine *e = ctx;
    const int nr = e->mat.rows, nc = e->mat.cols, nb = e->mat.n, bits = e->mat.bits;
    for (int t = 0; t < nb; t++) {
        const int expert = e->mat.routed ? e->work.moe.choices[0].expert[t] : 0;
        const float *x = e->mat.x + ((e->mat.routed && !e->mat.down) ? 0 : t * nc);
        for (int r = nr * tid / Q4_WORKERS; r < nr * (tid + 1) / Q4_WORKERS; r++) {
            int b = (r + expert * nr) * nc;
            float a[32] = {0};
            if (bits == 16) {
                for (int i = 0; i < nc; i += 32)
                    for (int j = 0; j < 32; j++)
                        a[j] += bf(e->mat.w, b + i + j) * x[i + j];
            } else {
                int g = bits == 4 ? 32 : 64;
                for (int i = 0; i < nc; i += 32) {
                    float scale = bf(e->mat.scale, (b + i) / g),
                          bias = bf(e->mat.bias, (b + i) / g);
                    for (int j = 0; j < 32; j++) {
                        int k = b + i + j;
                        int q = bits == 4 ? ((e->mat.w[k / 2] >> (4 * (k & 1))) & 15) : e->mat.w[k];
                        a[j] += (q * scale + bias) * x[i + j];
                    }
                }
            }
            for (int k = 16; k; k /= 2)
                for (int j = 0; j < k; j++)
                    a[j] += a[j + k];
            e->mat.y[t * e->mat.stride + r] = a[0];
        }
    }
}
static int mm(Q4Engine *e, Weight w, Weight scale, Weight bias, const float *x, float *y, int nr,
              int nc, int n, int bits, int down_or_stride) {
    e->mat.x = x;
    e->mat.y = y;
    e->mat.w = w;
    e->mat.scale = scale;
    e->mat.bias = bias;
    e->mat.rows = nr;
    e->mat.cols = nc;
    e->mat.n = n;
    e->mat.bits = bits;
    e->mat.routed = bits == 4;
#ifdef Q4_MTP
    e->mat.down = down_or_stride;
    e->mat.stride = nr;
#else
    e->mat.down = 0;
    e->mat.stride = down_or_stride;
#endif
    return q4_parallel(e, mm_worker);
}
#ifdef Q4_MTP
#define BF(w, x, y, r, c, n)                                                                       \
    do {                                                                                           \
        if (mm(e, (w), NULL, NULL, (x), (y), (r), (c), (n), 16, 0)) return -1;                     \
    } while (0)
#else
#include <unistd.h>
#include <errno.h>
/* Before TARGET, borrow its idle MoE input. Prefix is reserved for attention. */
static int take(Q4Engine *e, size_t pos, size_t bytes, size_t off) {
    unsigned char *p = (unsigned char *)e->work.moe.input;
    if (pos > SIDE_BYTES - HEADER || bytes > SIDE_BYTES - HEADER - pos ||
        off > sizeof e->work.moe.input || bytes > sizeof e->work.moe.input - off)
        return -1;
    while (bytes) {
        ssize_t got = pread(e->side_fd, p + off, bytes, (off_t)(pos + HEADER));
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return -1;
        off += (size_t)got;
        pos += (size_t)got;
        bytes -= (size_t)got;
    }
    return 0;
}
static int project_bf(Q4Engine *e, size_t pos, const float *x, float *y, int nr, int nc, int n) {
    int cap = (int)(sizeof e->work.moe.input / (2u * nc));
    cap -= cap % Q4_WORKERS;
    if (cap <= 0) return -1;
    for (int r = 0; r < nr; r += cap) {
        int k = nr - r < cap ? nr - r : cap;
        if (take(e, pos + 2u * r * nc, 2u * k * nc, 0) ||
            mm(e, (Weight)e->work.moe.input, NULL, NULL, x, y + r, k, nc, n, 16, nr))
            return -1;
    }
    return 0;
}
#define BF(w, x, y, r, c, n)                                                                       \
    do {                                                                                           \
        if (project_bf(e, (w), (x), (y), (r), (c), (n))) return -1;                                \
    } while (0)
#define SMALL(at, bytes)                                                                           \
    do {                                                                                           \
        if (take(e, (at), (bytes), 4096)) return -1;                                               \
    } while (0)
#endif
static void rope(float *x, int pos, Weight gain, int d, int half) {
    norm(x, x, gain, 1, d, 0);
    for (int j = 0; j < half; j++) {
        float a = x[j], b = x[j + half], angle = pos * salt_powf(1.e7f, -(float)j / half);
        float c = salt_cosf(angle), s = salt_sinf(angle);
        x[j] = a * c - b * s;
        x[j + half] = b * c + a * s;
    }
}
static void attend(Q4Engine *e, float *q, float *k, float *v, float *y, int pos, int d,
                   Weight gain) {
    float *a = e->draft_scores;
    for (int h = 0; h < 16; h++) {
        float *u = q + h * (d == 256 ? 512 : 128);
        rope(u, pos, gain, d, d == 256 ? 32 : 64);
        float mx = -INFINITY, den = 0;
        for (int i = 0; i <= pos; i++) {
            float dot = 0;
            for (int j = 0; j < d; j++)
                dot += u[j] * k[(2 * i + h / 8) * d + j];
            a[i] = dot * (d == 256 ? .0625f : .08838834764831845f);
            if (a[i] > mx) mx = a[i];
        }
        for (int i = 0; i <= pos; i++) {
            a[i] = salt_expf(a[i] - mx);
            den += a[i];
        }
        for (int j = 0; j < d; j++) {
            float z = 0;
            for (int i = 0; i <= pos; i++)
                z += a[i] * v[(2 * i + h / 8) * d + j];
            y[h * d + j] = z / den * (d == 256 ? sig(u[256 + j]) : 1.f);
        }
    }
}
static int embed_draft(Q4Engine *e, int id, float *y) {
    return q4_embedding_decode_token(&e->bin, &e->source, id, &e->token_row, y, H);
}
#ifdef Q4_MTP
#include "mtp.inc"
#else
#include "dflash.inc"
#endif
#undef BF
#undef SMALL

/* Row zero was selected by the target. Advance assistant KV only over
 * committed inputs; rejected descendants are overwritten on the next call. */
static int propose(Q4Engine *e, int remaining) {
    int rows = remaining < e->next_width ? remaining : e->next_width;
    if (rows < 2) return 1;
    int start = e->draft_end, n = (int)e->position - start;
    if (n <= 0 || n > e->batch || e->position + rows > Q4_CONTEXT) return -1;
    uint64_t now = salt_manifest_now_ns();
    int confident = draft(e, start, n, rows);
    if (confident < 2 || confident > rows) return -1;
    e->draft_end = (int)e->position;
    e->candidates[0] = e->selected;
    int raw = rows;
    if (!e->blocks && rows > 4 && confident < 4) {
        rows = 4;
        for (int i = 2; i < raw; i++)
            if (terminal(e, e->candidates[i])) {
                e->short_until = e->draft_end + i;
                rows = 2;
                break;
            }
    }
    for (int i = 2; i < rows; i++)
        if (terminal(e, e->candidates[i])) {
            rows = i;
            break;
        }
    uint64_t end = salt_manifest_now_ns();
    salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE, e->position,
                         confident, UINT32_MAX, 95, 0, end, end, raw, rows);
    for (int i = 1; i < rows; i++)
        salt_manifest_record(SALT_MANIFEST_EVENT_STAGE, 0, SALT_MANIFEST_PHASE_DECODE, e->position,
                             i, UINT32_MAX, i == 1 ? 93 : 94, 0, i == 1 ? now : end, end,
                             e->candidates[i - 1], e->candidates[i]);
    return rows;
}
