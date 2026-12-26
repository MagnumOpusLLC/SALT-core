/* Glimmer ViT-G/14 still-image part of EMBED. No language K/V, weight
 * banks, or draft rows are live here. Image scratch retires before text
 * layer 0; the long CUDA profile uses its score seats for image attention. */
#include "glimmer.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"
#include "salt/manifest.h"
#include <math.h>
#include <string.h>

typedef char ImageWorkspaceFits[
    sizeof(GlVisionScratch) <= CONTEXT * H * sizeof(float) &&
    VI_ROWS * VI_D <= MAX_BATCH * Q && VI_ROWS * VI_D <= MAX_BATCH * H &&
    VI_ROWS * VI_F <= MAX_BATCH * F && VI_ROWS / 4 * VI_A <= MAX_BATCH * H &&
    VI_INPUT <= VI_D && VI_F * VI_D <= VI_A * H ? 1 : -1];

static float unpack(uint16_t b) {
    uint32_t word = (uint32_t)b << 16;
    float value;
    memcpy(&value, &word, sizeof value);
    return value;
}

static int read_words(Glimmer *g, Source s, uint16_t *out, size_t n) {
    if (gl_read(s, 0, out, n * sizeof(*out))) return -1;
    g->vision.read_bytes += n * sizeof(*out);
    return 0;
}

static int read_vector(Glimmer *g, Source s, float *out, int count) {
    uint16_t *buf = g->phase.image.vector;
    if (count > VI_F || read_words(g, s, buf, count)) return -1;
    for (int i = 0; i < count; i++) out[i] = unpack(buf[i]);
    return 0;
}

#ifdef GL_LONG_CUDA
/* Private model launches; no changes to the shared executor or device ABI. */
int gl_cuda_image_block(Glimmer *g, int n, float scale);
int gl_cuda_image_norm(Glimmer *g, int n);
int gl_cuda_image_bf16(Glimmer *g, const float *x, float *out, int batch,
                       int rows, int cols, int activate);
#endif
#ifndef GL_LONG_CUDA
#define GL_IMAGE_EXP salt_expf
#include "vision_gelu.inc"
#undef GL_IMAGE_EXP

typedef struct {
    Glimmer *g;
    const float *x, *bias;
    float *out;
    int batch, rows, cols, activate;
#ifdef GL_INT4
    const uint16_t *scale, *minimum;
    SaltTensorEncoding encoding;
#endif
} VisionLinear;

static void linear_worker(int worker, void *context) {
    const VisionLinear *job = context;
    int end = job->rows * (worker + 1) / job->g->workers;
    const uint16_t *w = job->g->phase.image.weight;
#ifdef GL_INT4
    if (job->scale) {
        int begin = job->rows * worker / job->g->workers;
        salt_packed_a16_rows(job->encoding, w, job->scale, job->minimum, job->bias, job->x,
                             job->rows, job->cols, job->batch, begin, end, job->out);
        if (job->activate) {
            for (int t = 0; t < job->batch; t++) {
                float *y = job->out + t * job->rows;
                for (int r = begin; r < end; r++) y[r] = salt_b16_round(gl_image_gelu(y[r]));
            }
        }
        return;
    }
#endif
    /* Keep complete weight rows hot over all patches, without changing
     * the shared eight-lane BF16 fold or splitting any dot product. */
    for (int r = job->rows * worker / job->g->workers; r < end; r += 16) {
        int count = end - r < 16 ? end - r : 16;
        for (int t = 0; t < job->batch; t++) {
            float *y = job->out + t * job->rows + r;
            salt_bf16_matvec(w + r * job->cols, count, job->cols,
                             job->x + t * job->cols, job->bias ? job->bias + r : NULL, y);
            if (job->activate)
                for (int j = 0; j < count; j++) y[j] = gl_image_gelu(y[j]);
        }
    }
}

static int linear(Glimmer *g, Source w, const GlVisionPair *pair, const float *x, float *out,
                  int batch, int rows, int cols, int activate) {
    GlVisionScratch *s = &g->phase.image;
    size_t n = (size_t)rows * cols;
    VisionLinear job = {.g=g, .x=x, .bias=pair ? s->bias : NULL, .out=out,
                        .batch=batch, .rows=rows, .cols=cols, .activate=activate};
    if (pair && read_vector(g, pair->bias, s->bias, rows)) return -1;
#ifdef GL_INT4
    if (pair) {
        /* The same retired BF16 plane holds codes followed by FP16 metadata. */
        int eight = pair->encoding == SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
        size_t words = n / (eight ? 2 : 4), groups = n / 32;
        uint16_t *scales = s->weight + words;
        if (words + groups * (eight ? 1 : 2) > VI_A * H ||
            read_words(g, w, s->weight, words) || read_words(g, pair->scale, scales, groups) ||
            (!eight && read_words(g, pair->minimum, scales + groups, groups))) return -1;
        job.scale = scales;
        job.minimum = eight ? NULL : scales + groups;
        job.encoding = pair->encoding;
#if defined(GL_METAL) || defined(GL_CUDA)
        /* Reuse the already device-visible pre-residual view. The tower
         * has no dependency on language bank residency or readiness. */
        GlProjection *p = g->device.job;
        uintptr_t base = (uintptr_t)g;
        size_t from = (uintptr_t)x - base, to = (uintptr_t)out - base;
        if (from > UINT32_MAX || to > UINT32_MAX || from > g->work_bytes || to > g->work_bytes ||
            (size_t)batch*cols*sizeof(float) > g->work_bytes-from ||
            (size_t)batch*rows*sizeof(float) > g->work_bytes-to) return -1;
        *p = (GlProjection){.values=(uint32_t)offsetof(Glimmer, phase.image.weight),
            .scales=(uint32_t)((uintptr_t)scales-base),
            .biases=eight ? 0 : (uint32_t)((uintptr_t)(scales+groups)-base),
            .input=(uint32_t)from, .output=(uint32_t)to, .rows=rows, .cols=cols,
            .batch=batch, .a16=pair->encoding, .bias=(uint32_t)offsetof(Glimmer, phase.image.bias)};
        if (gl_device_run(&g->device, 1)) return -1;
        g->gpu_vision++;
        if (activate) for (int r=0; r<rows*batch; r++) out[r]=salt_b16_round(gl_image_gelu(out[r]));
        return 0;
#endif
    } else
#endif
    if (n > sizeof s->weight / sizeof *s->weight || read_words(g, w, s->weight, n)) return -1;
    return salt_attn_pool_run_n(&g->pool, g->workers, linear_worker, &job);
}

static int layer_norm(Glimmer *g, const GlVisionPair *p, const float *x, float *out) {
    GlVisionScratch *s = &g->phase.image;
    if (read_vector(g, p->weight, s->gain, VI_D) || read_vector(g, p->bias, s->bias, VI_D))
        return -1;
    for (int t = 0; t < 4 * g->vision.tokens; t++, x += VI_D, out += VI_D) {
        float mean = 0, variance = 0;
        for (int j = 0; j < VI_D; j++) mean += x[j];
        mean /= VI_D;
        for (int j = 0; j < VI_D; j++) {
            float d = x[j] - mean;
            variance += d * d;
        }
        float inv = salt_rsqrtf(variance / VI_D + 1e-5f);
        for (int j = 0; j < VI_D; j++) out[j] = (x[j] - mean) * inv * s->gain[j] + s->bias[j];
    }
    return 0;
}

#else
/* The BF16 patch and merger weights share the layer-weight seat. */
static int linear(Glimmer *g, Source w, const GlVisionPair *pair, const float *x, float *out,
                  int batch, int rows, int cols, int activate) {
    size_t count = (size_t)rows * cols;
    if (pair || count > VI_A * H || cols % 8 ||
        read_words(g, w, g->phase.image.weight, count) ||
        gl_cuda_image_bf16(g, x, out, batch, rows, cols, activate)) return -1;
    g->gpu_vision++;
    return 0;
}

static int norm_parameters(Glimmer *g, const GlVisionPair *p, int slot) {
    GlLongVision *v = &gl_long(g)->view.image;
    return read_vector(g, p->weight, v->gain[slot], VI_D) ||
           read_vector(g, p->bias, v->shift[slot], VI_D);
}

static int layer_norm(Glimmer *g, const GlVisionPair *p, const float *x, float *out) {
    if (x != gl_long(g)->view.image.norm || out != x || norm_parameters(g, p, 0)) return -1;
    return gl_cuda_image_norm(g, 4 * g->vision.tokens);
}
#endif

/* Glimmer 1.5 uses ij positions: the fast axis of the patch raster is
 * width. The learned table is sampled at patch centers. This is separate
 * from the one-based (x,y) coordinates for the rotary transform. */
void gl_image_add_position(const uint16_t *table, float *out, int t, int height, int width) {
    float a = (t / width + 0.5f) * (VI_SIDE / (float)height) - 0.5f;
    float b = (t % width + 0.5f) * (VI_SIDE / (float)width) - 0.5f;
    /* Upsampling can place an outer center just outside the learned grid.
     * Use zero padding, not negative coefficients from truncation to zero. */
    int ia = a < 0 ? -1 : (int)a, ib = b < 0 ? -1 : (int)b;
    float da = a - ia, db = b - ib;
    for (int i = 0; i < 2 && ia + i < VI_SIDE; i++)
        for (int j = 0; j < 2 && ib + j < VI_SIDE; j++) {
            if (ia+i < 0 || ib+j < 0) continue;
            float coeff = (i ? da : 1.0f - da) * (j ? db : 1.0f - db);
            const uint16_t *row = table + ((ia + i) * VI_SIDE + ib + j) * VI_D;
            for (int d = 0; d < VI_D; d++) out[d] += coeff * unpack(row[d]);
        }
}

#ifdef GL_LONG_CUDA
#define VI_PLANE(g, name) (gl_long(g)->view.image.name)
#define VI_ROTARY(g) (&gl_long(g)->view.image)
typedef GlLongVision GlRotaryImage;
#else
#define VI_PLANE(g, name) ((g)->name)
#define VI_ROTARY(g) (&(g)->phase.image)
typedef GlVisionScratch GlRotaryImage;
#endif

static int patches(Glimmer *g) {
    GlVision *v = &g->vision;
    GlVisionScratch *s = &g->phase.image;
    int n = v->width * v->height;
    for (int t = 0; t < n; t++) {
        int y = t / v->width, x = t % v->width;
        float *dest = VI_PLANE(g, up) + t * VI_INPUT;
        /* A still is two identical frames: T,C,Y,X inside each patch. */
        for (int c = 0; c < 3; c++)
            for (int i = 0; i < VI_PATCH; i++)
                for (int j = 0; j < VI_PATCH; j++) {
                    int pixel = ((y * VI_PATCH + i) * v->width + x) * VI_PATCH + j;
                    float u = GL_IMAGE_RGB(g)[3 * pixel + c] * (1.0f / 255.0f);
                    dest[(c * VI_PATCH + i) * VI_PATCH + j] = (u - 0.5f) * 2.0f;
                }
        memcpy(dest + VI_INPUT / 2, dest, VI_INPUT / 2 * sizeof(float));
    }
    if (linear(g, v->patch, NULL, VI_PLANE(g, up), VI_PLANE(g, norm), n, VI_D, VI_INPUT, 0) ||
        read_words(g, v->position, s->weight, VI_ROWS * VI_D)) return -1;
    for (int t = 0; t < n; t++) {
        gl_image_add_position(s->weight, VI_PLANE(g, norm) + t * VI_D, t, v->height, v->width);
        for (int j = 0; j < VI_DIM / 2; j++) {
            int coord = j < VI_DIM / 4 ? t % v->width : t / v->width;
            float angle = (coord + 1) / salt_powf(10000.0f, (float)(j % (VI_DIM / 4)) / (VI_DIM / 4));
            VI_ROTARY(g)->cosine[t][j] = salt_cosf(angle);
            VI_ROTARY(g)->sine[t][j] = salt_sinf(angle);
        }
    }
    return layer_norm(g, &v->pre, VI_PLANE(g, norm), VI_PLANE(g, norm));
}

#if !defined(GL_LONG_CUDA) || defined(GL_IMAGE_TEST)
static void rotate_heads(float *x, const GlRotaryImage *s, int t) {
    for (int j = 0; j < VI_DIM / 2; j++) {
        float a = x[j], b = x[j + VI_DIM / 2];
        x[j] = a * s->cosine[t][j] - b * s->sine[t][j];
        x[j + VI_DIM / 2] = b * s->cosine[t][j] + a * s->sine[t][j];
    }
}

#ifdef GL_LONG_CUDA
/* Keep the original raster addresses. Window layers use only their 32x32
 * patch rectangle, including short right and bottom edges. */
typedef struct { const float *keys, *values; int start, pitch, width; } ImageWindow;
static const float *window_row(const void *context, int value, int position,
                               int head, int dim) {
    const ImageWindow *w = context;
    int row = w->start + (position / w->width) * w->pitch + position % w->width;
    return (value ? w->values : w->keys) + row * VI_D + head * dim;
}
#endif
static void image_attention(int worker, void *context) {
    Glimmer *g = context;
    int n = g->vision.tokens * 4;
    SaltAttnKvSpan span = {VI_PLANE(g, gated), VI_PLANE(g, attention), n};
    SaltAttnHeadFold fold = {.scores = g->pool.asc8 + (size_t)worker * 8 * CONTEXT,
        .row_count = n, .head_dim = VI_DIM, .kv_row_stride = VI_D,
        .score_scale = 1.0f / salt_sqrtf(VI_DIM), .spans = &span, .span_count = 1};
#ifdef GL_LONG_CUDA
    int width = g->vision.width, height = g->vision.height;
    int local = g->vision.completed % 4 != 3 && g->vision.completed != VI_LAYERS-1 &&
                (width > VI_SIDE || height > VI_SIDE);
    ImageWindow window = {span.keys, span.values, 0, width, 0};
    if (local) {
        fold.spans = NULL;
        fold.span_count = fold.kv_row_stride = 0;
        fold.row_resolver = window_row;
        fold.row_context = &window;
    }
#endif
    g->errors[worker] = 0;
    /* Each worker exclusively rotates and consumes its assigned heads. */
    for (int h = worker; h < VI_HEADS; h += g->workers) {
        fold.kv_head = h;
        for (int t = 0; t < n; t++) {
            int at = t * VI_D + h * VI_DIM;
            rotate_heads(VI_PLANE(g, queries) + at, VI_ROTARY(g), t);
            rotate_heads(VI_PLANE(g, gated) + at, VI_ROTARY(g), t);
        }
        for (int t = 0; t < n; t++) {
            int at = t * VI_D + h * VI_DIM;
#ifdef GL_LONG_CUDA
            if (local) {
                int y = t / width / VI_SIDE * VI_SIDE, x = t % width / VI_SIDE * VI_SIDE;
                window.start = y * width + x;
                window.width = width-x < VI_SIDE ? width-x : VI_SIDE;
                fold.row_count = window.width * (height-y < VI_SIDE ? height-y : VI_SIDE);
            }
#endif
            fold.query = VI_PLANE(g, queries) + at;
            fold.output = VI_PLANE(g, up) + at;
            if (salt_attn_head_fold(&fold)) { g->errors[worker] = 1; return; }
        }
    }
}

#ifdef GL_IMAGE_TEST
int gl_image_test_fold(Glimmer *g) {
    return salt_attn_pool_run_n(&g->pool, g->workers, image_attention, g);
}
#endif
#endif

#ifndef GL_LONG_CUDA
static int block(Glimmer *g, const GlVisionLayer *l, int n) {
    float *x = VI_PLANE(g, norm), *z = VI_PLANE(g, projected);
    if (layer_norm(g, &l->norm1, x, z) ||
        linear(g, l->q.weight, &l->q, z, VI_PLANE(g, queries), n, VI_D, VI_D, 0) ||
        linear(g, l->k.weight, &l->k, z, VI_PLANE(g, gated), n, VI_D, VI_D, 0) ||
        linear(g, l->v.weight, &l->v, z, VI_PLANE(g, attention), n, VI_D, VI_D, 0) ||
        salt_attn_pool_run_n(&g->pool, g->workers, image_attention, g)) return -1;
    for (int w = 0; w < g->workers; w++) if (g->errors[w]) return -1;
    if (linear(g, l->out.weight, &l->out, VI_PLANE(g, up), z, n, VI_D, VI_D, 0)) return -1;
    for (int j = 0; j < n * VI_D; j++) x[j] += z[j];
    if (layer_norm(g, &l->norm2, x, z) ||
        linear(g, l->fc1.weight, &l->fc1, z, VI_PLANE(g, mlp), n, VI_F, VI_D, 1) ||
        linear(g, l->fc2.weight, &l->fc2, VI_PLANE(g, mlp), z, n, VI_D, VI_F, 0)) return -1;
    for (int j = 0; j < n * VI_D; j++) x[j] += z[j];
    return 0;
}

#else
static int block(Glimmer *g, const GlVisionLayer *l, int n) {
    GlLongVision *v = &gl_long(g)->view.image;
    const GlVisionPair *pairs[] = {&l->q, &l->k, &l->v, &l->out, &l->fc1, &l->fc2};
    const float *inputs[] = {v->projected, v->projected, v->projected, v->up, v->projected, v->mlp};
    float *outputs[] = {v->queries, v->gated, v->attention, v->projected, v->mlp, v->projected};
    size_t used = 0;
    if (norm_parameters(g, &l->norm1, 0) || norm_parameters(g, &l->norm2, 1)) return -1;
    /* No write to the next layer's seat before the block's completion. */
    for (int i = 0; i < 6; i++) {
        const GlVisionPair *p = pairs[i];
        int rows = i == 4 ? VI_F : VI_D, cols = i == 5 ? VI_F : VI_D;
        int eight = p->encoding == SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
        size_t elements = (size_t)rows * cols, words = elements / (eight ? 2 : 4);
        size_t groups = elements / 32, end = used + words + groups * (eight ? 1 : 2);
        if (end > VI_A * H || (!eight && p->encoding != SALT_TENSOR_ENCODING_AFFINE_Q4_F16)) return -1;
        uint16_t *values = g->phase.image.weight + used, *scales = values + words;
        if (read_words(g, p->weight, values, words) || read_words(g, p->scale, scales, groups) ||
            (!eight && read_words(g, p->minimum, scales + groups, groups)) ||
            read_vector(g, p->bias, v->bias[i], rows)) return -1;
#define IMAGE_OFFSET(ptr) ((uint32_t)((uintptr_t)(ptr) - (uintptr_t)g))
        v->projection[i] = (GlProjection){.values=IMAGE_OFFSET(values), .scales=IMAGE_OFFSET(scales),
            .biases=eight ? 0 : IMAGE_OFFSET(scales + groups), .bias=IMAGE_OFFSET(v->bias[i]),
            .input=IMAGE_OFFSET(inputs[i]), .output=IMAGE_OFFSET(outputs[i]), .rows=rows, .cols=cols,
            .batch=n, .a16=p->encoding};
#undef IMAGE_OFFSET
        used = end;
    }
    if (gl_cuda_image_block(g, n, 1.0f / salt_sqrtf(VI_DIM))) return -1;
    g->gpu_vision += 6;
    return 0;
}
#endif

int gl_image_encode(Glimmer *g) {
    GlVision *v = &g->vision;
    uint64_t begin = salt_manifest_now_ns();
    if (!v->enabled || v->first < 1 || v->tokens < 1 || v->first + v->tokens >= g->count ||
        v->height < 2 || v->width < 2 || v->height > GL_IMAGE_SIDE || v->width > GL_IMAGE_SIDE ||
        v->height % 2 || v->width % 2 || v->height * v->width != 4 * v->tokens || patches(g)) return -1;
    for (int i = 0; i < VI_LAYERS; i++) {
        if (block(g, v->layers + i, 4 * v->tokens) || gl_memory(g, NULL)) return -1;
        v->completed++;
    }
    if (layer_norm(g, &v->post, VI_PLANE(g, norm), VI_PLANE(g, norm))) return -1;
    /* Pixel unshuffle: four neighbors per channel, not four whole rows. */
    for (int t = 0; t < v->tokens; t++) {
        int base = t / (v->width / 2) * 2 * v->width + t % (v->width / 2) * 2;
        for (int d = 0; d < VI_D; d++)
            for (int k = 0; k < 4; k++)
                VI_PLANE(g, up)[(t * VI_D + d) * 4 + k] = VI_PLANE(g, norm)[(base + k / 2 * v->width + k % 2) * VI_D + d];
    }
#ifdef GL_LONG_CUDA
    /* Image tokens may straddle a causal chunk. Retain only their projected
     * embedding rows while language attention reuses the image work view. */
    float *out = gl_long(g)->image_rows;
#else
    float *out = g->states + v->first * H;
#endif
    if (linear(g, v->adapter1, NULL, VI_PLANE(g, up), VI_PLANE(g, projected), v->tokens, VI_A, VI_D * 4, 1) ||
        linear(g, v->adapter2, NULL, VI_PLANE(g, projected), VI_PLANE(g, up), v->tokens, VI_A, VI_A, 1) ||
        linear(g, v->projection, NULL, VI_PLANE(g, up), out, v->tokens, H, VI_A, 0)) return -1;
    for (int i = 0; i < v->tokens * H; i++) if (!isfinite(out[i])) return -1;
    v->ns = salt_manifest_now_ns() - begin;
    return gl_memory(g, NULL);
}
