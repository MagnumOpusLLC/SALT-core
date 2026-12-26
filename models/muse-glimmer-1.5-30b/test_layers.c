/* Exercise physical row partitioning, the batch tail and wrapped chronology
 * through the production Glimmer cells, with a small, deterministic fixture. */
#include "glimmer.h"
#include "salt/kernels.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef GL_METAL_RUNWAY
#include <time.h>
#endif

enum { ROWS = 17 };

/* Two independent coordinate ramps in the real BF16 table layout. Their
 * interpolated values must follow raster order, even on a non-square grid.
 * Use the integer grid indexes as the oracle, not the production flat t. */
static void image_positions(Glimmer *g) {
    uint16_t *table = g->phase.image.weight;
    memset(table, 0, VI_ROWS * VI_D * sizeof *table);
    for (int i = 0; i < VI_SIDE; i++) {
        for (int j = 0; j < VI_SIDE; j++) {
            uint16_t *row = table + (i * VI_SIDE + j) * VI_D;
            /* 128..159 have consecutive exact BF16 representations. */
            row[0] = (uint16_t)(0x4300 + i);
            row[1] = (uint16_t)(0x4300 + j);
            row[2 + 2 * (i % 2) + j % 2] = 0x3f80;
        }
    }
    const int grids[][2] = {{4, 8}, {8, 4}, {14, 12}, {12, 14}, {8, 8}, {32, 32}, {2, 32}, {32, 2}};
    for (size_t k = 0; k < sizeof grids / sizeof grids[0]; k++) {
        int height = grids[k][0], width = grids[k][1], t = 0;
        for (int i = 0; i < height; i++) {
            for (int j = 0; j < width; j++, t++) {
                float *out = g->norm + t * VI_D;
                memset(out, 0, VI_D * sizeof *out);
                out[0] = 1.0f;
                gl_image_add_position(table, out, t, height, width);
                double y = 127.5 + (i + 0.5) * VI_SIDE / height;
                double x = 127.5 + (j + 0.5) * VI_SIDE / width;
                assert(fabs(out[0] - (y + 1.0)) < 0.00005);
                assert(fabs(out[1] - x) < 0.00005);
                if (height == 4 && width == 8)
                    for (int n = 2; n < 6; n++) assert(out[n] == 0.25f);
            }
        }
    }
#ifdef GL_LONG_CUDA
    memset(g->norm, 0, VI_D*sizeof(float));
    gl_image_add_position(table, g->norm, 0, GL_IMAGE_SIDE, GL_IMAGE_SIDE);
    assert(g->norm[0] == 50.f && g->norm[1] == 50.f);
#endif
    puts("PASS Glimmer vision: IJ interpolation, wide/tall, square and edge grids");
}

#ifdef GL_INT4
/* Check every GPU result including short row and token tails against the
 * shared reference, using both work-relative and bank-relative weights. */
#if defined(GL_METAL) || defined(GL_CUDA)
static void a16_projection(Glimmer *g, SaltTensorEncoding enc, int cols) {
    int eight = enc == SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
    int draft = enc == SALT_TENSOR_ENCODING_FRACTIONAL_Q4;
    size_t n = (size_t)cols * ROWS;
    unsigned char *base = draft ? g->bank : (unsigned char *)g;
    unsigned char *w = draft ? g->bank : (unsigned char *)g->phase.image.weight;
    uint16_t *scale = (uint16_t *)(w + (eight ? n : n/2));
    size_t groups = n / (draft ? 256 : 32);
    uint16_t *min = eight ? NULL : scale + groups;
    float *bias = draft ? NULL : g->phase.image.bias;
    for (size_t k=0; k<(eight ? n : n/2); k++) w[k] = (uint8_t)(13*k + k/29);
    for (size_t k=0;k<groups;k++) {
        scale[k] = (uint16_t)(0x1720+k%127);
        if (min) min[k] = (uint16_t)((draft ? 0xc751 : 0xa101)+k%19);
    }
    if (bias) for (int i=0;i<ROWS;i++) bias[i]=(i-5)/7.0f;
    for (int i=0;i<17*cols;i++) g->mlp[i] = ((i*7)%111 - 56) / 17.0f;
    const int sizes[] = {1, 7, 8, 17};
    for (int i=0;i<4;i++) {
        int count=sizes[i];
        salt_packed_a16_rows(enc,w,scale,min,bias,g->mlp,ROWS,cols,count,0,ROWS,g->up);
        g->device.job[0]=(GlProjection){.values=(uint32_t)(w-base),
            .scales=(uint32_t)((unsigned char *)scale-base),
            .biases=min ? (uint32_t)((unsigned char *)min-base) : 0,
            .input=offsetof(Glimmer,mlp), .output=offsetof(Glimmer,projected),
            .rows=ROWS, .cols=cols, .batch=count, .a16=enc,
            .bias=draft ? 0 : offsetof(Glimmer,phase.image.bias)};
        assert(!gl_device_run(&g->device,1));
        assert(!memcmp(g->projected,g->up,(size_t)ROWS * count * sizeof(float)));
    }
}
#endif

static void numeric_contract(void) {
    for (unsigned h = 0; h < 65536; h++) {
        float f = salt_f16_to_f32((uint16_t)h);
        if (isfinite(f)) assert(salt_fp16_rne(f) == h);
    }
    assert(salt_fp16_rne(0x1p-25f) == 0 && salt_fp16_rne(0x1.8p-24f) == 2);
    assert(salt_fp16_rne(1.0f + 0x1p-11f) == 0x3c00);
    float x[256] = {127.0f, 0.5f, 1.5f, 2.5f, -1.5f, -2.5f};
    int8_t q[256];
    float sx;
    int32_t sum;
    assert(!salt_dynamic_i8(x, 256, q, &sum, &sx));
    assert(sx == 1 && q[0] == 127 && !q[1] && q[2] == 2 && q[3] == 2 &&
           q[4] == -2 && q[5] == -2 && sum == 127);
    assert(salt_dynamic_i8(x, 255, q, &sum, &sx));
    x[0] = INFINITY;
    assert(salt_dynamic_i8(x, 256, q, &sum, &sx));
    SaltFractionalBlock32 block;
    float y[32];
    for (int i = 0; i < 32; i++) x[i] = (i % 16) - 5.0f;
    assert(!salt_fractional_store32(x, &block));
    assert(block.scale == 0x3c00 && block.offset == 0xc500 && block.codes[0] == 0x10);
    salt_fractional_load32(&block, y);
    assert(!memcmp(x, y, sizeof y));
    memset(x, 0, sizeof x);
    assert(!salt_fractional_store32(x, &block) && block.scale == 1);
    salt_fractional_load32(&block, y);
    assert(!memcmp(x, y, sizeof y));
    SaltTensorStorageSpec st = {.source_class=SALT_TENSOR_SOURCE_STATIC, .group_size=256,
        .encoding=SALT_TENSOR_ENCODING_FRACTIONAL_Q4, .value_bytes=128, .scale_bytes=2, .bias_bytes=2};
    assert(!salt_tensor_storage_validate(&st,1,256));
    st.group_size = 64;
    assert(salt_tensor_storage_validate(&st,1,256));
    st.encoding = (SaltTensorEncoding)99;
    assert(salt_tensor_storage_validate(&st,1,256));
    uint16_t s = 0x3800, off = 0xbc00;
    memset(q, 0x12, sizeof q);
    for (int i=0; i<256; i++) x[i] = 1;
    salt_packed_a16_rows(SALT_TENSOR_ENCODING_AFFINE_Q4_F16, q, &s, &off, NULL,
                         x, 1, 32, 1, 0, 1, y);
    assert(y[0] == -8);
    memset(q, -3, sizeof q);
    salt_packed_a16_rows(SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16, q, &s, NULL, NULL,
                         x, 1, 32, 1, 0, 1, y);
    assert(y[0] == -48);
    memset(q, 0x12, sizeof q);
    salt_packed_a16_rows(SALT_TENSOR_ENCODING_FRACTIONAL_Q4, q, &s, &off, NULL,
                         x, 1, 256, 1, 0, 1, y);
    assert(y[0] == 64);
}

static void projection(Glimmer *g, int cols) {
    const int sizes[] = {1, 2, 7, 8, 9, 15, 16, 17, 65, 95, 155, MAX_BATCH};
    size_t n = (size_t)ROWS * cols;
    assert(GL_PACKED(n) <= g->bank_bytes);
    uint8_t *w = g->bank;
    uint16_t *s = (uint16_t *)(w + n/2), *b = s + n/256;
    for (size_t i = 0; i < n/2; i++) w[i] = (uint8_t)((i*37 + i/41) % 256);
    for (size_t i = 0; i < n/256; i++) {
        s[i] = (uint16_t)(0x1bd1 + i % 233);
        b[i] = (uint16_t)(0xc702 + i % 121);
    }
    g->layers[0].down = (Matrix){.rows=ROWS, .cols=cols, .v=(const uint32_t *)w, .s=s, .b=b};
    for (int i=0; i<MAX_BATCH*cols; i++) g->mlp[i] = ((i*13) % 111 - 55) / 23.f;
    SaltTextTokenCell cell = {.kind=SALT_TEXT_TOKEN_DENSE_DOWN};
    for (size_t i=0; i<sizeof sizes / sizeof *sizes; i++) {
        g->batch = sizes[i];
        assert(!gl_operation(g, &cell));
        /* Independent unvectorized nibble loop. Reconstruct each correction
         * sum, not the implementation's precomputed value. */
        for (int t=0; t<g->batch; t++) for (int r=0; r<ROWS; r++) {
            float z=0;
            for (int j=0; j<cols/256; j++) {
                int group=r*(cols/256)+j, dot=0, sum=0;
                for (int k=0; k<256; k++) {
                    int a = g->codes[t*cols+j*256+k];
                    int code = (w[group*128+k/2] >> ((k%2)*4)) & 15;
                    dot += code*a;
                    sum += a;
                }
                z += (dot + sum*salt_f16_to_f32(b[group])) * salt_f16_to_f32(s[group]);
            }
            z *= g->scales[t];
            assert(!memcmp(&z, &g->projected[t*ROWS+r], sizeof z));
        }
    }
}
#else
static void projection(Glimmer *g, int cols) {
    size_t n = ROWS * (size_t)cols, bytes = n / 16 * 9;
    assert(bytes <= g->bank_bytes);
    uint32_t *v = (uint32_t *)g->bank;
    uint16_t *s = (uint16_t *)(v + n / 8), *b = s + n / 64;
    for (size_t i = 0; i < n / 8; i++) v[i] = (uint32_t)i * 0x14321b71u;
    for (size_t i = 0; i < n / 64; i++) {
        s[i] = 0x3b85u + i % 33;
        b[i] = 0xbd81u + i % 21;
    }
    g->layers[0].down = (Matrix){.rows=ROWS, .cols=cols, .v=v, .s=s, .b=b};
    for (int i = 0; i < MAX_BATCH * cols; i++) g->mlp[i] = ((i * 13) % 111 - 55) / 23.f;
    SaltTextTokenCell cell = {.kind = SALT_TEXT_TOKEN_DENSE_DOWN};
    const int sizes[] = {1, 2, 7, 8, 9, 15, 16, 17, 65, 95, 155, MAX_BATCH};
    /* Compare every destination, including worker and token tails. A direct
     * batch call also catches an unsupported width masked by a GEMV loop. */
    for (size_t i = 0; i < sizeof sizes / sizeof sizes[0]; i++) {
        g->batch = sizes[i];
        memset(g->projected, 0xa5, (size_t)g->batch * ROWS * sizeof(float));
        assert(!gl_operation(g, &cell));
        assert(!salt_q4_matvec_batch_rows(v, s, b, ROWS, cols, g->batch,
                                          g->mlp, g->up, 0, ROWS));
        for (int t = 0; t < g->batch; t++) {
            float expected[ROWS];
            assert(!salt_q4_matvec_rows_status(v, s, b, ROWS, cols,
                                                g->mlp + t * cols, expected, 0, ROWS));
            assert(!memcmp(expected, g->projected + t * ROWS, sizeof expected));
            assert(!memcmp(expected, g->up + t * ROWS, sizeof expected));
        }
    }
    assert(!salt_q4_matvec_batch_tile(v, s, NULL, ROWS, cols, MAX_BATCH,
                                       g->mlp, g->up, 3, 70, 1, ROWS - 1));
    for (int t = 3; t < 70; t++) {
        float expected[ROWS];
        assert(!salt_q4_matvec_rows_status(v, s, NULL, ROWS, cols,
                                            g->mlp + t * cols, expected, 1, ROWS - 1));
        assert(!memcmp(expected + 1, g->up + t * ROWS + 1, (ROWS - 2) * sizeof(float)));
    }
    g->layers[0].down.v = NULL;
    assert(gl_operation(g, &cell) != 0);
}

#endif

/* Exercise two full walks with distinct layer payloads, no real model
 * allocation. A short asynchronous read must not publish a stale bank. */
static void rotation(Glimmer *g, int readers) {
    enum { STRIDE = 8 * (GL_GROUP/2 + 4) };
    FILE *values = tmpfile(), *metadata = tmpfile();
    assert(values && metadata);
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = g->layers + i;
        Matrix *m[] = {&l->q, &l->k, &l->v, &l->gate, &l->o, &l->up_gate, &l->up, &l->down};
        for (int j = 0; j < 8; j++) {
            unsigned k = (unsigned)(i * 8 + j);
            uint32_t row[GL_GROUP/8];
            for (int a = 0; a < GL_GROUP/8; a++) row[a] = 10000 * k + a;
            uint16_t meta[] = {(uint16_t)(k + 2000), (uint16_t)(k + 1000)};
            assert(fwrite(row, sizeof row, 1, values) == 1);
            assert(fwrite(meta, sizeof meta, 1, metadata) == 1);
            *m[j] = (Matrix){.rows=1, .cols=GL_GROUP, .values={fileno(values), k * sizeof row},
                .scales={fileno(metadata), k * 4 + 2}, .biases={fileno(metadata), k * 4}};
        }
    }
    assert(!fflush(values) && !fflush(metadata));
    GlRotation *r = &g->rotation;
#ifdef GL_METAL_TARGET_KEEP
    g->limit = 2000000000u;
#endif
    assert(gl_rotation_init(g, STRIDE - 4));
    assert(!gl_rotation_init(g, STRIDE));
#ifdef GL_METAL_SHARED_HINTS
    /* Reconstruct each partition across the two noncontiguous files.
     * The hint and read share these cuts; neither can widen a slice. */
    int splits = 0;
    for (int i = 0; i < GL_TARGET_STREAM; i++) {
        const GlReadPlan *p = &r->plan[i];
        size_t offset = 0;
        assert(!p->cut_first[0]);
#ifdef GL_METAL_PROJECTION_READY
        /* Five 128-byte planes, then metadata in the last partition of
         * the separate file. Last partition must precede the FFN tail. */
        assert(p->attention_mask[0] == UINT32_C(0x9f));
        assert(p->attention_mask[1] == UINT32_C(0x800fffff));
        for (int j = 0; j < READ_PARTITIONS; j++)
            assert(p->issue_order[j] == (j < 20 ? j : j == 20 ? 31 : j - 1));
#endif
        for (int j = 0; j < READ_PARTITIONS; j++) {
            size_t start = offset;
            splits += p->cut_first[j+1] - p->cut_first[j] > 1;
            for (int k = p->cut_first[j]; k < p->cut_first[j+1]; k++) {
                assert(p->cuts[k].slice >= 0 && p->cuts[k].slice < p->first[r->width]);
                const GlSlice *s = &p->slices[p->cuts[k].slice];
                assert(p->cuts[k].bytes && (size_t)p->cuts[k].skip + p->cuts[k].bytes <= s->bytes);
                assert(s->dst + p->cuts[k].skip == p->slices[0].dst + offset);
                offset += p->cuts[k].bytes;
            }
            assert(offset - start == p->partition[j].bytes);
        }
        assert(offset == STRIDE);
    }
    assert(splits > 0);
#endif
#ifdef GL_METAL_TARGET_KEEP
    assert(r->fixed_bytes == GL_KEEP_COUNT * STRIDE);
#ifdef GL_METAL_FILE_KEEP
    assert(r->file_count == 2 * GL_KEEP_COUNT);
#else
    /* Only the copied mode can mutate the source after boot. */
    uint32_t poison = UINT32_MAX;
#endif
    int pinned = 0, streamed = 0;
    for (int l = 0; l < LAYERS; l++) {
        int range = gl_target_range(l);
#ifdef GL_METAL_SPREAD30
        assert(GL_KEEP_COUNT == 30 && GL_TARGET_STREAM == 22 && BANKS == 3);
#ifdef GL_METAL_PL30
        if (range >= 0) {
            assert(l == (2 * range + 1) * LAYERS / (2 * GL_TARGET_STREAM));
            if (range >= BANKS) {
                int gap = l - gl_stream_layer(range - BANKS) - 1;
                assert(gap == 6 || gap == 7);
            }
        }
#else
        if (range >= 0) assert(l == (range < 2 ? range : 2 + (range - 2) * 49 / 19));
#endif
#elif defined(GL_METAL_SPREAD9)
        assert((range < 0) == (l == 5 || l == 11 || l == 16 || l == 21 || l == 26 ||
                               l == 31 || l == 36 || l == 41 || l == 47));
#elif defined(GL_METAL_SPREAD5)
        assert((range < 0) == (l == 8 || l == 17 || l == 26 || l == 35 || l == 44));
#endif
        if (range >= 0) {
            assert(range == streamed++ && gl_stream_layer(range) == l);
            continue;
        }
        assert(gl_fixed_layer(pinned++) == l);
#ifdef GL_METAL_FILE_KEEP
        const Matrix *q = &g->layers[l].q;
        assert(q->file[0] && q->file[1] && q->file[2] == q->file[1]);
        assert(q->file[0] != q->file[1] && g->layers[l].fixed_plan->file_count == 2);
        assert((const void *)q->v == (const char *)q->file[0]->address + q->values.offset % GL_FILE_PAGE);
#else
        assert(pwrite(fileno(values), &poison, sizeof poison, l * 8 * (GL_GROUP / 2)) == sizeof poison);
#endif
    }
    assert(pinned == GL_KEEP_COUNT && streamed == GL_TARGET_STREAM);
#endif
    int parts = r->target_parts;
#ifdef GL_CUDA_GRAPH
    int mapped = g->cuda.target_readers == 1;
    if (mapped) {
        size_t planned = 0;
        g->limit = 2000000000u;
        assert(!gl_map_target(g, (size_t)sysconf(_SC_PAGESIZE), &planned));
        assert(planned && r->map_window == planned);
    }
#endif
    for (int pass = 0; pass < 4; pass++) {
        int phase = pass % 2;
        assert(!gl_rotation_begin(r, phase));
        assert(r->active == (phase ? readers : READERS));
        assert(gl_rotation_begin(r, phase));
        for (int i = 0; i < LAYERS; i++) {
            int range = gl_target_range(i);
            int step = range * parts;
            if (range >= 0) assert(!gl_rotation_enter(r, step, phase));
#ifdef GL_METAL_CLAIM
            if (phase && range >= 0) {
                const GlBank *bank = &r->bank[range % BANKS];
                assert(bank->copied == READ_PARTITIONS);
#ifdef GL_METAL_RUNWAY
                assert(bank->issued == READ_PARTITIONS);
#ifdef GL_METAL_SPREAD5
                pthread_mutex_lock(&r->mutex);
                for (int j = range; j < range + BANKS && j < GL_TARGET_STREAM; j++) {
                    int expected = r->claim - j * READ_PARTITIONS;
                    if (expected < 0) expected = 0;
                    if (expected > READ_PARTITIONS) expected = READ_PARTITIONS;
                    assert(r->bank[j % BANKS].issued == expected);
                }
                pthread_mutex_unlock(&r->mutex);
#endif
#endif
                for (int j = 0; j < READ_PARTITIONS; j++) {
                    const GlReadTick *tick = &bank->ticks[j];
                    assert(tick->bytes == r->plan[range].partition[j].bytes);
#ifdef GL_METAL_CLAIM_AHEAD
                    int ahead = range * READ_PARTITIONS + j + readers;
                    int next = ahead / READ_PARTITIONS;
                    if (next < GL_METAL_ADVICE_FIRST_STREAM || next >= GL_TARGET_STREAM) assert(!tick->advised);
                    else assert(tick->advised <= r->plan[next].partition[ahead % READ_PARTITIONS].bytes);
#else
                    assert(tick->advised <= (i ? tick->bytes : 0));
#endif
                    assert(range < BANKS || tick->begin >= bank->released);
                }
            }
#endif
#ifdef GL_METAL_ADVISE_AFTER_SLICE
            /* Hints are optional. Only this walk's preceding slice may
             * contribute, and its acceptance cannot exceed the partition. */
            for (int w = 0; w < r->active; w++) {
                uint64_t hint = r->bank[i % BANKS].ticks[w].advised;
                assert(hint <= (phase && i ? r->plan[i].partition[w].bytes : 0));
            }
#endif
            /* A fixed layer has no bank. At fixed L0, step + 1 would
             * otherwise acquire the valid first stream instead of failing. */
            int invalid = range < 0 ? range : step + 1;
            assert(gl_rotation_enter(r, invalid, phase));
            assert(gl_rotation_leave(r, invalid));
            if (range == 0) {
                /* A deliberately held first bank must not prevent all other
                 * initially free banks from landing, or permit its refill. */
                pthread_mutex_lock(&r->mutex);
                while (!r->failed && r->published < BANKS * parts)
                    pthread_cond_wait(&r->changed, &r->mutex);
                assert(!r->failed && r->published == BANKS * parts);
                for (int k = 0; k < BANKS * parts; k++) assert(r->bank[k].owner == k);
#ifdef GL_METAL_RUNWAY
                if (phase) {
                    /* No destination has been freed. The next source can
                     * still be prepared, but all banks remain intact. */
                    const time_t deadline = time(NULL) + 3;
                    while (!r->failed && !r->traffic[1].early_hints && time(NULL) < deadline) {
                        pthread_mutex_unlock(&r->mutex);
                        struct timespec pause = {0, 1000000};
                        nanosleep(&pause, NULL);
                        pthread_mutex_lock(&r->mutex);
                    }
                    assert(!r->failed && r->claim == BANKS * READ_PARTITIONS);
                    assert(r->traffic[1].early_hints > 0);
                }
#endif
                pthread_mutex_unlock(&r->mutex);
            }
            const Layer *l = g->layers + i;
            const Matrix *m[] = {&l->q, &l->k, &l->v, &l->gate, &l->o, &l->up_gate, &l->up, &l->down};
            for (int j = 0; j < 8; j++) {
                if (parts == 2 && j == 5) {
                    assert(!gl_rotation_leave(r, step++));
                    if (!i) {
                        pthread_mutex_lock(&r->mutex);
                        while (!r->failed && r->published == BANKS * parts)
                            pthread_cond_wait(&r->changed, &r->mutex);
                        assert(!r->failed && r->bank[0].owner == BANKS * parts && r->bank[1].owner == 1);
                        pthread_mutex_unlock(&r->mutex);
                    }
                    assert(!gl_rotation_enter(r, step, phase));
                }
                unsigned k = (unsigned)(i * 8 + j);
                for (int a = 0; a < GL_GROUP/8; a++) assert(m[j]->v[a] == 10000 * k + a);
                assert(*m[j]->s == k + 1000 && *m[j]->b == k + 2000);
#ifdef GL_CUDA_GRAPH
                if (mapped) assert(l->down.view == &r->plan[i]);
                else
#endif
                if (range >= BANKS) {
                    int prior = range - BANKS;
#ifdef GL_METAL_TARGET_KEEP
                    prior = gl_stream_layer(prior);
#endif
                    assert(l->down.v == g->layers[prior].down.v);
                }
            }
            if (range >= 0) assert(!gl_rotation_leave(r, step));
        }
        uint64_t runs = (uint64_t)pass / 2 + 1;
#ifdef GL_METAL_CLAIM
#ifdef GL_METAL_SPREAD5
        assert(r->claim == GL_TARGET_STREAM * (phase ? READ_PARTITIONS : r->width));
#else
        assert(r->claim == (phase ? GL_TARGET_STREAM * READ_PARTITIONS : 0));
#endif
#ifdef GL_METAL_RUNWAY
        if (phase) {
            assert(!r->hint_active && r->traffic[1].retired_starts == runs * (GL_TARGET_STREAM - BANKS));
            assert(r->traffic[1].early_hints <= r->traffic[1].hints);
            assert(r->traffic[1].hints <= runs * (GL_TARGET_STREAM - 1) * READ_PARTITIONS);
            for (int bank = 0; bank < BANKS; bank++) assert(!r->bank[bank].issued);
        }
#endif
#endif
#ifdef GL_METAL_PROJECTION_READY
        for (int k = 0; k < BANKS; k++)
            assert(!r->bank[k].landed && !r->bank[k].attention_sent);
#endif
        assert(r->traffic[phase].loads == runs * GL_TARGET_STREAM);
        assert(r->traffic[phase].bytes == runs * GL_TARGET_STREAM * STRIDE);
        assert(r->traffic[phase].reuses == runs * (GL_TARGET_STREAM - BANKS));
    }
#ifdef GL_CUDA_GRAPH
    if (mapped) {
        assert(r->traffic[0].mapped_releases == 2 * LAYERS);
        assert(r->traffic[1].mapped_releases == 2 * LAYERS);
        gl_rotation_close(r);
        gl_unmap_target(r);
        fclose(values);
        fclose(metadata);
        return;
    }
#endif
#ifdef GL_METAL_FILE_KEEP
    /* End borrowed file lifetimes before the stream-only short-read test. */
    gl_file_close(r);
#endif
    assert(!ftruncate(fileno(values), 256));
#if defined(GL_METAL_ADVISE_AFTER_SLICE) || defined(GL_METAL_CLAIM)
    const int short_phase = 1;
#else
    const int short_phase = 0;
#endif
    assert(!gl_rotation_begin(r, short_phase));
    /* The next reader can now detect EOF before the first acquisition. */
    if (!gl_rotation_enter(r, 0, short_phase)) {
        assert(!gl_rotation_leave(r, 0));
        assert(gl_rotation_enter(r, 1, short_phase));
    }
    assert(r->failed);
    gl_rotation_close(r);
    fclose(values);
    fclose(metadata);
}

static void window(Glimmer *g) {
    SaltTextTokenCell cell = {.kind = SALT_TEXT_TOKEN_ATTENTION};
    g->start = RING;
    g->batch = 2;
    g->layer = 0;
    /* With zero queries the scores are uniform. Only the first query can
     * see the oldest included value. Only the second can see the new row. */
    int oldest = RING - WINDOW + 1;
    for (int i = 0; i < KV; i++) {
        float value = i < DIM ? 2.0f : 4.0f;
        g->values[(oldest - 1) * KV + i] = 1024.0f;
        g->values[oldest * KV + i] = value;
        g->values[KV + i] = value * 2;
    }
    assert(!gl_operation(g, &cell));
    for (int i = 0; i < Q; i++) {
        float expected = (i < Q / 2 ? 1.0f : 2.0f) / WINDOW;
        assert(g->attention[i] == expected && g->attention[Q + i] == 2 * expected);
    }
}

static void accepted_prefix(void) {
    Glimmer *g = calloc(1, sizeof *g + sizeof(GlDraft));
    assert(g);
    g->assisted = 1;
    int out[DF_ROWS];
    for (int hit = 1; hit <= DF_ROWS; hit++) {
        g->position = 37;
        g->selected = 10;
        for (int j = 0; j < DF_ROWS; j++) {
            g->draft->candidates[j] = 10 + j;
            g->draft->predictions[j] = j == hit - 1 ? 91 : 11 + j;
            out[j] = -1;
        }
        assert(gl_dflash_resolve(g, DF_ROWS, out) == hit);
        assert(g->position == 37 + hit && out[hit - 1] == 91 && g->selected == 91);
        if (hit < DF_ROWS) assert(out[hit] == -1);
        assert(gl_dflash_resolve(g, DF_ROWS, out) < 0);
        assert(g->position == 37 + hit);
    }
    g->selected = 10;
    g->draft->predictions[0] = 200008;
    assert(gl_dflash_resolve(g, DF_ROWS, out) == 1 && g->selected == 200008);
#ifdef GL_METAL_TREE
    assert(!gl_tree_eligible(RING-DF_ROWS, DF_ROWS));
    assert(!gl_tree_eligible(CONTEXT-DF_ROWS, DF_ROWS));
    assert(!gl_tree_eligible(37, DF_ROWS-1));
    assert(gl_tree_eligible(RING-DF_NODES, DF_ROWS));
    GlDraft *d = g->draft;
    GlDraftTree *tree = &g->metal.tree;
    g->position = d->context_end = RING + 7;
    g->selected = d->candidates[0] = 9;
    for (int t=0; t<DF_ROWS-1; t++) {
        for (int k=0; k<DF_TOP; k++) d->shortlist[t][k] = 100 + t*DF_TOP + k;
        d->candidates[t+1] = d->shortlist[t][0];
    }
    for (int i=0; i<= (DF_ROWS-2)*DF_TOP; i++)
        for (int j=0; j<DF_TOP; j++) tree->edge[i][j] = j ? -50.f : 0.f;
    tree->edge[0][1] = -0.1f;
    assert(!gl_tree_expand(g));
    assert(tree->parent[8] == 0 && tree->parent[9] == 8 && tree->path[9][2] == 8);
    d->predictions[0] = d->candidates[8];
    d->predictions[8] = d->candidates[9];
    d->predictions[9] = 200008;
    for (int j=8; j<=9; j++) {
        g->cached[0].local[38][(7+j)*KV] = (uint16_t)j;
        memset(&g->cached[1].global[12][(g->position+j)*(KV/32)], j, sizeof(SaltFractionalBlock32));
        d->features[j*DF_INPUT+DF_INPUT-1] = (float)j;
    }
    assert(gl_dflash_resolve(g, DF_NODES, out) == 3 && g->position == RING+10);
    assert(out[0] == 101 && out[1] == 116 && out[2] == 200008);
    for (int j=1; j<=2; j++) {
        assert(g->cached[0].local[38][(7+j)*KV] == 7+j);
        assert(!memcmp(&g->cached[1].global[12][(RING+7+j)*(KV/32)],
                       &g->cached[1].global[12][(RING+14+j)*(KV/32)], sizeof(SaltFractionalBlock32)));
        assert(d->features[j*DF_INPUT+DF_INPUT-1] == (float)(7+j));
    }
    assert(d->stats.side_blocks == 1 && d->stats.side_rows == 2);
    puts("PASS DFlash tree: conditional parent, wrapped KV, compact Q4, taps, EOS, boundary tails");
#endif
    free(g);
}

#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_GRAPH)
void test_graph_operators(Glimmer *g);
#endif

int main(void) {
    accepted_prefix();
    assert(gl_dflash_window_start(RING-1, 64) == RING-WINDOW+1);
    assert(gl_dflash_window_start(WINDOW-1, 2) == 1);
    assert(gl_dflash_window_start(WINDOW-1, 3) == 0);
    for (int p = 1; p < CONTEXT; p++) {
        for (int cap = 1; cap <= MAX_OUTPUT && cap <= CONTEXT-p; cap++) {
            int room = RING - p % RING;
            int first = gl_dflash_window_start(p, cap);
            int append = cap > 1 && (room == 1 || cap == 2);
            int used = p - first + append;
            assert(used > 0 && used < WINDOW && (first == 0 || used == WINDOW-1));
        }
    }
    size_t planned = 0;
    size_t bytes = ROWS * F;
#if defined(GL_METAL_TREE_WIDE) || defined(GL_METAL_KV_TILE) || defined(GL_METAL_LAST_ROW)
    bytes = GL_PACKED((size_t)H * F);
#endif
#ifdef GL_CUDA_GRAPH
    bytes = (size_t)H * F / 16 * 9;
#endif
#ifdef GL_LONG_CUDA
    Glimmer *g = gl_allocate(bytes, &planned, UINT64_C(32000000000));
#else
    Glimmer *g = gl_allocate(bytes, &planned, 2000000000u);
#endif
    assert(g);
    assert(!gl_compile(g) && g->program.cell_count == 681);
    for (int layer = 0; layer < LAYERS; layer++) {
        assert(g->cells[g->attention_end[layer] - 1].kind == SALT_TEXT_TOKEN_ATTENTION_RESIDUAL);
        assert(g->cells[g->layer_end[layer] - 1].kind == SALT_TEXT_TOKEN_LAYER_RESIDUAL);
        assert(g->cells[g->layer_end[layer] - 1].layer == layer);
    }
    g->layers[0].capacity = RING;
    g->pool.max_tokens = CONTEXT;
    g->pool.nthreads = g->pool.aq4_threads = g->pool.apool_threads = g->workers = MAX_WORKERS;
    salt_kernels_set_simd(1);
    salt_kernels_set_tiled(1);
    assert(!salt_attn_pool_init(&g->pool));
    image_positions(g);
    projection(g, Q);
    projection(g, H);
    projection(g, 8192);
#ifdef GL_INT4
    numeric_contract();
#if defined(GL_METAL) || defined(GL_CUDA)
    a16_projection(g, SALT_TENSOR_ENCODING_FRACTIONAL_Q4, H);
    a16_projection(g, SALT_TENSOR_ENCODING_FRACTIONAL_Q4, F);
    a16_projection(g, SALT_TENSOR_ENCODING_AFFINE_Q4_F16, VI_D);
    a16_projection(g, SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16, VI_D);
    a16_projection(g, SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16, VI_F);
    puts("PASS W4A16 + mixed Q4/I8 vs CPU: 1/7/8/17, 1536/6656/8960/19968");
#endif
    projection(g, 8448);
#else
    projection(g, 8256);
#endif
    projection(g, F);
    window(g);
#ifdef GL_CUDA_GRAPH
    if (gl_graph_pageable()) {
        g->cuda.target_readers = 1;
        rotation(g, 1);
    }
    for (int readers = 2; readers <= READERS; readers += 2) {
        g->cuda.target_readers = readers;
        for (int split = 0; split <= 1; split++) {
            g->cuda.split = split;
            rotation(g, readers);
        }
    }
#elif defined(GL_METAL_TARGET_READERS)
    rotation(g, GL_METAL_TARGET_READERS);
#else
    rotation(g, DECODE_READERS);
#endif
#if defined(GL_METAL) || defined(GL_CUDA)
    assert(g->device.completed[0] == 60 && g->device.waves[0] == 60);
#endif
#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_GRAPH)
    test_graph_operators(g);
#endif
    gl_free(g);
    puts("PASS " GL_FORMAT " " GL_BACKEND ": compiled cells, Q4 B1/2/7/8/9/15/16/17/65/95/155/512 vs canonical rows, independent reader walk, ordered reuse, short read, wrapped GQA");
    return 0;
}
