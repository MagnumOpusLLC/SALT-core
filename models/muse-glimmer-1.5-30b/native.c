/* One persistent native CPU child. The parent authenticates the same open
 * read-only descriptors; its initialization frame contains offsets only. */
#if (defined(GL_METAL_STREAM_SHARD) || defined(GL_METAL_DECODE_IO) || defined(GL_METAL_NO_RA)) && !defined(_DARWIN_C_SOURCE)
#define _DARWIN_C_SOURCE 1
#endif
#if defined(__linux__) && defined(GL_LONG_CUDA) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1 /* renameat2 / RENAME_NOREPLACE */
#endif
#include "glimmer.h"
#include "salt/bitmath.h"
#include "salt/kernels.h"
#include "salt/manifest.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(GL_INT4) && defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH)
#define RESOURCES(g) ((g)->resident)
#elif defined(GL_RESIDENT)
#define RESOURCES(g) ((g)->cuda)
#endif

typedef struct { int fd[SHARDS + 1]; uint64_t size[SHARDS + 1]; int draft, vision; } Files;

#ifdef GL_METAL_DECODE_IO
/* PREFILL populates the OS file cache normally. Subsequent target walks
 * ask Darwin not to displace cached pages with misses. This is a hint,
 * not a reservation. Only switch at fully drained phase boundaries. */
int gl_metal_stream(const Glimmer *g, int on) {
    if (!g->metal.target_fds || g->rotation.next != LAYERS || g->rotation.held != -1) return -1;
    for (int i=0; i<SHARDS; ++i)
        if (fcntl(g->metal.target_fds[i], F_NOCACHE, on) == -1) return -1;
    return 0;
}
#endif

int gl_read(Source s, size_t offset, void *dst, size_t bytes) {
    unsigned char *p = dst;
    uint64_t at = s.offset + offset;
    while (bytes) {
        ssize_t got = pread(s.fd, p, bytes, (off_t)at);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return -1;
        at += (size_t)got;
        p += got;
        bytes -= (size_t)got;
    }
    return 0;
}

int gl_memory(const Glimmer *g, SaltMemSnapshot *out) {
    SaltMemSnapshot m;
    if (salt_mem_snapshot(&m) || m.resident_b <= 0 || m.application_b <= 0 ||
        (uint64_t)m.resident_b >= g->limit || (uint64_t)m.resident_os_peak_b >= g->limit ||
        (uint64_t)m.application_b >= g->limit || (uint64_t)m.application_os_peak_b >= g->limit)
        return -1;
    if (out) *out = m;
    return 0;
}

static int component(const Files *files, Source *s, size_t bytes, unsigned alignment) {
    unsigned shard;
    uint64_t offset, length;
    if (scanf("%u %" SCNu64 " %" SCNu64, &shard, &offset, &length) != 3 ||
        shard >= (files->draft ? 1u : SHARDS + (unsigned)files->vision) || length != bytes ||
#ifdef GL_INT4
        (files->vision && shard != SHARDS) ||
#else
        (files->vision && shard < SHARDS - 1) ||
#endif
        (!files->draft && offset % alignment) ||
        length > files->size[shard] || offset > files->size[shard] - length) return -1;
    s->fd = files->fd[shard];
    s->offset = offset;
    return 0;
}

static int matrix(const Files *files, Matrix *m, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    m->rows = rows;
    m->cols = cols;
#ifdef GL_INT4
    if (files->draft && rows == DF_COEF && cols == H)
        return component(files, &m->values, n * 2, 2);
    SaltTensorStorageSpec storage = {.encoding=SALT_TENSOR_ENCODING_FRACTIONAL_Q4,
        .source_class=SALT_TENSOR_SOURCE_STATIC, .resource_kind=SALT_TENSOR_RESOURCE_TRUNK,
        .group_size=GL_GROUP, .value_bytes=n/2, .scale_bytes=GL_META(n), .bias_bytes=GL_META(n)};
    if (salt_tensor_storage_validate(&storage, rows, cols)) return -1;
#endif
    return GL_PACKED(n) > HEAD_BYTES || cols % GL_GROUP ||
        component(files, &m->values, n / 2, 4) ||
        component(files, &m->scales, GL_META(n), 2) ||
        component(files, &m->biases, GL_META(n), 2);
}

static int vector(const Files *files, float *out, int n, int centered) {
    uint16_t raw[4 * H];
    size_t bytes = (size_t)n * sizeof(uint16_t);
    Source source;
    if (component(files, &source, bytes, 2) || gl_read(source, 0, raw, bytes)) return -1;
    for (int i = 0; i < n; i++) {
        uint32_t bits = (uint32_t)raw[i] << 16;
        float value;
        memcpy(&value, &bits, sizeof value);
        out[i] = centered ? 1.0f + value : value;
    }
    return 0;
}

static int gain(const Files *files, float *out, int centered) {
    return vector(files, out, H, centered);
}

#ifdef GL_RESIDENT
/* Bind each authenticated component once to its final address. The CPU and
 * GPU share the existing mapped allocation; no operation needs a source fd. */
static int retain_matrix(Glimmer *g, Matrix *m) {
    size_t n = (size_t)m->rows * m->cols;
#ifdef GL_INT4
    if (m->rows == DF_COEF && m->cols == H) {
        if (RESOURCES(g).loaded > g->bank_bytes || n * 2 > g->bank_bytes - RESOURCES(g).loaded) return -1;
        unsigned char *p = g->bank + RESOURCES(g).loaded;
        if (gl_read(m->values, 0, p, n * 2)) return -1;
        m->v = (const uint32_t *)p;
        RESOURCES(g).loaded += n * 2;
        return 0;
    }
#endif
    size_t bytes = GL_PACKED(n);
    if (RESOURCES(g).loaded > g->bank_bytes || bytes > g->bank_bytes - RESOURCES(g).loaded) return -1;
    unsigned char *p = g->bank + RESOURCES(g).loaded;
    if (gl_read(m->values, 0, p, n / 2) ||
        gl_read(m->scales, 0, p + n / 2, GL_META(n)) ||
        gl_read(m->biases, 0, p + n / 2 + GL_META(n), GL_META(n))) return -1;
    m->v = (const uint32_t *)p;
    m->s = (const uint16_t *)(p + n / 2);
    m->b = m->s + n / GL_GROUP;
    RESOURCES(g).loaded += bytes;
    return 0;
}
#endif

/* An unaligned source offset is legal for pread; only the aligned final
 * view is dereferenced. Assistant matrices share the retired rolling window,
 * one projection at a time, and never overlap the retained target head. */
static int draft_matrix(Glimmer *g, const Files *side, Matrix *m, int rows, int cols) {
    size_t n = (size_t)rows * cols;
    if (GL_PACKED(n) > ROLLING_BYTES || matrix(side, m, rows, cols)) return -1;
#ifdef GL_RESIDENT
    return retain_matrix(g, m);
#else
    m->v = (const uint32_t *)g->bank;
#ifdef GL_INT4
    if (rows == DF_COEF && cols == H) return 0;
#endif
    m->s = (const uint16_t *)(g->bank + n / 2);
    m->b = m->s + n / GL_GROUP;
    return 0;
#endif
}

static int bind_draft(Glimmer *g, int fd) {
    struct stat st;
    if (fd < 3 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size != GL_SIDE_BYTES ||
        (fcntl(fd, F_GETFL) & O_ACCMODE) != O_RDONLY || !g->retained_head) return -1;
    Files side = {.fd = {fd}, .size = {(uint64_t)st.st_size}, .draft = 1};
    GlDraft *d = g->draft;
    if (draft_matrix(g, &side, &d->fc, H, DF_INPUT) ||
        vector(&side, d->hidden_norm, H, 0) || vector(&side, d->norm, H, 0)) return -1;
    for (int i = 0; i < DF_LAYERS; i++) {
        GlDraftLayer *l = d->layer + i;
        if (vector(&side, l->input, H, 0) || vector(&side, l->post, H, 0) ||
            vector(&side, l->q_norm, DIM, 0) || vector(&side, l->k_norm, DIM, 0)) return -1;
        for (int j = 0; j < 2; j++)
            if (vector(&side, l->kernel[j], 4 * H, 0) ||
                draft_matrix(g, &side, l->conv + j, DF_COEF, H)) return -1;
        if (draft_matrix(g, &side, &l->q, Q, H) || draft_matrix(g, &side, &l->k, DF_KV, H) ||
            draft_matrix(g, &side, &l->v, DF_KV, H) || draft_matrix(g, &side, &l->o, H, Q) ||
            draft_matrix(g, &side, &l->gate, F, H) || draft_matrix(g, &side, &l->up, F, H) ||
            draft_matrix(g, &side, &l->down, H, F)) return -1;
    }
    Source s;
    const size_t book = (size_t)VOCAB * DF_RANK * sizeof(uint16_t);
    if (component(&side, &s, sizeof d->selector, 2) ||
        gl_read(s, 0, d->selector, sizeof d->selector) ||
        component(&side, &d->predecessor, book, 2) || component(&side, &d->successor, book, 2) ||
        getchar() != '\n') return -1;
#ifdef GL_RESIDENT
    if (RESOURCES(g).loaded > g->bank_bytes || g->bank_bytes - RESOURCES(g).loaded != 2 * book) return -1;
    unsigned char *p = g->bank + RESOURCES(g).loaded;
    if (gl_read(d->predecessor, 0, p, book) || gl_read(d->successor, 0, p + book, book)) return -1;
    d->predecessor_rows = (const uint16_t *)p;
    d->successor_rows = (const uint16_t *)(p + book);
    RESOURCES(g).loaded += 2 * book;
#endif
    return 0;
}

static int vision_pair(const Files *files, GlVisionPair *p, int rows, int cols) {
#ifdef GL_INT4
    if (cols != 1) {
        int eight = p->encoding == SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
        size_t n = (size_t)rows * cols;
        p->encoding = eight ? SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16 : SALT_TENSOR_ENCODING_AFFINE_Q4_F16;
        SaltTensorStorageSpec storage = {.encoding=p->encoding, .source_class=SALT_TENSOR_SOURCE_STATIC,
            .resource_kind=SALT_TENSOR_RESOURCE_TRUNK, .group_size=32,
            .value_bytes=eight ? n : n/2, .scale_bytes=n/16, .bias_bytes=eight ? 0 : n/16};
        return salt_tensor_storage_validate(&storage, rows, cols) ||
               component(files, &p->weight, storage.value_bytes, 1) ||
               component(files, &p->scale, storage.scale_bytes, 2) ||
               (!eight && component(files, &p->minimum, storage.bias_bytes, 2)) ||
               component(files, &p->bias, (size_t)rows * 2, 2);
    }
#endif
    return component(files, &p->weight, (size_t)rows * cols * 2, 2) ||
           component(files, &p->bias, (size_t)rows * 2, 2);
}

static int bind_image(GlVision *v, Files files) {
    files.vision = 1;
    if (component(&files, &v->patch, VI_D * VI_INPUT * 2, 2) ||
        component(&files, &v->position, VI_ROWS * VI_D * 2, 2) ||
        vision_pair(&files, &v->pre, VI_D, 1)) return -1;
    for (int i = 0; i < VI_LAYERS; i++) {
        GlVisionLayer *l = v->layers + i;
#ifdef GL_INT4
        l->v.encoding = l->fc2.encoding = SALT_TENSOR_ENCODING_SYMMETRIC_I8_F16;
#endif
        if (vision_pair(&files, &l->norm1, VI_D, 1) ||
            vision_pair(&files, &l->q, VI_D, VI_D) ||
            vision_pair(&files, &l->k, VI_D, VI_D) ||
            vision_pair(&files, &l->v, VI_D, VI_D) ||
            vision_pair(&files, &l->out, VI_D, VI_D) ||
            vision_pair(&files, &l->norm2, VI_D, 1) ||
            vision_pair(&files, &l->fc1, VI_F, VI_D) ||
            vision_pair(&files, &l->fc2, VI_D, VI_F)) return -1;
    }
    if (vision_pair(&files, &v->post, VI_D, 1) ||
        component(&files, &v->adapter1, 4 * VI_D * VI_A * 2, 2) ||
        component(&files, &v->adapter2, VI_A * VI_A * 2, 2) ||
        component(&files, &v->projection, H * VI_A * 2, 2) || getchar() != '\n') return -1;
    v->enabled = 1;
    return 0;
}

static int bind_weights(Glimmer *g, const Files *files) {
    int base = 0;
    if (matrix(files, &g->embedding, VOCAB, H)) return -1;
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = &g->layers[i];
#ifdef GL_INT4
        l->base = 0; /* one retired projection plane, persistent compact KV below */
#else
        l->base = base;
#endif
        l->capacity = i % 4 == 3 ? GL_POSITIONS : RING;
        base += l->capacity;
        for (int j = 0; j < 4; j++) if (gain(files, l->gain[j], 1)) return -1;
        if (matrix(files, &l->q, Q, H) || matrix(files, &l->k, KV, H) ||
            matrix(files, &l->v, KV, H) || matrix(files, &l->gate, Q, H) ||
            matrix(files, &l->o, H, Q) || matrix(files, &l->up_gate, F, H) ||
            matrix(files, &l->up, F, H) || matrix(files, &l->down, H, F)) return -1;
#ifdef GL_RESIDENT
        Matrix *m[] = {&l->q, &l->k, &l->v, &l->gate, &l->o, &l->up_gate, &l->up, &l->down};
        for (int j = 0; j < 8; j++) if (retain_matrix(g, m[j])) return -1;
#endif
    }
    if (base != 39 * RING + 13 * GL_POSITIONS || gain(files, g->final_gain, 0) || matrix(files, &g->head, VOCAB, H) ||
        getchar() != '\n') return -1;
#ifdef GL_RESIDENT
    if (retain_matrix(g, &g->embedding) || retain_matrix(g, &g->head) ||
        RESOURCES(g).loaded != GL_TARGET_BYTES) return -1;
#else
    size_t elements = (size_t)VOCAB * H;
    /* The terminal projection is not a layer. As in Qwen4, keep it fixed
     * if the native budget admits both the complete window and the head.
     * At the smallest budget it aliases the fully retired window instead. */
    unsigned char *head = g->bank + (g->retained_head ? ROLLING_BYTES : 0);
    g->head.v = (const uint32_t *)head;
    g->head.s = (const uint16_t *)(head + elements / 2);
    g->head.b = g->head.s + elements / GL_GROUP;
    if (g->retained_head &&
        (gl_read(g->head.values, 0, head, elements / 2) ||
         gl_read(g->head.scales, 0, head + elements / 2, GL_META(elements)) ||
         gl_read(g->head.biases, 0, head + elements / 2 + GL_META(elements), GL_META(elements)))) return -1;
#ifdef GL_METAL_EMBED_KEEP
    if (!g->retained_head || g->bank_bytes != GL_BANK_BYTES(g->assisted)) return -1;
    Matrix *embed = &g->embedding;
    unsigned char *dst = g->bank + GL_EMBED_OFFSET(g->assisted);
    const uint64_t begin = salt_manifest_now_ns();
#ifdef GL_METAL_EMBED_VALUES
    if (gl_read(embed->values, 0, dst, elements / 2)) return -1;
    embed->v = (const uint32_t *)dst;
    dst += elements / 2;
#endif
    if (gl_read(embed->scales, 0, dst, GL_META(elements)) ||
        gl_read(embed->biases, 0, dst + GL_META(elements), GL_META(elements))) return -1;
    embed->s = (const uint16_t *)dst;
    embed->b = embed->s + elements / GL_GROUP;
    g->embedding_load_ns = salt_manifest_now_ns() - begin;
    if (gl_memory(g, NULL)) return -1;
#endif
#endif
    for (int j = 0; j < DIM / 2; j++) {
        float freq = 1.0f / salt_powf(500000.0f, (float)(2 * j) / DIM);
        for (int t = 0; t < GL_POSITIONS; t++) {
            float angle = freq * t;
#ifdef GL_LONG_CUDA
            if (t >= CONTEXT) {
                gl_long(g)->cosine[t-CONTEXT][j] = salt_cosf(angle);
                gl_long(g)->sine[t-CONTEXT][j] = salt_sinf(angle);
                continue;
            }
#endif
            g->cosine[t][j] = salt_cosf(angle);
            g->sine[t][j] = salt_sinf(angle);
        }
    }
    return 0;
}

/* Both accelerators borrow the same page-aligned bank and computation
 * storage. No second copy, model-wide map, or on-demand registration. */
void gl_free(Glimmer *g) {
    if (!g) return;
#ifdef GL_CUDA_GRAPH
    gl_graph_close(g); /* callbacks retire before their reader team */
#endif
    gl_rotation_close(&g->rotation);
#ifdef GL_METAL_GRAPH
    gl_metal_close(g);
#endif
#ifdef GL_CUDA_GRAPH
    gl_unmap_target(&g->rotation);
#endif
    salt_kv_free(&g->pool);
#if defined(GL_METAL) || defined(GL_CUDA)
    gl_device_close(&g->device);
#endif
    free(g->bank);
    free(g);
}

static Glimmer *allocate(size_t bank_bytes, size_t *planned, uint64_t limit, int assisted) {
    long page = sysconf(_SC_PAGESIZE);
    size_t capacity = GL_BANK_BYTES(assisted);
#ifdef GL_RESIDENT
    capacity = GL_TARGET_BYTES + (assisted ? GL_ASSISTANT_BYTES : 0);
#endif
    if (page <= 0 || !bank_bytes || bank_bytes > capacity || !planned) return NULL;
    size_t align = (size_t)page;
    size_t work = sizeof(Glimmer) + (assisted ? sizeof(GlDraft) : 0);
#ifdef GL_LONG_CUDA
    work = GL_LONG_OFFSET + sizeof(GlLong);
#endif
    work = (work + align - 1) / align * align;
    size_t bytes = (bank_bytes + align - 1) / align * align;
    if (*planned >= limit || work + bytes >= limit - *planned) return NULL;
    *planned += work + bytes;
    void *storage = NULL, *bank = NULL;
    if (posix_memalign(&storage, align, work)) return NULL;
    if (posix_memalign(&bank, align, bytes)) { free(storage); return NULL; }
    Glimmer *g = storage;
    memset(g, 0, work);
    g->work_bytes = work;
    g->assisted = assisted;
#ifdef GL_METAL_CONTEXT
    if (assisted) {
        g->draft->keys = g->phase.decode.keys;
        g->draft->values = g->phase.decode.values;
    }
#endif
    g->bank = bank;
    g->bank_bytes = bank_bytes;
#if defined(GL_METAL) || defined(GL_CUDA)
    if (gl_device_open(&g->device, bank, bytes, storage, work)) {
        gl_free(g);
        return NULL;
    }
#endif
    return g;
}

Glimmer *gl_allocate(size_t bank_bytes, size_t *planned, uint64_t limit) {
    return allocate(bank_bytes, planned, limit, 0);
}

#ifdef GL_PREFILL_STAGES
int gl_prefill_stages(Glimmer *g);
#else
#ifdef GL_SESSION_V1
#include "session.inc"
#endif
#ifdef GL_CHECK_STATE
#include "check_state.inc"
#endif
static int serve(Glimmer *g) {
    char frame[96];
    while (fgets(frame, sizeof frame, stdin)) {
        GlVision *v = &g->vision;
        v->tokens = v->completed = v->first = 0;
        v->ns = v->read_bytes = 0;
        int input = 0;
#if defined(GL_SESSION_V1) || (defined(GL_CUDA_GRAPH) && defined(GL_RESIDENT))
        int origin = 0;
#endif
#ifdef GL_SESSION_V1
        if (g->session.dir) {
            int result = session_control(g, frame);
            if (result < 0) return -1;
            if (result) continue;
            int count, effort, stream;
            if (sscanf(frame, "TURN %d %d %d %d", &count, &g->cap, &effort, &stream) != 4 ||
                count < 1 || count > GL_POSITIONS || (unsigned)effort >= 4 || (unsigned)stream > 1 ||
                g->cap < 1 || g->cap > MAX_OUTPUT) return -1;
            origin = g->position;
            int pending = !!g->session.turns;
            int close_turn = pending && g->selected != 200008 && g->selected != 200001;
            input = origin + pending + close_turn;
            if (input > GL_POSITIONS - count - g->cap || (pending && effort != g->session.effort)) {
                puts("REFUSED admission");
                if (fflush(stdout)) return -1;
                continue;
            }
            /* The last emitted token is still pending. Consume it exactly
             * once together with the next suffix; close capped turns in C. */
            if (pending && GL_PROMPT(g)[origin] != g->selected) return -1;
            if (close_turn) GL_PROMPT(g)[origin + 1] = 200008;
            g->session.effort = effort;
            g->session.stream = stream;
            g->count = input + count;
            puts("START");
            if (fflush(stdout)) return -1;
        } else
#endif
        if (!strncmp(frame, "IMAGE ", 6)) {
            if (!v->enabled || sscanf(frame, "IMAGE %d %d %d %d", &g->count, &g->cap,
                                      &v->height, &v->width) != 4 ||
                v->width < 2 || v->width > GL_IMAGE_SIDE || v->width % 2 ||
                v->height < 2 || v->height > GL_IMAGE_SIDE || v->height % 2) return -1;
            v->tokens = v->width * v->height / 4;
        } else if (sscanf(frame, "RUN %d %d", &g->count, &g->cap) != 2) return -1;
        if (g->count < 1 || g->count > GL_POSITIONS || g->cap < 1 || g->cap > MAX_OUTPUT ||
            g->count > GL_POSITIONS - g->cap) return -1;
        for (int i = input; i < g->count; i++) {
            int id;
            if (scanf("%d", &id) != 1 || id < 0 || id >= VOCAB) return -1;
            GL_PROMPT(g)[i] = id;
            if (id == VI_START) {
                if (!v->tokens || v->first || i + 1 + v->tokens >= g->count) return -1;
                v->first = i + 1;
            } else if ((id == VI_TOKEN) != (v->first && i >= v->first && i < v->first + v->tokens) ||
                       (id == VI_END) != (v->first && i == v->first + v->tokens)) return -1;
        }
        if (getchar() != '\n') return -1;
#ifdef GL_SESSION_V1
        if (g->session.dir && GL_PROMPT(g)[input] != (g->session.turns ? 200022 : 200000)) return -1;
#endif
        if (v->tokens) {
            size_t bytes = (size_t)v->height * v->width * VI_PATCH * VI_PATCH * 3;
            if (!v->first || fread(GL_IMAGE_RGB(g), 1, bytes, stdin) != bytes) return -1;
        }
#ifdef GL_METAL_GRAPH
        int n = salt_attn_pool_team_run(&g->pool, gl_metal_request, g);
#else
        int n = salt_attn_pool_team_run(&g->pool, gl_generate, g);
#endif
        SaltMemSnapshot mem;
        if (n < 1 || n > g->cap || g->position != g->count + n - 1 || gl_memory(g, &mem)) {
            printf("FATAL position=%d layer=%d cell=%u\n", g->position, g->layer, g->cursor);
            fflush(stdout);
            return -1;
        }
        int stop = g->selected == 200001 || g->selected == 200008;
        putchar('{');
#ifdef GL_SESSION_V1
        if (g->session.dir) {
            memcpy(GL_PROMPT(g) + g->count, g->output, (size_t)n * sizeof(int));
            ++g->session.turns;
            printf("\"session\":{\"turns\":%d,\"loaded_tokens\":%d,\"prefill_tokens\":%d,"
                   "\"suffix_tokens\":%d,\"pending\":true,\"synthetic_close\":%d},",
                   g->session.turns, origin, g->count-origin, g->count-input, input-origin-(origin!=0));
        }
#endif
        if (v->tokens) {
            if (v->completed != VI_LAYERS) return -1;
            printf("\"vision\":{\"backend\":\"" GL_VISION "\",\"grid\":[%d,%d],\"tokens\":%d,"
                   "\"first\":%d,\"layers\":%d,\"encoder_ns\":%" PRIu64 ",\"weight_bytes\":%" PRIu64 "},",
                   v->height, v->width, v->tokens, v->first, v->completed, v->ns, v->read_bytes);
        }
        printf("\"position\":%d,\"finish_reason\":\"%s\",\"prefill_ns\":%" PRIu64
               ",\"decode_ns\":%" PRIu64 ",\"resident_bytes\":%" PRId64
               ",\"peak_rss_bytes\":%" PRId64 ",\"token_ids\":[",
               g->position, stop ? "stop" : "length", g->prefill_ns, g->decode_ns,
               mem.resident_b, mem.resident_os_peak_b);
        for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", g->output[i]);
        const GlTraffic *p = g->rotation.traffic, *d = p + 1;
#ifdef GL_METAL_WALK
        const GlTraffic *draft = &g->rotation.draft_traffic;
        if (draft->loads != (uint64_t)(g->assisted ? g->draft->stats.blocks : 0)*GL_DRAFT_STREAM ||
            draft->bytes != draft->loads * DF_LAYER_BYTES) return -1;
#endif
        if (g->assisted) {
            const GlDraftStats *s = &g->draft->stats;
            if (s->committed + s->ordinary != n - 1 || s->rows < s->committed) return -1;
#if defined(GL_INT4) && defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH)
            if (g->visited != (uint64_t)(1 + s->blocks + s->ordinary) * LAYERS || s->weight_bytes) return -1;
#elif defined(GL_RESIDENT)
            if (g->cuda.visits[1] != (uint64_t)(s->blocks + s->ordinary) * LAYERS ||
                g->cuda.visits[2] != (uint64_t)s->blocks * DF_LAYERS || s->weight_bytes) return -1;
#else
            if (d->loads != (uint64_t)(s->blocks + s->ordinary) * GL_TARGET_STREAM) return -1;
#endif
            printf("],\"dflash2\":{\"blocks\":%d,\"target_rows\":%d,\"committed\":%d,"
                   "\"proposed\":%d,\"accepted\":%d,\"ordinary\":%d,\"max_width\":%d,"
                   "\"draft_ns\":%" PRIu64 ",\"target_ns\":%" PRIu64
                   ",\"assistant_projections\":%" PRIu64 ",\"streamed_q4_bytes\":%" PRIu64 "}",
                   s->blocks, s->rows, s->committed, s->rows - s->blocks,
                   s->committed - s->blocks, s->ordinary, s->max_width,
                   s->draft_ns, s->target_ns, s->projections, s->weight_bytes);
#ifdef GL_METAL_TREE
            printf(",\"target_tree\":{\"budget\":%d,\"depth\":%d,\"blocks\":%d,"
                   "\"side_blocks\":%d,\"side_rows\":%d,\"extra_rows\":%d}",
                   DF_NODES, DF_ROWS, s->trees, s->side_blocks, s->side_rows,
                   s->trees * (DF_NODES - DF_ROWS));
#endif
        } else putchar(']');
#ifdef GL_CHECK_STATE
        if (g->assisted && (g->draft->context_end<0 || g->draft->context_end>g->position ||
                           g->position-g->draft->context_end>=WINDOW)) return -1;
        if (gl_check_state(g,n)) return -1;
#endif
#ifdef GL_INT4
        printf(",\"int4\":{\"activation_rows\":%" PRIu64 ",\"global_q4_rows\":%" PRIu64
               ",\"local_bf16_rows\":%" PRIu64 ",\"layers\":%" PRIu64
               ",\"gpu_vision_projections\":%u,\"gpu_draft_projections\":%u}",
               g->quantized_rows, g->global_rows, g->local_rows, g->visited, g->gpu_vision, g->gpu_draft);
#ifdef GL_METAL_GRAPH
#ifdef GL_METAL_EMBED_KEEP
        printf(",\"embedding_retention\":{\"bytes\":%zu,\"load_ns\":%" PRIu64
               ",\"rows\":[%u,%u],\"value_reads\":%u}", GL_EMBED_BYTES, g->embedding_load_ns,
               g->metal.stats.embedding_rows[0], g->metal.stats.embedding_rows[1],
               g->metal.stats.embedding_reads);
#endif
#ifdef GL_METAL_RUNWAY
        printf(",\"target_runway\":{\"refills\":%" PRIu64 ",\"hints\":%" PRIu64
               ",\"before_release\":%" PRIu64 "}", d->retired_starts, d->hints, d->early_hints);
#endif
#ifdef GL_METAL_TARGET_KEEP
        uint64_t walks = g->device.waves[1];
#ifdef GL_METAL_FILE_KEEP
        if (g->rotation.file_count < GL_KEEP_COUNT || g->rotation.file_bytes < GL_TARGET_KEEP_BYTES ||
            g->bank_bytes != GL_BANK_BYTES(g->assisted)) return -1;
        printf(",\"target_file_views\":{\"ranges\":%u,\"mapped_bytes\":%zu,\"bank_bytes\":%zu}",
               g->rotation.file_count,g->rotation.file_bytes,g->bank_bytes);
#ifdef GL_METAL_FILE_RESIDENT
        if (g->metal.file_requested != g->rotation.file_count || !g->metal.file_set) return -1;
        printf(",\"target_residency_requested\":%u",g->metal.file_requested);
#endif
#endif
#ifdef GL_METAL_PROJECTION_READY
        if (g->metal.stats.ffn_waits[0] != p->loads || g->metal.stats.ffn_waits[1] != d->loads) return -1;
        printf(",\"projection_ready\":{\"early\":[%u,%u],\"ffn_waits\":[%u,%u]}",
               g->metal.stats.attention_early[0], g->metal.stats.attention_early[1],
               g->metal.stats.ffn_waits[0], g->metal.stats.ffn_waits[1]);
#endif
        if (g->rotation.fixed_bytes != GL_TARGET_KEEP_BYTES ||
            g->metal.stats.fixed_visits[0] != GL_KEEP_COUNT ||
            g->metal.stats.fixed_visits[1] != GL_KEEP_COUNT * walks ||
            p->loads != GL_TARGET_STREAM || d->loads != GL_TARGET_STREAM * walks ||
            p->bytes != p->loads * LAYER_BYTES || d->bytes != d->loads * LAYER_BYTES) return -1;
#if defined(GL_METAL_SPREAD5) || defined(GL_METAL_SPREAD9) || defined(GL_METAL_SPREAD30)
        printf(",\"target_retention\":{\"layers\":[");
        for (int i = 0; i < GL_KEEP_COUNT; i++) printf("%s%d", i ? "," : "", gl_fixed_layer(i));
        printf("],\"order\":\"%s\",\"bytes\":%" PRIu64
               ",\"load_ns\":%" PRIu64 ",\"visits\":[%u,%u]}",
#ifdef GL_METAL_SPREAD9
               "bank-first",
#else
               "sequence",
#endif
#else
        printf(",\"target_retention\":{\"first\":%d,\"last\":%d,\"bytes\":%" PRIu64
               ",\"load_ns\":%" PRIu64 ",\"visits\":[%u,%u]}", GL_KEEP_FIRST, GL_KEEP_END - 1,
#endif
               g->rotation.fixed_bytes, g->rotation.fixed_load_ns,
               g->metal.stats.fixed_visits[0], g->metal.stats.fixed_visits[1]);
#endif
#ifdef GL_METAL_ADVISE
        printf(",\"target_advised_bytes\":%" PRIu64, d->advised);
#ifdef GL_METAL_CLAIM
        printf(",\"target_partitions_per_layer\":%d", READ_PARTITIONS);
#ifdef GL_METAL_CLAIM_AHEAD
        printf(",\"target_advice_lead_partitions\":%d", g->rotation.target_width);
#if GL_METAL_ADVICE_FIRST_STREAM != 1
        printf(",\"target_advice_first_stream\":%d", GL_METAL_ADVICE_FIRST_STREAM);
#endif
#endif
#endif
#endif
#ifdef GL_METAL_DRAFT_KEEP
        if (g->assisted) {
            if (g->bank_bytes != GL_BANK_BYTES(1) ||
                g->draft->stats.weight_bytes != draft->loads * (DF_LAYER_BYTES - 4u*DF_COEF*H)) return -1;
            printf(",\"draft_retention\":{\"layers\":%d,\"bytes\":%zu,\"load_ns\":%" PRIu64 "}",
                   GL_DRAFT_PREFIX, GL_DRAFT_KEEP_BYTES, g->rotation.draft_load_ns);
        }
#endif
#ifdef GL_METAL_NO_RA
        printf(",\"os_readahead\":false");
#endif
#ifdef GL_METAL_STREAM_SHARD
        printf(",\"stream_shard\":%d", GL_METAL_STREAM_SHARD);
#elif defined(GL_METAL_DECODE_IO)
        printf(",\"stream_shard\":\"decode\"");
#endif
#ifdef GL_METAL_WAIT_REUSE
        printf(",\"refill_ns\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "]",
               g->rotation.refill_ns[0], g->rotation.refill_ns[1], g->rotation.refill_ns[2]);
#endif
        printf(",\"metal_graph\":{\"submissions\":[%u,%u,%u],\"syncs\":[%u,%u,%u],"
               "\"layers\":[%u,%u,%u],\"ready\":%u,\"released\":%u,"
#ifdef GL_METAL_TOP16
               "\"draft_top16_single_scan\":true,"
#ifdef GL_METAL_FFN_SG2
               "\"ffn_sg2_dispatches\":%u,"
#endif
#endif
#ifdef GL_METAL_MERGE_SCALARS
               "\"merge_scalars\":true,"
#endif
#ifdef GL_METAL_LAST_ROW
               "\"last_row_prefill\":true,"
#endif
#ifdef GL_METAL_LOCAL_REUSE
               "\"local_reuse\":true,"
#endif
#ifdef GL_METAL_ACTIVE_SPLITS
               "\"active_splits\":true,"
#endif
#ifdef GL_METAL_SPLIT_EXP
               "\"split_exp\":true,"
#endif
#ifdef GL_METAL_PACKED_DECODE
#ifdef GL_METAL_BF_ROWS
               "\"bf16_row_reuse\":true,"
#endif
               "\"compact_decode_layer_rows\":%u,"
#ifdef GL_METAL_KV_TILE
               "\"kv_tile_rows\":%u,\"kv_tile_heads\":2,\"kv_tile_dispatches\":%u,"
#ifdef GL_METAL_KV_REG
               "\"kv_tile_register\":true,"
#endif
#endif
#ifdef GL_METAL_TREE_WIDE
               "\"tree_register16_dispatches\":%u,"
#endif
#endif
#ifdef GL_METAL_READER_READY
               "\"reader_ahead\":%u,\"done_waits\":%u,"
#endif
#ifdef GL_METAL_GLOBAL_LINEAR
               "\"global_linear_panels\":%u,"
#endif
#ifdef GL_METAL_LOCAL_DIRECT
               "\"local_direct_panels\":%u,"
#ifdef GL_METAL_RING_PREFILL
               "\"local_ring_prefill\":true,"
#endif
#endif
#ifdef GL_METAL_REGISTER
#ifdef GL_METAL_K32
               "\"register_k_unroll\":32,"
#endif
               "\"mpp_i8\":0,\"register_i8\":%u,"
#else
               "\"mpp_i8\":%u,"
#endif
               "\"draft_panels\":%u,\"dispatches\":%u,\"replays\":%u,\"widths\":%u}",
               g->metal.stats.submissions[0], g->metal.stats.submissions[1], g->metal.stats.submissions[2],
               g->metal.stats.completions[0], g->metal.stats.completions[1], g->metal.stats.completions[2],
               g->metal.stats.visits[0], g->metal.stats.visits[1], g->metal.stats.visits[2],
               g->metal.stats.received, g->metal.stats.released,
#ifdef GL_METAL_FFN_SG2
               g->metal.stats.ffn_sg2,
#endif
#ifdef GL_METAL_PACKED_DECODE
               g->metal.stats.compact_rows,
#ifdef GL_METAL_KV_TILE
               (unsigned)GL_METAL_KV_TILE, g->metal.stats.tiled_layers,
#endif
#ifdef GL_METAL_TREE_WIDE
               g->metal.stats.tree_wide,
#endif
#endif
#ifdef GL_METAL_READER_READY
               g->metal.stats.ahead, g->metal.stats.wait_calls,
#endif
#ifdef GL_METAL_GLOBAL_LINEAR
               g->metal.stats.global_linear,
#endif
#ifdef GL_METAL_LOCAL_DIRECT
               g->metal.stats.local_direct,
#endif
               g->metal.stats.panels,
               g->metal.stats.draft_panels, g->metal.stats.dispatches, g->metal.stats.replays,
#ifdef GL_METAL_CAPTURE
               g->metal.width[DF_RECORDINGS-1].icb ? DF_RECORDINGS : 1u
#else
               0u
#endif
               );
#endif
#ifdef GL_METAL_WALK
        printf(",\"draft_walk\":{\"layers\":%" PRIu64 ",\"bytes\":%" PRIu64
               ",\"wait_ns\":%" PRIu64 "}", draft->loads, draft->bytes, draft->wait_ns);
#endif
#if defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH)
        if (p->loads || d->loads || g->rotation.started) return -1;
        printf(",\"residency\":{\"weight_arena_bytes\":%zu,\"load_ns\":%" PRIu64
               ",\"target_layers\":%d,\"draft_layers\":%d,\"source_fds_closed\":%d,\"rotation_timers_active\":false}",
               g->resident.loaded, g->resident.load_ns, LAYERS, g->assisted ? DF_LAYERS : 0, SHARDS + g->assisted);
#endif
#endif
#ifdef GL_CUDA_GRAPH
        const GlTraffic *a = &g->rotation.draft_traffic;
#ifdef GL_RESIDENT
        if (p->loads || d->loads || a->loads || g->rotation.started || g->cuda.visits[0] != (uint64_t)((g->count - origin + CONTEXT-1)/CONTEXT)*LAYERS) return -1;
        printf(",\"residency\":{\"weight_arena_bytes\":%zu,\"load_ns\":%" PRIu64
               ",\"target_layers\":%d,\"draft_layers\":%d,\"source_fds_closed\":%d,\"rotation_timers_active\":false}",
               RESOURCES(g).loaded, RESOURCES(g).load_ns, LAYERS, g->assisted ? DF_LAYERS : 0, SHARDS + g->assisted
#ifndef GL_INT4
               - g->vision.enabled
#endif
               );
#endif
        printf(",\"mapped\":{\"window_bytes\":%zu,\"retired\":[%" PRIu64 ",%" PRIu64
               "],\"retire_ns\":[%" PRIu64 ",%" PRIu64 "]}", g->rotation.map_window,
               p->mapped_releases, d->mapped_releases, p->release_ns, d->release_ns);
        printf(",\"ranges\":{\"per_layer\":%d,\"attention_loads\":[%" PRIu64 ",%" PRIu64
               "],\"attention_reuses\":[%" PRIu64 ",%" PRIu64 "],\"attention_wait_ns\":[%" PRIu64
               ",%" PRIu64 "],\"ffn_wait_ns\":[%" PRIu64 ",%" PRIu64 "]}",
               g->rotation.target_parts, p->attention_loads, d->attention_loads,
               p->attention_reuses, d->attention_reuses, p->attention_wait_ns,
               d->attention_wait_ns, p->ffn_wait_ns, d->ffn_wait_ns);
        printf(",\"readers\":{\"target\":%d,\"draft\":%d,\"target_jobs\":%" PRIu64
               ",\"draft_jobs\":%" PRIu64 ",\"target_span_ns\":%" PRIu64
               ",\"draft_span_ns\":%" PRIu64 ",\"draft_wait_ns\":%" PRIu64 "}",
               g->rotation.target_width, g->rotation.draft_width, d->reader_jobs,
               a->reader_jobs, d->read_span_ns, a->read_span_ns, a->wait_ns);
        printf(",\"cuda_graph\":{\"launches\":%" PRIu64 ",\"syncs\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64
               "],\"layers\":[%" PRIu64 ",%" PRIu64 ",%" PRIu64 "],\"draft_layer_bytes\":%" PRIu64
               ",\"nodes_x1\":%u,\"nodes_x8\":%u,\"forks_x1\":%u,\"forks_x8\":%u}",
               g->cuda.launches, g->cuda.waits[0], g->cuda.waits[1], g->cuda.waits[2],
               g->cuda.visits[0], g->cuda.visits[1], g->cuda.visits[2], g->rotation.draft_traffic.bytes,
               g->cuda.nodes[0], g->cuda.nodes[DF_ROWS - 1], g->cuda.forks[0], g->cuda.forks[DF_ROWS - 1]);
#endif
        if (printf(",\"rotation\":{\"banks\":%d,\"bank_bytes\":%zu,\"readers\":%d,"
                   "\"decode_readers\":%d,\"retained_head_bytes\":%zu,"
                   "\"prefill_adjacent\":%" PRIu64 ",\"decode_adjacent\":%" PRIu64
                   ",\"prefill_reuses\":%" PRIu64 ",\"decode_reuses\":%" PRIu64
                   ",\"prefill_first_wait_ns\":%" PRIu64 ",\"decode_first_wait_ns\":%" PRIu64 ","
                   "\"prefill_loads\":%" PRIu64 ",\"prefill_bytes\":%" PRIu64
                   ",\"prefill_overlaps\":%" PRIu64 ",\"decode_loads\":%" PRIu64
                   ",\"decode_bytes\":%" PRIu64 ",\"decode_overlaps\":%" PRIu64
                   ",\"prefill_wait_ns\":%" PRIu64 ",\"decode_wait_ns\":%" PRIu64
                   ",\"prefill_layer_ns\":%" PRIu64 ",\"decode_layer_ns\":%" PRIu64
                   ",\"prefill_head_ns\":%" PRIu64 ",\"decode_head_ns\":%" PRIu64
                   ",\"prefill_process_read_bytes\":%" PRId64 ",\"decode_process_read_bytes\":%" PRId64 "},"
                   "\"gpu\":{\"prefill_projections\":%" PRIu64 ",\"decode_projections\":%" PRIu64
                   ",\"prefill_waves\":%" PRIu64 ",\"decode_waves\":%" PRIu64 "}}\n",
#ifdef GL_RESIDENT
                   0, (size_t)0, 0,
#else
                   BANKS, LAYER_BYTES, g->rotation.width,
#endif
#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_WALK)
                   g->rotation.target_width,
#else
                   g->rotation.width < DECODE_READERS ? g->rotation.width : DECODE_READERS,
#endif
                   g->retained_head ? HEAD_BYTES : (size_t)0,
                   p->adjacent, d->adjacent, p->reuses, d->reuses,
                   p->first_wait_ns, d->first_wait_ns, p->loads, p->bytes, p->overlaps,
                   d->loads, d->bytes, d->overlaps,
                   p->wait_ns, d->wait_ns, p->layer_ns, d->layer_ns,
                   p->head_ns, d->head_ns, p->disk_bytes, d->disk_bytes,
                   g->device.completed[0], g->device.completed[1],
                   g->device.waves[0], g->device.waves[1]) < 0 || fflush(stdout)) return -1;
    }
    return ferror(stdin) ? -1 : 0;
}
#endif

static int arg(const char *s, int maximum) {
    char *end;
    long n = strtol(s, &end, 10);
    return !*s || *end || n < 1 || n > maximum ? -1 : (int)n;
}

int main(int argc, char **argv) {
    Files files = {0};
#if defined(GL_SESSION_V1) && !defined(GL_PREFILL_STAGES)
    int directory = 0;
    const char *identity = NULL;
    if (argc > 3 && !strcmp(argv[argc-3], "--append")) {
        struct stat st;
        directory = arg(argv[argc-2], INT_MAX);
        identity = argv[argc-1];
        if (directory < 3 || fstat(directory, &st) || !S_ISDIR(st.st_mode) ||
            st.st_uid != geteuid() || (st.st_mode & 077) || strlen(identity) != 64) return 2;
        argc -= 3;
    }
#endif
#ifdef GL_INT4
    if (argc < 2 || strcmp(argv[argc-1], "--int4")) return 2;
    argc--;
#endif
    int image = argc > 1 && !strcmp(argv[argc - 1], "--vision");
    if (image) argc--; /* final flag follows all source descriptors */
    int assisted = argc == 4 + SHARDS + image;
    uint16_t endian = 1;
    if ((!assisted && argc != 3 + SHARDS + image) || *(unsigned char *)&endian != 1 || sizeof(off_t) < 8) return 2;
#ifdef GL_RESIDENT
    int workers = arg(argv[1], MAX_WORKERS), gb = arg(argv[2], GL_RESIDENT_GB);
    if (gb != GL_RESIDENT_GB || getenv("SALT_GLIMMER_MAPPED") || getenv("SALT_GLIMMER_SPLIT_READ") ||
        getenv("SALT_GLIMMER_TARGET_READERS") || getenv("SALT_GLIMMER_DRAFT_READERS")) return 2;
#elif defined(GL_METAL_SPREAD30)
    int workers = arg(argv[1], MAX_WORKERS), gb = arg(argv[2], 12);
    if (gb != 12 || !assisted) return 2;
#else
    int workers = arg(argv[1], MAX_WORKERS), gb = arg(argv[2], 8);
#endif
    if (workers < 1 || gb < 2) return 2;
    for (int i = 0; i < SHARDS + image; i++) {
        struct stat st;
        int fd = arg(argv[3 + i], INT_MAX);
        if (fd < 3 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            (fcntl(fd, F_GETFL) & O_ACCMODE) != O_RDONLY) return 2;
        files.fd[i] = fd;
        files.size[i] = (uint64_t)st.st_size;
    }
    uint64_t limit = (uint64_t)gb * 1000000000u;
    size_t planned = salt_manifest_static_bytes() +
        2u * 8u * CONTEXT * workers * sizeof(float) + 64000000u;
    if (planned >= limit) return 2;
    long page = sysconf(_SC_PAGESIZE);
    if (page <= 0 || HEAD_BYTES > ROLLING_BYTES) return 2;
#ifdef GL_RESIDENT
    int retain = 1;
    size_t total = GL_TARGET_BYTES + (assisted ? GL_ASSISTANT_BYTES : 0);
    Glimmer *g = allocate(total, &planned, limit, assisted);
#else
#ifdef GL_METAL_FILE_KEEP
    if (page != GL_FILE_PAGE || GL_FILE_CHARGE(page) >= limit - planned) return 2;
    planned += GL_FILE_CHARGE(page);
#endif
    size_t bound = GL_BANK_BYTES(assisted);
    int retain = sizeof(Glimmer) + bound + 2u * (size_t)page < limit - planned;
    if ((assisted || GL_KEEP_COUNT != 0) && !retain) return 2;
    Glimmer *g = allocate(retain ? bound : ROLLING_BYTES, &planned, limit, assisted);
#endif
    if (!g) return 2;
#if defined(GL_SESSION_V1) && !defined(GL_PREFILL_STAGES)
    if (directory) {
        if (!assisted || image || salt_sha256_hex_parse(identity, g->session.compatibility)) {
            gl_free(g);
            return 2;
        }
        g->session.dir = directory;
    }
#endif
    g->retained_head = retain;
    g->workers = workers;
#if defined(GL_CUDA_GRAPH) && !defined(GL_RESIDENT)
    const char *split = getenv("SALT_GLIMMER_SPLIT_READ");
    if (split && strcmp(split, "0") && strcmp(split, "1")) { gl_free(g); return 2; }
    g->cuda.split = split && !strcmp(split, "1");
    const char *target_width = getenv("SALT_GLIMMER_TARGET_READERS");
    const char *draft_width = getenv("SALT_GLIMMER_DRAFT_READERS");
    if (target_width) g->cuda.target_readers = arg(target_width, workers);
    if (draft_width) g->cuda.draft_readers = arg(draft_width, workers);
    if (g->cuda.target_readers < 0 || g->cuda.draft_readers < 0) {
        gl_free(g);
        return 2;
    }
#endif
    g->limit = limit;
    g->pool.nthreads = g->pool.aq4_threads = g->pool.apool_threads = workers;
    g->pool.max_tokens = CONTEXT;
    salt_kernels_set_simd(1);
    salt_kernels_set_tiled(1);
    int rc = 2;
#ifdef GL_RESIDENT
    uint64_t load_start = salt_manifest_now_ns();
#endif
    int side_fd = assisted ? arg(argv[3 + SHARDS + image], INT_MAX) : -1;
    if (bind_weights(g, &files) || (image && bind_image(&g->vision, files)) ||
        (assisted && bind_draft(g, side_fd))) goto done;
#ifdef GL_RESIDENT
    if (RESOURCES(g).loaded != total) goto done;
    /* MLX shares shard three; the official vision tower owns shard four. */
    int close_count = SHARDS;
#ifndef GL_INT4
    close_count -= image;
#endif
    for (int i = 0; i < close_count; i++) if (close(files.fd[i])) goto done;
    if (assisted && close(side_fd)) goto done;
    RESOURCES(g).load_ns = salt_manifest_now_ns() - load_start;
    g->rotation.next = LAYERS;
    g->rotation.held = -1;
#endif
#ifdef GL_METAL_STREAM_SHARD
    /* 1-based canonical shard. Keep the same authenticated descriptor,
     * byte ranges and reader destinations; change only Darwin caching. */
    for (unsigned shards=GL_METAL_STREAM_SHARD; shards; shards/=10) {
        unsigned index=shards%10;
        if (!index || index>SHARDS || fcntl(files.fd[index-1], F_NOCACHE, 1)==-1) goto done;
    }
#ifdef GL_METAL_BLOCK_IO
    if (!retain || page != 16384) goto done;
    g->stream_fd = files.fd[GL_METAL_STREAM_SHARD-1];
#endif
#endif
#ifdef GL_METAL_NO_RA
    /* These readers already own the exact next ranges. Avoid implicit
     * sequential speculation across unrelated parts of the package. */
    for (int i=0; i<SHARDS; ++i)
        if (fcntl(files.fd[i], F_RDAHEAD, 0) == -1) goto done;
    if (assisted && fcntl(side_fd, F_RDAHEAD, 0) == -1) goto done;
#endif
    if (gl_compile(g)) goto done;
#ifndef GL_RESIDENT
    if (gl_rotation_init(g, LAYER_BYTES)) goto done;
#ifdef GL_METAL_WALK
    if (assisted && gl_draft_rotation_init(g)) goto done;
#endif
#endif
    if (salt_attn_pool_init(&g->pool) || gl_memory(g, NULL)) goto done;
#ifdef GL_CUDA_GRAPH
#ifndef GL_RESIDENT
    const char *mapped = getenv("SALT_GLIMMER_MAPPED");
    if (mapped && strcmp(mapped, "0") && strcmp(mapped, "1")) goto done;
    if (mapped && !strcmp(mapped, "1") && gl_map_target(g, (size_t)page, &planned)) goto done;
    if (!retain || (assisted && gl_draft_rotation_init(g))) goto done;
#endif
    g->cuda.scale = 1.0f / salt_sqrtf((float)DIM);
    if (gl_graph_prepare(g, sizeof *g, sizeof(GlDraft)) || gl_memory(g, NULL)) goto done;
#endif
#ifdef GL_METAL_GRAPH
#ifdef GL_METAL_DECODE_IO
    g->metal.target_fds = files.fd;
#endif
    g->metal.scale = 1.0f / salt_sqrtf((float)DIM);
    if (gl_metal_prepare(g) || gl_memory(g, NULL)) goto done;
#endif
    printf("READY " GL_FORMAT " %d %d %d %d %u %zu %zu " GL_BACKEND "%s%s\n",
           GL_POSITIONS, MAX_BATCH, MAX_OUTPUT, workers, g->program.cell_count,
           planned,
#ifdef GL_INT4
           GL_STATE_BYTES(g),
#else
           sizeof g->keys + sizeof g->values,
#endif
           assisted ? " dflash2" : "",
#if defined(GL_SESSION_V1) && !defined(GL_PREFILL_STAGES)
#ifdef GL_CHECK_STATE
           g->session.dir ? " append-check-v1" :
#else
           g->session.dir ? " append-live-v1" :
#endif
#endif
           image ? " vision" : "");
#ifdef GL_PREFILL_STAGES
    if (!fflush(stdout)) rc = gl_prefill_stages(g) ? 1 : 0;
#else
    if (!fflush(stdout)) rc = serve(g) ? 1 : 0;
#endif
done:
    gl_free(g);
    return rc;
}
