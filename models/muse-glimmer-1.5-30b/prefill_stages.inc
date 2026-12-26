/* Offline, same-host, text-only wave replay. Not linked into the server.
 * Cache layout v1: both complete BF16 rings, global compressed rows [0,p).
 * No raw pointers, expanded KV, score planes, weights or stale draft rows.
 * Prefixes end before the first feature tap of the original final window. */
#include "sha256.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>

enum StageIo { SAVE, RESTORE, COMPARE };
typedef struct {
    int fd;
    enum StageIo mode;
    uint64_t offset;
    void *scratch;
#ifdef GL_BF16_ATTENTION
    int probe;
    uint64_t changed;
    SaltSha256 digest;
#endif
} StageFile;

/* Compare in the retired projection plane; never allocate a second KV. */
static int stage_bytes(StageFile *f, void *data, size_t bytes) {
    unsigned char *p = data;
    while (bytes) {
        size_t n = bytes < 1048576 ? bytes : 1048576;
        ssize_t k = f->mode == SAVE ? write(f->fd, p, n) :
            read(f->fd, f->mode == COMPARE ? f->scratch : p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) return -1;
#ifdef GL_BF16_ATTENTION
        if (f->probe) {
            const unsigned char *reference = f->scratch;
            salt_sha256_update(&f->digest, p, (size_t)k);
            for (ssize_t j = 0; j < k; ++j) f->changed += p[j] != reference[j];
        } else
#endif
        if (f->mode == COMPARE && memcmp(p, f->scratch, (size_t)k)) return -1;
        p += k;
        f->offset += (size_t)k;
        bytes -= (size_t)k;
    }
    return 0;
}

static int stage_data(Glimmer *g, StageFile *f, int pos, int oracle) {
    int n = g->count - pos < CONTEXT ? g->count - pos : CONTEXT;
    int end = oracle ? pos + n : pos;
    uint32_t header[] = {0x31574c47, (uint32_t)oracle, pos, end, g->count, g->cap,
        LAYERS, RING, WINDOW, KV, sizeof(SaltFractionalBlock32), CONTEXT, H};
    /* A physical optimization may change the binary but not this track. */
    char track[] = "a40eef960bfbb0afd41ced4ba1fc168f46d968bf:1966a87abdb368b106ae19d1382667ecf6d0b928:"
                   "salt-fractional-v1:global-q4-g32:local-bf16";
    uint8_t ids[32];
    enum StageIo mode = f->mode;
    if (mode == RESTORE) f->mode = COMPARE;
    if (salt_sha256_bytes(GL_PROMPT(g), (size_t)g->count * sizeof(int), ids) ||
        stage_bytes(f, header, sizeof header) || stage_bytes(f, track, sizeof track) ||
        stage_bytes(f, ids, sizeof ids)) return -1;
    f->mode = mode;
#ifdef GL_BF16_ATTENTION
    /* The ordered prefix is a fixed input, not a BF16 checkpoint. Check
     * header, track and prompt exactly before measuring payload differences. */
    if (oracle && mode == COMPARE) {
        f->probe = 1;
        salt_sha256_init(&f->digest);
        salt_sha256_update(&f->digest, GL_FORMAT, sizeof GL_FORMAT);
    }
#endif
    for (int side = 0; side < 2; ++side) {
        if (stage_bytes(f, g->cached[side].local, sizeof g->cached[side].local)) return -1;
        if (!oracle && stage_bytes(f, g->cached[side].global, sizeof g->cached[side].global)) return -1;
        size_t first = (size_t)((oracle ? pos : CONTEXT) - CONTEXT) * (KV / 32);
        size_t blocks = (size_t)(end - CONTEXT) * (KV / 32) - first;
        for (int layer = 0; layer < 13; ++layer)
            if (stage_bytes(f, gl_long(g)->history[side][layer] + first,
                            blocks * sizeof(SaltFractionalBlock32))) return -1;
    }
    if (!oracle) return 0;
    if (stage_bytes(f, g->states, (size_t)n * H * sizeof(float))) return -1;
    if (end == g->count) {
        size_t taps = (size_t)(end - g->draft->context_end);
        if (taps >= WINDOW || stage_bytes(f, g->draft->features, taps * DF_INPUT * sizeof(float)) ||
            stage_bytes(f, g->logits, sizeof g->logits) ||
            stage_bytes(f, &g->selected, sizeof g->selected)) return -1;
    }
    return 0;
}

static int stage_file(Glimmer *g, int pos, int oracle, enum StageIo mode) {
    char path[64], tmp[80];
    snprintf(path, sizeof path, "%d.%s", pos, oracle ? "next" : "kv");
    snprintf(tmp, sizeof tmp, "%s.partial", path);
    uint64_t t = salt_manifest_now_ns();
    int fd = mode == SAVE ? open(tmp, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600) :
                            open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    struct stat st;
    StageFile file = {.fd=fd, .mode=mode, .scratch=g->up};
    int rc = fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != geteuid() ||
        (st.st_mode & 077) || st.st_nlink != 1 || stage_data(g, &file, pos, oracle) ||
        (mode == SAVE ? fsync(fd) : (uint64_t)st.st_size != file.offset);
    if (fd >= 0 && close(fd)) rc = 1;
    if (!rc && mode == SAVE && (link(tmp, path) || unlink(tmp))) rc = 1;
    if (rc) {
        fprintf(stderr, "stage file failed: %s mode=%d byte=%" PRIu64 " errno=%d\n",
                path, mode, file.offset, errno);
        return -1;
    }
#ifdef GL_BF16_ATTENTION
    if (file.probe) {
        char hex[65];
        uint8_t digest[32];
        salt_sha256_final(&file.digest, digest);
        for (int j = 0; j < 32; ++j) snprintf(hex+2*j, 3, "%02x", digest[j]);
        printf("FILE measured %s bytes=%" PRIu64 " ns=%" PRIu64
               " different_bytes=%" PRIu64 " bf16_payload_sha256=%s\n",
               path, file.offset, salt_manifest_now_ns()-t, file.changed, hex);
        return fflush(stdout);
    }
#endif
    printf("FILE %s %s bytes=%" PRIu64 " ns=%" PRIu64 "\n",
           mode == SAVE ? "export" : mode == RESTORE ? "restore" : "matched", path,
           file.offset, salt_manifest_now_ns() - t);
    return fflush(stdout);
}

/* A non-final wave ends at the existing last-layer GPU fence. Only the
 * actual end of the prompt runs the normal final norm/head/selection. */
static int stage_finish(void *ctx, const float *last, float *logits) {
    Glimmer *g = ctx;
    if (g->start + g->batch == g->count) return final(ctx, last, logits);
    return g->cursor == g->layer_end[LAYERS - 1] && !g->cuda.status && !g->cuda.host_error ? 0 : -1;
}

static int stage_publish(void *ctx, int pos) {
    Glimmer *g = ctx;
    if (pos == g->count) return publish_prompt(ctx, pos);
    if (pos != g->start + g->batch || pos % CONTEXT || pos >= g->count || gl_memory(g, NULL)) return -1;
    g->position = pos;
    return 0;
}

typedef struct { Glimmer *g; int end; } StageRange;
static int stage_compute(void *arg) {
    StageRange *range = arg;
    Glimmer *g = range->g;
    static const SaltTextPrefillOps ops = {.embed = embed, .attention = attention,
        .feed_forward = ffn, .finish = stage_finish, .publish_position = stage_publish};
    int start = g->position;
    g->prefill.transition_generation = ++g->generation;
    uint64_t t = salt_manifest_now_ns();
    int rc = salt_text_prefill_execute(&g->prefill, &ops, g, start, GL_PROMPT(g) + start,
                                       range->end - start, g->logits);
    g->prefill_ns = salt_manifest_now_ns() - t;
    return rc;
}

static int stage_range(Glimmer *g, int end, const char *kind) {
    int start = g->position, n = end - start;
    StageRange range = {g, end};
    uint64_t visits = g->cuda.visits[0], waits = g->cuda.waits[0];
    uint64_t global = g->global_rows, local = g->local_rows, proj = g->device.completed[0];
    uint64_t waves = (n + CONTEXT - 1) / CONTEXT;
    SaltMemSnapshot mem;
    printf("BEGIN %s start=%d end=%d\n", kind, start, end);
    if (fflush(stdout) || n <= 0 || end > g->count || salt_attn_pool_team_run(&g->pool, stage_compute, &range) ||
        g->position != end || gl_memory(g, &mem) || g->cuda.waits[0] - waits != waves ||
        g->cuda.visits[0] - visits != LAYERS * waves || g->global_rows - global != 13u * n ||
        g->local_rows - local != 39u * n || g->device.completed[0] - proj !=
            (uint64_t)((n + MAX_BATCH - 1) / MAX_BATCH) * LAYERS * 8 + (end == g->count)) {
        fprintf(stderr, "stage failed: pos=%d cell=%u status=%d\n", g->position, g->cursor, g->cuda.status);
        return -1;
    }
    printf("END %s start=%d rows=%d end=%d ns=%" PRIu64 " visits=%" PRIu64 " fences=%" PRIu64
           " projections=%" PRIu64 " peak=%" PRIu64 " head=%d\n", kind, start, n, end, g->prefill_ns,
           g->cuda.visits[0] - visits, g->cuda.waits[0] - waits, g->device.completed[0] - proj,
           (uint64_t)mem.resident_os_peak_b, end == g->count);
    return fflush(stdout);
}

#ifdef GL_BF16_C99
static int stage_tail(void *opaque) {
    Glimmer *g=opaque;
    int64_t before=disk_counter();
    return generate_tail(g,salt_manifest_now_ns(),before);
}

/* Restore the immutable ordered prefix first. End this bounded fixture at
 * the next wave so the usual terminal norm/head and assistant taps run.
 * Neither the checkpoint nor the source request is rewritten. */
static int stage_decode(Glimmer *g, int from, int cap) {
    int end=g->count-from<CONTEXT ? g->count : from+CONTEXT;
    if (cap<2 || cap>MAX_OUTPUT || end>GL_POSITIONS-cap) return -1;
    g->count=end;
    g->cap=cap;
    g->draft->context_end=gl_dflash_window_start(end,cap);
    if (from>g->draft->context_end || stage_range(g,end,"test")) return -1;
    int n=salt_attn_pool_team_run(&g->pool,stage_tail,g);
    const GlDraftStats *d=&g->draft->stats;
    if (n<2 || n>cap || g->position!=end+n-1 || g->cuda.status || g->cuda.host_error ||
        d->committed+d->ordinary!=n-1 || !d->blocks || gl_memory(g,NULL) ||
        g->cuda.launches!=(uint64_t)(d->blocks+d->ordinary) ||
        g->cuda.waits[1]!=g->cuda.launches || g->cuda.waits[2]!=(uint64_t)d->blocks) return -1;
    printf("DECODE start=%d position=%d count=%d ns=%" PRIu64 " blocks=%d rows=%d"
           " committed=%d ordinary=%d draft_ns=%" PRIu64 " target_ns=%" PRIu64
           " launches=%" PRIu64 " ids=",end,g->position,n,g->decode_ns,d->blocks,d->rows,
           d->committed,d->ordinary,d->draft_ns,d->target_ns,g->cuda.launches);
    for (int i=0;i<n;i++) printf("%s%d",i ? "," : "",g->output[i]);
    putchar('\n');
    return fflush(stdout);
}
#endif

int gl_prefill_stages(Glimmer *g) {
    int from, to;
    char verb[8];
    if (!g->cuda.ready || !g->assisted || g->vision.enabled || sizeof(int) != 4 ||
        scanf("%7s %d %d %d %d", verb, &g->count, &g->cap, &from, &to) != 5) return -1;
#ifdef GL_BF16_C99
    int cap=0;
    if (!strcmp(verb,"DECODE")) {
        if (to || !from || scanf(" %d",&cap)!=1 || cap<2 || cap>MAX_OUTPUT) return -1;
    } else
#endif
    if (strcmp(verb,"WAVE")) return -1;
    if (getchar() != '\n' ||
        g->count != GL_POSITIONS - MAX_OUTPUT || g->cap != MAX_OUTPUT || (!from && !to) ||
        from < 0 || to < 0 || from % CONTEXT || to % CONTEXT || from >= g->count || to >= g->count ||
        (to && to <= from) || fread(GL_PROMPT(g), sizeof(int), g->count, stdin) != (size_t)g->count) return -1;
#ifdef GL_BF16_ATTENTION
    /* Never produce or extend an ordered checkpoint with alternate math. */
    if (to || !from) return -1;
#endif
    for (int i = 0; i < g->count; i++) {
        int id = GL_PROMPT(g)[i];
        if ((unsigned)id >= VOCAB || id == VI_TOKEN || id == VI_START || id == VI_END) return -1;
    }
    g->draft->context_end = gl_dflash_window_start(g->count, g->cap);
    if (from > g->draft->context_end || to > g->draft->context_end) return -1;
    if (from) {
        if (stage_file(g, from, 0, RESTORE)) return -1;
        g->position = from;
#ifdef GL_BF16_C99
        if (cap) return stage_decode(g,from,cap);
#endif
        /* Only a replay measures the next wave. A producer resumes at
         * the checkpoint and advances directly to its next export. */
        if (!to) {
            int end = from + CONTEXT < g->count ? from + CONTEXT : g->count;
            if (stage_range(g, end, "test") || stage_file(g, from, 1, COMPARE)) return -1;
        }
    }
    if (to) {
        if (g->position < to && stage_range(g, to, "prefix")) return -1;
        if (g->position != to || stage_file(g, to, 0, SAVE)) return -1;
        int end = to + CONTEXT < g->count ? to + CONTEXT : g->count;
        if (stage_range(g, end, "reference") || stage_file(g, to, 1, SAVE)) return -1;
    }
    return 0;
}
