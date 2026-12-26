/* GLKV001: explicit checkpoints of a completed split-INT4 DFlash turn.
 * Only this process's private directory descriptor crosses the launcher.
 * A cache ID is the SHA-256 of the complete canonical file, not a path.
 * Supported hosts are little-endian (checked at startup). No C struct,
 * uncommitted speculative row, command buffer or weight is serialized. */
#include "sha256.h"

typedef struct {
    int fd, reading, failed;
    uint64_t bytes;
    SaltSha256 hash;
} GlTransfer;

static int transfer(GlTransfer *io, void *base, size_t bytes) {
#ifdef GL_CHECK_STATE
    if (io->fd == -1) {
        salt_sha256_update(&io->hash, base, bytes);
        return 0;
    }
#endif
    unsigned char *ptr = base;
    while (bytes) {
        size_t part = bytes > 1048576u ? 1048576u : bytes;
        ssize_t n = io->reading ? read(io->fd, ptr, part) : write(io->fd, ptr, part);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            io->failed = n < 0;
            return -1;
        }
        salt_sha256_update(&io->hash, ptr, (size_t)n);
        ptr += n;
        bytes -= (size_t)n;
        io->bytes += (size_t)n;
    }
    return 0;
}

static int transfer_ring(GlTransfer *io, uint16_t *rows, int cap, int width, int begin, int end) {
    while (begin < end) {
        int seat = begin % cap, n = cap - seat;
        if (n > end - begin) n = end - begin;
        if (transfer(io, rows + (size_t)seat * width, (size_t)n * width * sizeof(*rows))) return -1;
        begin += n;
    }
    return 0;
}

static int transfer_state(Glimmer *g, GlTransfer *io, char id[65]) {
    unsigned char magic[8] = "GLKV001", identity[32], digest[32];
    memcpy(identity, g->session.compatibility, sizeof identity);
    uint32_t fields[] = {(uint32_t)g->position, (uint32_t)g->session.turns,
        (uint32_t)g->session.effort, (uint32_t)g->draft->context_end, (uint32_t)g->selected};
    if (transfer(io, magic, sizeof magic) || memcmp(magic, "GLKV001", sizeof magic) ||
        transfer(io, identity, sizeof identity) || memcmp(identity, g->session.compatibility, 32) ||
        transfer(io, fields, sizeof fields)) return -1;
    if (!fields[0] || fields[0] >= GL_POSITIONS || !fields[1] || fields[1] > fields[0] ||
        fields[2] >= 4 || fields[3] > fields[0] || fields[0] - fields[3] >= WINDOW ||
        fields[4] >= VOCAB) return -1;
    int pos = (int)fields[0], end = (int)fields[3];
    int first = pos < WINDOW ? 0 : pos - WINDOW + 1;
    if (transfer(io, GL_PROMPT(g), (size_t)(pos + 1) * sizeof(int)) ||
        GL_PROMPT(g)[0] != 200000 || GL_PROMPT(g)[pos] != (int)fields[4]) return -1;
    for (int t = 0; t <= pos; ++t) if ((unsigned)GL_PROMPT(g)[t] >= VOCAB) return -1;
    for (int side = 0; side < 2; ++side) {
        for (int l = 0; l < 39; ++l)
            if (transfer_ring(io, g->cached[side].local[l], RING, KV, first, pos)) return -1;
        const size_t stride = (KV / 32) * sizeof(SaltFractionalBlock32);
        for (int l = 0; l < 13; ++l) {
            if (transfer(io, g->cached[side].global[l], (pos < CONTEXT ? pos : CONTEXT) * stride))
                return -1;
#ifdef GL_LONG_CUDA
            if (pos > CONTEXT && transfer(io, gl_long(g)->history[side][l], (pos - CONTEXT) * stride))
                return -1;
#endif
        }
    }
    /* The pending token must enter PREFILL before another proposal. The
     * oldest target row is therefore already outside the next draft window.
     * It may never have been materialized when a reserved B1 step stopped
     * immediately. Never export a spare seat from a previous conversation. */
    int draft_first = pos < WINDOW - 1 ? 0 : pos - WINDOW + 2;
    for (int l = 0; l < DF_LAYERS; ++l) {
        if (transfer_ring(io, g->draft->keys[l], CONTEXT, DF_KV, draft_first, end) ||
            transfer_ring(io, g->draft->values[l], CONTEXT, DF_KV, draft_first, end)) return -1;
    }
    if (transfer(io, g->draft->features, (size_t)(pos - end) * DF_INPUT * sizeof(float))) return -1;
    salt_sha256_final(&io->hash, digest);
    if (io->reading) {
        unsigned char expected[32], trailing;
        ssize_t extra;
        do { extra = read(io->fd, &trailing, 1); } while (extra < 0 && errno == EINTR);
        io->failed = extra < 0;
        if (extra != 0 || salt_sha256_hex_parse(id, expected) ||
            memcmp(expected, digest, sizeof digest)) return -1;
        /* Import is only admitted into an empty owner. All writes above
         * were invisible until this validation and publication boundary. */
        g->selected = (int)fields[4];
        g->draft->context_end = end;
        g->session.effort = (int)fields[2];
        g->session.turns = (int)fields[1];
        g->position = pos;
    } else {
        for (int i = 0; i < 32; ++i) snprintf(id + i*2, 3, "%02x", (unsigned)digest[i]);
    }
    return 0;
}

enum { SNAP_INVALID = -1, SNAP_IO = -2, SNAP_UNSYNCED = -3, SNAP_CONFLICT = -4 };

static int private_snapshot(int fd, struct stat *st) {
    if (fstat(fd, st)) return SNAP_IO;
    return S_ISREG(st->st_mode) && st->st_uid == geteuid() &&
           !(st->st_mode & 077) && st->st_nlink == 1 ? 0 : SNAP_INVALID;
}

static int existing_snapshot(int dir, const char *id, uint64_t bytes) {
    int fd = openat(dir, id, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return errno == ELOOP ? SNAP_CONFLICT : SNAP_IO;
    struct stat st;
    unsigned char digest[32], expected[32];
    int rc = private_snapshot(fd, &st);
    if (rc == SNAP_INVALID || (!rc && (uint64_t)st.st_size != bytes)) rc = SNAP_CONFLICT;
    if (!rc && salt_sha256_fd(fd, digest)) rc = SNAP_IO;
    if (!rc && (salt_sha256_hex_parse(id, expected) || memcmp(expected, digest, sizeof digest)))
        rc = SNAP_CONFLICT;
    if (close(fd) && !rc) rc = SNAP_IO;
    return rc;
}

static int snapshot(Glimmer *g, int reading, char id[65], uint64_t *bytes) {
    int dir = g->session.dir;
    if (dir < 3 || (reading ? g->session.turns != 0 : g->session.turns == 0)) return SNAP_INVALID;
    char temp[64];
    int fd = -1;
    if (reading) {
        if (strlen(id) != 64 || strspn(id, "0123456789abcdef") != 64) return SNAP_INVALID;
        fd = openat(dir, id, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
        if (fd < 0) return errno == ENOENT || errno == ELOOP ? SNAP_INVALID : SNAP_IO;
    } else {
        /* A killed writer may leave a private temporary name. Never reuse
         * or remove another writer's seat, including after PID reuse. */
        for (unsigned attempt = 0; attempt < 64; ++attempt) {
            snprintf(temp, sizeof temp, ".glimmer-%ld-%u.tmp", (long)getpid(), attempt);
            fd = openat(dir, temp, O_WRONLY | O_NOFOLLOW | O_CREAT | O_EXCL, 0600);
            if (fd >= 0 || errno != EEXIST) break;
        }
        if (fd < 0) return SNAP_IO;
    }
    struct stat st;
    GlTransfer io = {.fd=fd, .reading=reading};
    salt_sha256_init(&io.hash);
    int rc = private_snapshot(fd, &st);
    if (!rc && transfer_state(g, &io, id))
        rc = !reading || io.failed ? SNAP_IO : SNAP_INVALID;
    if (reading) {
        close(fd);
        *bytes = io.bytes;
        return rc;
    }
    if (!rc && fsync(fd)) rc = SNAP_IO;
    if (close(fd)) rc = SNAP_IO;
    /* One atomic no-replace operation. A visible checkpoint never shares
     * its inode with a pending temporary name, even across interruption. */
    if (!rc) {
#ifdef __APPLE__
        int moved = renameatx_np(dir, temp, dir, id, RENAME_EXCL);
#else
        int moved = renameat2(dir, temp, dir, id, RENAME_NOREPLACE);
#endif
        if (!moved) temp[0] = 0;
        else rc = errno == EEXIST ? existing_snapshot(dir, id, io.bytes) : SNAP_IO;
    }
    if (temp[0] && unlinkat(dir, temp, 0)) rc = SNAP_IO;
    if (rc) return rc;
    *bytes = io.bytes;
    return fsync(dir) ? SNAP_UNSYNCED : 0;
}

static int session_control(Glimmer *g, const char *frame) {
    char id[65] = {0};
    uint64_t bytes = 0;
    if (!strcmp(frame, "CLEAR\n")) {
        /* Logical reset. A subsequent first turn has no visible history. */
        g->session.turns = g->session.effort = g->position = g->selected = 0;
        g->draft->context_end = 0;
    } else if (!strcmp(frame, "EXPORT\n") || !strncmp(frame, "IMPORT ", 7)) {
        int reading = !strncmp(frame, "IMPORT ", 7);
        if (reading && strlen(frame) == 72 && frame[71] == '\n') memcpy(id, frame + 7, 64);
        int rc = snapshot(g, reading, id, &bytes);
        if (rc) {
            if (rc == SNAP_UNSYNCED) printf("UNSYNCED checkpoint %s\n", id);
            else if (rc == SNAP_CONFLICT) puts("CONFLICT checkpoint");
            else if (rc == SNAP_IO) puts("ERROR checkpoint");
            else puts("REFUSED checkpoint");
            return fflush(stdout) ? -1 : 1;
        }
    } else if (strcmp(frame, "STATUS\n")) return 0;
    printf("{\"position\":%d,\"turns\":%d,\"effort\":%d,\"pending\":%s,\"close_needed\":%s",
           g->position, g->session.turns, g->session.effort, g->session.turns ? "true" : "false",
           g->session.turns && g->selected != 200008 && g->selected != 200001 ? "true" : "false");
    if (id[0]) printf(",\"id\":\"%s\",\"bytes\":%" PRIu64, id, bytes);
    puts("}");
    return fflush(stdout) ? -1 : 1;
}
