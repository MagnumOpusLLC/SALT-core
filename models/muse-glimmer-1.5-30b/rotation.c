/* Whole-layer rotation over the authenticated MLX component descriptors.
 * Like the Qwen4 dense read plan, only adjacent bytes on the same source
 * and destination may merge. Each bank is live through the last FFN tile. */
#ifdef GL_METAL_ADVISE
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#include <fcntl.h>
#include <limits.h>
#endif
#ifdef GL_CUDA_GRAPH
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <sys/mman.h>
#endif
#include "glimmer.h"
#include "salt/manifest.h"
#include "thread-lifecycle.h"
#include <string.h>

typedef struct { Source src; size_t bytes; Matrix *matrix; int kind; } Part;

static int sorted_parts(Matrix **matrices, int nmat, Part *parts) {
    if (nmat < 1 || nmat > (LAYER_PARTS + 3) / 3) return -1;
    int count = 0;
    for (int i = 0; i < nmat; i++) {
        Matrix *m = matrices[i];
        if (m->rows <= 0 || m->cols <= 0 || m->cols % GL_GROUP ||
            (size_t)m->rows > SIZE_MAX / (size_t)m->cols) return -1;
        size_t n = (size_t)m->rows * m->cols;
        Source source[] = {m->values, m->scales, m->biases};
        int components = 3;
#ifdef GL_INT4
        if (m->rows == DF_COEF && m->cols == H) components = 1;
#endif
        for (int k = 0; k < components; k++) {
            Source s = source[k];
            size_t bytes = components == 1 ? 2*n : k ? GL_META(n) : n / 2;
            if (s.fd < 0 || s.offset > INT64_MAX - bytes || count >= LAYER_PARTS + 3) return -1;
            int j = count++;
            while (j && (parts[j - 1].src.fd > s.fd ||
                         (parts[j - 1].src.fd == s.fd && parts[j - 1].src.offset > s.offset))) {
                parts[j] = parts[j - 1];
                j--;
            }
            parts[j] = (Part){s, bytes, m, k};
        }
    }
    return count;
}

#ifdef GL_METAL_FILE_KEEP
/* Map only exact adjacent components, never bridge an unrelated matrix or
 * a shard boundary. Each component retains its original file offset. */
static int file_matrices(Glimmer *g, Matrix **matrices, GlReadPlan *plan, size_t stride) {
    Part parts[LAYER_PARTS + 3];
    int count = sorted_parts(matrices, 8, parts);
    if (count != LAYER_PARTS) return -1;
    size_t total = 0;
    for (int i = 0; i < count;) {
        Source src = parts[i].src;
        size_t length = parts[i].bytes;
        int end = i + 1;
        while (end < count && parts[end].src.fd == src.fd) {
            if (parts[end].src.offset < src.offset + length) return -1;
            if (parts[end].src.offset != src.offset + length) break;
            length += parts[end++].bytes;
        }
        if (length > stride - total || plan->file_count >= GL_FILE_RUNS) return -1;
        GlFileRun *run = plan->file + plan->file_count;
        if (gl_file_view(g, run, src, length)) return -1;
        plan->file_count++;
        g->rotation.file_count++;
        g->rotation.file_bytes += run->length;
        for (int j = i; j < end; j++) {
            Part p = parts[j];
            Matrix *m = p.matrix;
            const unsigned char *address = (const unsigned char *)run->address +
                src.offset % GL_FILE_PAGE + (p.src.offset - src.offset);
            if ((uintptr_t)address % (p.kind ? 2u : 4u)) return -1;
            m->file[p.kind] = run;
            if (!p.kind) m->v = (const uint32_t *)address;
            else if (p.kind == 1) m->s = (const uint16_t *)address;
            else m->b = (const uint16_t *)address;
        }
        total += length;
        i = end;
    }
    if (total != stride) return -1;
    g->rotation.fixed_bytes += total;
    return 0;
}
#endif

static int plan_matrices(Matrix **matrices, int nmat, GlReadPlan *plan,
                         unsigned char *base, size_t stride, int width) {
    Part parts[LAYER_PARTS + 3];
    int count = sorted_parts(matrices, nmat, parts);
    if (count < 0) return -1;
#ifdef GL_METAL_BLOCK_IO
    if (plan->stream_fd) {
        /* Match the source block residue of the packed plane. The original
         * metadata run and any cross-shard bytes keep their exact sizes. */
        size_t before = 0;
        for (int i = 0; i < count; i++) {
            if (parts[i].src.fd == plan->stream_fd && !parts[i].kind) {
                size_t delta = (parts[i].src.offset - (uintptr_t)base - before) % GL_IO_BLOCK;
                if (delta % 4) return -1;
                base += delta;
                break;
            }
            before += parts[i].bytes;
        }
    }
#endif
    size_t at = 0;
    int used = 0, w = 0;
    for (int i = 0; i < count; i++) {
        Part p = parts[i];
        if (p.bytes > stride - at || at % (p.kind ? 2u : 4u) ||
            (i && parts[i - 1].src.fd == p.src.fd &&
             parts[i - 1].src.offset + parts[i - 1].bytes > p.src.offset)) return -1;
        if (!p.kind) p.matrix->v = (const uint32_t *)(base + at);
        else if (p.kind == 1) p.matrix->s = (const uint16_t *)(base + at);
        else p.matrix->b = (const uint16_t *)(base + at);
        while (p.bytes) {
            if (w >= width) return -1;
            size_t end = stride * (w + 1) / width;
            size_t bytes = p.bytes < end - at ? p.bytes : end - at;
            GlSlice *prev = used > plan->first[w] ? &plan->slices[used - 1] : NULL;
            if (prev && prev->src.fd == p.src.fd && prev->src.offset + prev->bytes == p.src.offset &&
                prev->dst + prev->bytes == base + at) {
                prev->bytes += bytes;
            } else {
                if (used >= (int)(sizeof plan->slices / sizeof *plan->slices)) return -1;
                plan->slices[used++] = (GlSlice){p.src, bytes, base + at};
            }
            p.src.offset += bytes;
            at += bytes;
            p.bytes -= bytes;
            if (at == end) plan->first[++w] = used;
        }
    }
    return at == stride && w == width ? 0 : -1;
}

#ifdef GL_DRAFT_WALK
#ifdef GL_METAL_SHARED_HINTS
/* Materialize the exact intersections once. Advice and target delivery
 * walk identical spans; PREFILL and assistant keep their original slices. */
static int compile_cuts(GlReadPlan *p, int width) {
    int n = 0;
    for (int i = 0; i < READ_PARTITIONS; i++) {
        p->cut_first[i] = n;
        size_t left = p->partition[i].bytes, skip = p->partition[i].skip;
        for (int j = p->partition[i].slice; left; j++) {
            if (j >= p->first[width] || skip >= p->slices[j].bytes || skip > UINT32_MAX ||
                n >= (int)(sizeof p->cuts / sizeof p->cuts[0])) return -1;
            size_t bytes = p->slices[j].bytes - skip;
            if (bytes > left) bytes = left;
            if (bytes > INT_MAX) return -1;
            p->cuts[n].slice = j;
            p->cuts[n].skip = (uint32_t)skip;
            p->cuts[n++].bytes = (uint32_t)bytes;
            left -= bytes;
            skip = 0;
        }
    }
    p->cut_first[READ_PARTITIONS] = n;
    return 0;
}
#endif

/* Split the existing coalesced slices without changing their destinations. */
static int partition(GlReadPlan *p, size_t stride, int width, int active) {
    size_t at = 0;
    int j = 0;
    if (active < 1 || active > READ_PARTITIONS || stride < (size_t)active) return -1;
    for (int i = 0; i < active; i++) {
        size_t start = stride * i / active;
        while (j < p->first[width] && at + p->slices[j].bytes <= start)
            at += p->slices[j++].bytes;
        if (j >= p->first[width] || at > start) return -1;
        p->partition[i].slice = j;
        p->partition[i].skip = start - at;
        p->partition[i].bytes = stride * (i + 1) / active - start;
    }
    return 0;
}

#ifdef GL_METAL_PROJECTION_READY
/* File order interleaves FFN and attention metadata. A partition touching
 * even one byte of Q/K/V/gate/O (including scales and offsets) is required.
 * Keep the existing destination layout and stable order within each set. */
static int projection_plan(GlReadPlan *p, Matrix *const *m, const unsigned char *base,
                           size_t stride, int width) {
    if (READ_PARTITIONS > 32 || width > 32) return -1;
    for (int phase = 0; phase < 2; phase++) {
        int count = phase ? READ_PARTITIONS : width;
        uint32_t mask = 0;
        for (int k = 0; k < 5; k++) {
            size_t n = (size_t)m[k]->rows * m[k]->cols;
            const void *addr[] = {m[k]->v, m[k]->s, m[k]->b};
            for (int c = 0; c < 3; c++) {
                size_t start = (uintptr_t)addr[c] - (uintptr_t)base;
                size_t size = c ? GL_META(n) : n / 2;
                if (start >= stride || size > stride - start) return -1;
                for (int j = 0; j < count; j++)
                    if (start < stride * (j+1) / count && stride * j / count < start + size)
                        mask |= UINT32_C(1) << j;
            }
        }
        if (!mask) return -1;
        p->attention_mask[phase] = mask;
    }
    int at = 0;
    for (int needed = 1; needed >= 0; needed--)
        for (int j = 0; j < READ_PARTITIONS; j++)
            if ((int)((p->attention_mask[1] >> j) & 1u) == needed)
                p->issue_order[at++] = (uint8_t)j;
    return 0;
}
#endif

/* Stream the suffix in the retired target banks. An optional immutable
 * prefix and FC live past the head in the same startup allocation. */
static int read_fc(GlDraft *d, unsigned char *p) {
    size_t count = (size_t)H * DF_INPUT;
    return gl_read(d->fc.values, 0, p, count/2) ||
           gl_read(d->fc.scales, 0, p+count/2, GL_META(count)) ||
           gl_read(d->fc.biases, 0, p+count/2+GL_META(count), GL_META(count)) ? -1 : 0;
}
int gl_draft_rotation_init(Glimmer *g) {
    GlDraft *d = g->draft;
    const size_t fc = GL_PACKED((size_t)H * DF_INPUT);
    if (!g->assisted || !g->rotation.initialized ||
        2 * DF_LAYER_BYTES + fc > ROLLING_BYTES) return -1;
    unsigned char *fc_base = g->bank + 2 * DF_LAYER_BYTES;
#ifdef GL_METAL_DRAFT_KEEP
    if (!g->retained_head || g->bank_bytes != GL_BANK_BYTES(1)) return -1;
    uint64_t begin = salt_manifest_now_ns();
    fc_base = g->bank + WEIGHT_BYTES + GL_DRAFT_PREFIX * DF_LAYER_BYTES;
    if (read_fc(d, fc_base)) return -1;
#endif
    for (int i = 0; i < DF_LAYERS; i++) {
        GlDraftLayer *l = d->layer + i;
        Matrix *m[] = {l->conv, l->conv + 1, &l->q, &l->k, &l->v,
                       &l->o, &l->gate, &l->up, &l->down};
#ifdef GL_METAL_DRAFT_KEEP
        if (i < GL_DRAFT_PREFIX) {
            GlReadPlan *p = d->plan + i;
            unsigned char *dst = g->bank + WEIGHT_BYTES + i * DF_LAYER_BYTES;
            if (plan_matrices(m, 9, p, dst, DF_LAYER_BYTES, g->rotation.width)) return -1;
            for (int j = 0; j < p->first[g->rotation.width]; j++) {
                GlSlice *s = p->slices+j;
                if (gl_read(s->src, 0, s->dst, s->bytes)) return -1;
            }
            if (gl_memory(g, NULL)) return -1;
            continue;
        }
#endif
        unsigned char *dst = g->bank + ((i-GL_DRAFT_PREFIX) & 1) * DF_LAYER_BYTES;
        if (plan_matrices(m, 9, d->plan + i, dst,
                          DF_LAYER_BYTES, g->rotation.width) ||
            partition(d->plan + i, DF_LAYER_BYTES, g->rotation.width,
                      g->rotation.draft_width)) return -1;
    }
#ifdef GL_METAL_DRAFT_KEEP
    g->rotation.draft_load_ns = salt_manifest_now_ns() - begin;
#endif
    d->fc.v = (const uint32_t *)fc_base;
    d->fc.s = (const uint16_t *)(d->fc.v + (size_t)H * DF_INPUT / 8);
    d->fc.b = d->fc.s + (size_t)H * DF_INPUT / GL_GROUP;
    /* No streaming view (not even a one-past-end pointer) for a fixed assistant. */
    g->rotation.draft_plan = GL_DRAFT_STREAM ? d->plan + GL_DRAFT_PREFIX : NULL;
    return 0;
}

int gl_draft_rotation_begin(Glimmer *g) {
    if (gl_rotation_begin(&g->rotation, 2)) return -1;
#ifndef GL_METAL_DRAFT_KEEP
    if (read_fc(g->draft, g->bank + 2 * DF_LAYER_BYTES)) return -1;
    g->draft->stats.weight_bytes += GL_PACKED((size_t)H * DF_INPUT);
#endif
    return 0;
}
#define DRAFT(r) ((r)->phase == 2)
#define PHASE_MAX 2
#else
#define DRAFT(r) 0
#define PHASE_MAX 1
#endif

/* next is the streamed layer ordinal, never the bank slot. LAYERS is the
 * completed-walk sentinel for both target and draft. */
static int parts(const GlRotation *r) {
    return DRAFT(r) ? 1 : r->target_parts;
}

static int next_range(const GlRotation *r) {
    return r->next * parts(r) + r->part;
}

static int bank_count(const GlRotation *r) {
    return DRAFT(r) ? 2 : BANKS * parts(r);
}

static int range_count(const GlRotation *r) {
    return DRAFT(r) ? GL_DRAFT_STREAM : GL_TARGET_STREAM * parts(r);
}

#ifdef GL_CUDA_GRAPH
/* Host-page-table option. Keep the existing per-matrix 32-bit CUDA offsets:
 * a matrix's codes and metadata may be in different >4 GB source shards.
 * Reserve a private, inaccessible VA interval per plan, then replace only
 * pages owned by that reservation with read-only runs of the original fds.
 * No model data is copied or faulted in here. */
static int map_plan(GlReadPlan *p, int width, Matrix **m, int count, size_t page) {
    size_t length = 0, at = 0;
    int n = p->first[width];
    for (int pass = 0; pass < 2; pass++) {
        for (int i = 0; i < n;) {
            GlSlice *s = &p->slices[i];
            size_t bytes = s->bytes;
            int j = i + 1;
            while (j < n && p->slices[j].src.fd == s->src.fd &&
                   p->slices[j].src.offset == s->src.offset + bytes &&
                   p->slices[j].dst == s->dst + bytes) {
                bytes += p->slices[j++].bytes;
            }
            size_t skip = s->src.offset % page;
            size_t span = (bytes + skip + page - 1) / page * page;
            if (!pass) {
                if (span > UINT32_MAX - length) return -1;
                length += span;
            } else {
                if (at > length || span > length - at) return -1;
                unsigned char *base = p->mapped + at;
                if (mmap(base, span, PROT_READ, MAP_SHARED | MAP_FIXED,
                         s->src.fd, (off_t)(s->src.offset - skip)) != base) return -1;
                /* Bind by the authenticated component offset. A component
                 * can cross many worker slices, but never a source run. */
                for (int k = 0; k < count; k++) {
                    Matrix *a = m[k];
                    Source src[] = {a->values, a->scales, a->biases};
                    size_t el = (size_t)a->rows * a->cols;
                    for (int q = 0; q < 3; q++) {
                        if (src[q].fd != s->src.fd || src[q].offset < s->src.offset) continue;
                        uint64_t delta = src[q].offset - s->src.offset;
                        if (delta >= bytes) continue;
                        if (el / (q ? GL_GROUP/2 : 2) > bytes - delta) return -1;
                        const unsigned char *ptr = base + skip + delta;
                        if ((uintptr_t)ptr % (q ? 2 : 4)) return -1;
                        if (q == 0) a->v = (const uint32_t *)ptr;
                        if (q == 1) a->s = (const uint16_t *)ptr;
                        if (q == 2) a->b = (const uint16_t *)ptr;
                    }
                }
                uint64_t origin = s->src.offset;
                for (int k = i; k < j; k++)
                    p->slices[k].dst = base + skip + (p->slices[k].src.offset - origin);
                at += span;
            }
            i = j;
        }
        if (!pass) {
            void *va = mmap(NULL, length, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (va == MAP_FAILED) return -1;
            p->mapped = va;
            p->map_bytes = length;
            p->page = page;
        }
    }
    if (at != length || madvise(p->mapped, length, MADV_RANDOM)) return -1;
    for (int k = 0; k < count; k++) {
        Matrix *a = m[k];
        if ((uintptr_t)a->v - (uintptr_t)p->mapped >= length ||
            (uintptr_t)a->s - (uintptr_t)p->mapped >= length ||
            (uintptr_t)a->b - (uintptr_t)p->mapped >= length) return -1;
        a->view = p;
    }
    return 0;
}

int gl_map_target(Glimmer *g, size_t page, size_t *planned) {
    GlRotation *r = &g->rotation;
    if (r->target_parts != 1 || !page || page > 65536 || !r->initialized ||
        r->generation || !gl_graph_pageable()) return -1;
    size_t live = 0;
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = &g->layers[i];
        Matrix *m[] = {&l->q, &l->k, &l->v, &l->gate, &l->o, &l->up_gate, &l->up, &l->down};
        if (map_plan(&r->plan[i], r->width, m, 8, page)) return -1;
        if (i >= BANKS) live -= r->plan[i-BANKS].map_bytes;
        live += r->plan[i].map_bytes;
        if (live > r->map_window) r->map_window = live;
    }
    if (*planned >= g->limit || r->map_window >= g->limit - *planned) return -1;
    *planned += r->map_window;
    return 0;
}

void gl_unmap_target(GlRotation *r) {
    for (int i = 0; i < LAYERS; i++) {
        GlReadPlan *p = &r->plan[i];
        if (p->mapped) munmap(p->mapped, p->map_bytes);
        p->mapped = NULL;
    }
}
#endif

static int deliver(const GlReadPlan *p, const GlSlice *s, size_t skip, size_t n) {
#ifdef GL_CUDA_GRAPH
    if (p->mapped) {
        unsigned char *ptr = s->dst + skip;
        size_t lead = (uintptr_t)ptr % p->page;
        return madvise(ptr - lead, n + lead, MADV_POPULATE_READ);
    }
#else
    (void)p;
#endif
#ifdef GL_METAL_BLOCK_IO
    if (p->stream_fd && p->stream_fd == s->src.fd && n >= 2 * GL_IO_BLOCK) {
        size_t prefix = (0u - (s->src.offset + skip)) % GL_IO_BLOCK;
        if (!((uintptr_t)(s->dst+skip+prefix) % GL_IO_BLOCK)) {
            /* No over-read, no bounce buffer. The two boundary fragments
             * belong to this reader, just like the aligned interior. */
            size_t bulk = (n-prefix) / GL_IO_BLOCK * GL_IO_BLOCK;
            if (prefix && gl_read(s->src, skip, s->dst+skip, prefix)) return -1;
            skip += prefix;
            if (gl_read(s->src, skip, s->dst+skip, bulk)) return -1;
            skip += bulk;
            n -= prefix+bulk;
        }
    }
#endif
    return gl_read(s->src, skip, s->dst + skip, n);
}

#ifdef GL_METAL_ADVISE
/* A hint only reads immutable source descriptors, never a bank or its ticks. */
static uint64_t advise_partition(const GlReadPlan *ahead, int width, int id) {
    uint64_t accepted = 0;
#ifdef GL_METAL_SHARED_HINTS
    (void)width;
    for (int j = ahead->cut_first[id]; j < ahead->cut_first[id+1]; j++) {
        const GlSlice *s = &ahead->slices[ahead->cuts[j].slice];
        struct radvisory hint = {.ra_offset = (off_t)(s->src.offset + ahead->cuts[j].skip),
                                 .ra_count = (int)ahead->cuts[j].bytes};
        if (!fcntl(s->src.fd, F_RDADVISE, &hint)) accepted += ahead->cuts[j].bytes;
    }
#else
    size_t remain=ahead->partition[id].bytes, skip=ahead->partition[id].skip;
#ifdef GL_METAL_ADVISE_STRIPE
    /* Spread the unhinted bytes across readers instead of putting
     * the entire streaming burden on consecutive layers. */
    remain = remain * 3 / 4;
#endif
    for (int j=ahead->partition[id].slice; remain && j<ahead->first[width]; ++j) {
        const GlSlice *a=ahead->slices+j;
        size_t n=a->bytes-skip<remain ? a->bytes-skip : remain;
        if (n && n<=INT_MAX) {
            struct radvisory hint={.ra_offset=(off_t)(a->src.offset+skip), .ra_count=(int)n};
            if (fcntl(a->src.fd, F_RDADVISE, &hint)==0) accepted+=n;
        }
        remain-=n;
        skip=0;
    }
#endif
    return accepted;
}
#endif

/* Physical reader count is independent of the number of writes needed
 * to make a layer visible. Only the Metal target can use shared claims. */
static int writes_per_range(const GlRotation *r) {
#ifdef GL_METAL_CLAIM
    if (r->phase == 1) return READ_PARTITIONS;
#endif
    return r->active;
}
#ifdef GL_METAL_RUNWAY
/* Under the rotation lock. The three-bank control reserves a reader per
 * bank; spread5 gives every reader the next partition in stream order.
 * Advice never touches a destination or authorizes publication. */
static int claim_bank(GlRotation *r, int id, int *range, int *job) {
    const uint64_t generation = r->generation;
#ifdef GL_METAL_SPREAD5
    (void)id;
    const int writes = writes_per_range(r);
    const int total = GL_TARGET_STREAM * writes;
#else
    const int total = GL_TARGET_STREAM * READ_PARTITIONS;
#endif
#ifdef GL_METAL_SHARED_HINTS
    int prepared = 0;
#endif
    while (generation == r->generation && !r->failed && !r->stopping && r->claim < total) {
#ifdef GL_METAL_SPREAD5
        int next = r->claim / writes;
        int available = next < r->next + BANKS;
        /* The earliest eligible bank gets its first claim immediately.
         * Never starve source preparation behind a deep rolling window:
         * two of W8 can advise concurrently, then offer delivery again. */
        if (r->phase == 1 && !prepared && r->hint_active < 2 &&
            (!available || r->claim % writes) && r->hint_cursor < total) {
            if (r->hint_cursor < r->claim) r->hint_cursor = r->claim;
#elif defined(GL_METAL_SHARED_HINTS)
        /* Start every newly released bank first. A bank reader can help
         * with advice only while its own bank is still filling, never
         * while waiting to restart it. Leave the rest of W8 delivering. */
        int refill = 0;
        for (int i = r->next; i < r->next + BANKS && i < GL_TARGET_STREAM; i++)
            if (!r->bank[i % BANKS].issued) refill = 1;
        if (!prepared && !refill && r->hint_active < 2 && r->hint_cursor < total &&
            (id >= BANKS || r->bank[id].issued < READ_PARTITIONS / 2)) {
#else
        if (id == BANKS && r->hint_cursor < total) {
#endif
            int source = r->hint_cursor / READ_PARTITIONS;
            int part = r->hint_cursor % READ_PARTITIONS;
            if (source < r->next + 2 * BANKS) {
                r->hint_cursor++;
                if (source < r->next || (source < r->next + BANKS &&
                    part < r->bank[source % BANKS].issued)) continue;
                const GlReadPlan *p = &r->plan[source];
#ifdef GL_METAL_PROJECTION_READY
                part = p->issue_order[part];
#endif
                r->hint_active++;
                pthread_mutex_unlock(&r->mutex);
                uint64_t bytes = advise_partition(p, r->width, part);
                pthread_mutex_lock(&r->mutex);
                r->traffic[1].advised += bytes;
                r->traffic[1].hints++;
                if (source >= r->next + BANKS) r->traffic[1].early_hints++;
                r->hint_active--;
#ifdef GL_METAL_SHARED_HINTS
                prepared = 1; /* offer this reader back to delivery after one hint */
#endif
                if (!r->hint_active && r->claim == total) pthread_cond_broadcast(&r->changed);
                continue;
            }
        }
#ifdef GL_METAL_SPREAD5
        /* All slices of the earliest layer are claimed before the next.
         * No layer join: the last slices may still be in flight. */
        if (available) {
            *range = next;
            *job = r->claim++ % writes;
            r->bank[next % BANKS].issued++;
            if (r->phase == 1 && next >= BANKS && !*job) r->traffic[1].retired_starts++;
            return 1;
        }
        if (!r->phase && r->metal_owner && next > r->refill) {
            r->refill = next;
            pthread_cond_broadcast(&r->changed);
        }
#else
        for (int i = r->next; i < r->next + BANKS && i < GL_TARGET_STREAM; i++) {
            if (id < BANKS && id != i % BANKS) continue;
#ifdef GL_METAL_SHARED_HINTS
            if (id >= BANKS && refill && r->bank[i % BANKS].issued) continue;
#endif
            GlBank *bank = &r->bank[i % BANKS];
            if (bank->issued == READ_PARTITIONS) continue;
            *range = i;
            *job = bank->issued++;
            if (i >= BANKS && !*job) r->traffic[1].retired_starts++;
#ifdef GL_METAL_PROJECTION_READY
            *job = r->plan[i].issue_order[*job];
#endif
            r->claim++;
            return 1;
        }
#endif
#ifdef GL_METAL_SHARED_HINTS
        if (prepared) { prepared = 0; continue; }
#endif
        pthread_cond_wait(&r->changed, &r->mutex);
    }
    return 0;
}
#endif

static void walk(GlRotation *r, int id) {
#ifdef GL_METAL_ADVISE_AFTER_SLICE
    uint64_t advised = 0;
#endif
    int first = id * r->width / r->active;
    int end = (id + 1) * r->width / r->active;
    int job = id;
    const int writes = writes_per_range(r);
    for (int layer = 0; ; ) {
#ifdef GL_METAL_SPREAD5
        if (!claim_bank(r, id, &layer, &job)) return;
        if (!r->phase) {
            first = job;
            end = job + 1;
        }
#elif defined(GL_METAL_CLAIM)
        if (r->phase == 1) {
#ifdef GL_METAL_RUNWAY
            if (!claim_bank(r, id, &layer, &job)) return;
#else
            /* A reader cannot skip an unclaimed earlier destination. Waiters
             * recheck the cursor AND generation after every wake. No bank is
             * addressed until its prior Metal consumer has completed. */
            const uint64_t generation = r->generation;
            while (!r->failed && !r->stopping && generation == r->generation &&
                   r->claim < GL_TARGET_STREAM * writes && r->claim / writes >= r->next + BANKS)
                pthread_cond_wait(&r->changed, &r->mutex);
            if (r->failed || r->stopping || generation != r->generation ||
                r->claim == GL_TARGET_STREAM * writes) return;
            layer = r->claim / writes;
            job = r->claim++ % writes;
#endif
        } else
#endif
        if (layer >= range_count(r)) return;
        while (!r->stopping && !r->failed && layer >= next_range(r) + bank_count(r)) {
#ifdef GL_METAL_WAIT_REUSE
            if (r->metal_owner && layer > r->refill) {
                r->refill = layer;
                pthread_cond_broadcast(&r->changed);
            }
#endif
            pthread_cond_wait(&r->changed, &r->mutex);
        }
        if (r->stopping || r->failed) return;
        GlBank *b = &r->bank[layer % bank_count(r)];
        GlReadTick *tick = &b->ticks[job];
        const GlReadPlan *p = &r->plan[layer];
#ifdef GL_DRAFT_WALK
        if (DRAFT(r)) p = &r->draft_plan[layer];
#endif
        pthread_mutex_unlock(&r->mutex);
        tick->bytes = 0;
        tick->begin = salt_manifest_now_ns();
        int rc = 0;
#ifdef GL_METAL_RUNWAY
        tick->advised = 0; /* source preparation is independent of delivery */
#elif defined(GL_METAL_CLAIM_AHEAD)
        /* Filter the future source, not the current destination. The last
         * wave of the demand prefix can advise the first hinted range. */
        tick->advised = 0;
        if (r->phase == 1) {
            int ahead = layer * writes + job + r->active;
            if (ahead >= GL_METAL_ADVICE_FIRST_STREAM * writes && ahead < GL_TARGET_STREAM * writes)
                tick->advised = advise_partition(&r->plan[ahead / writes], r->width, ahead % writes);
        }
#elif defined(GL_METAL_CLAIM)
        /* Advise only the claimed bytes, not a later layer on a private walk. */
        tick->advised = r->phase == 1 && layer ? advise_partition(p, r->width, job) : 0;
#elif defined(GL_METAL_ADVISE_AFTER_SLICE)
        tick->advised = advised;
#elif defined(GL_METAL_ADVISE)
        tick->advised = 0;
        if (r->phase == 1 && layer + 1 < LAYERS
#ifdef GL_METAL_ADVISE_FROM
            && layer + 1 >= GL_METAL_ADVISE_FROM
#endif
        ) tick->advised = advise_partition(p + 1, r->width, id);
#endif
#ifdef GL_DRAFT_WALK
#ifdef GL_METAL_SHARED_HINTS
        if (r->phase == 1) {
            for (int j = p->cut_first[job]; j < p->cut_first[job+1]; j++) {
                const GlSlice *s = &p->slices[p->cuts[j].slice];
                if (deliver(p, s, p->cuts[j].skip, p->cuts[j].bytes)) { rc = -1; break; }
                tick->bytes += p->cuts[j].bytes;
            }
        } else
#endif
        if (r->phase) {
            size_t left = p->partition[job].bytes, skip = p->partition[job].skip;
            int j = p->partition[job].slice;
            while (left) {
                if (j >= p->first[r->width]) { rc = -1; break; }
                const GlSlice *s = p->slices + j++;
                size_t n = s->bytes - skip;
                if (n > left) n = left;
                if (deliver(p, s, skip, n)) { rc = -1; break; }
                tick->bytes += n;
                left -= n;
                skip = 0;
            }
        } else
#endif
        for (int i = p->first[first]; i < p->first[end]; i++) {
            const GlSlice *s = p->slices + i;
            if (deliver(p, s, 0, s->bytes)) { rc = -1; break; }
            tick->bytes += s->bytes;
        }
        tick->end = salt_manifest_now_ns();
        pthread_mutex_lock(&r->mutex);
        if (rc || b->owner != -1) r->failed = 1;
#ifdef GL_METAL_PROJECTION_READY
        uint32_t bit = UINT32_C(1) << job;
        if (b->landed & bit) r->failed = 1;
        if (!r->failed && !r->stopping) b->landed |= bit;
#endif
        if (!r->failed && !r->stopping && ++b->copied == writes) {
            b->owner = layer;
            /* A younger bank can finish first. The existing owner field
             * holds it until every preceding bank has published in order. */
            while (r->published < range_count(r) &&
                   r->bank[r->published % bank_count(r)].owner == r->published) {
#ifdef GL_METAL_READER_READY
                if (r->metal_owner && gl_metal_loaded(r->metal_owner, r->published)) {
                    r->failed = 1;
                    break;
                }
#endif
                r->published++;
            }
            pthread_cond_broadcast(&r->changed);
        }
#ifdef GL_METAL_PROJECTION_READY
        /* The READY timeline cannot pass an older incomplete FFN. Recheck
         * its successor when the full-prefix loop above advances. Never
         * consider a still-held previous generation of this physical bank. */
        if (!r->failed && !r->stopping && r->published < GL_TARGET_STREAM &&
            r->published < r->next + BANKS) {
            GlBank *head = &r->bank[r->published % BANKS];
            uint32_t mask = r->plan[r->published].attention_mask[r->phase];
            if (!head->attention_sent && (head->landed & mask) == mask) {
                head->attention_sent = 1;
                if (r->metal_owner) gl_metal_attention_loaded(r->metal_owner, r->published);
            }
        }
#endif
        if (r->failed || r->stopping) {
            pthread_cond_broadcast(&r->changed);
            return;
        }
#ifdef GL_METAL_ADVISE_AFTER_SLICE
        /* Account this slice (and publish READY if last) before advising
         * the next one. The controller can now recycle b, so carry the
         * count locally into the next tick. The final slice has no hint. */
        if (r->phase == 1 && layer + 1 < LAYERS) {
            pthread_mutex_unlock(&r->mutex);
            advised = advise_partition(p + 1, r->width, id);
            pthread_mutex_lock(&r->mutex);
        }
#endif
        layer++;
    }
}

static void *read_layers(void *arg) {
    GlReader *worker = arg;
    GlRotation *r = worker->rotation;
    uint64_t seen = 0;
    pthread_mutex_lock(&r->mutex);
    while (!r->stopping && !r->failed) {
        while (!r->stopping && !r->failed && seen == r->generation)
            pthread_cond_wait(&r->changed, &r->mutex);
        if (r->stopping || r->failed) break;
        seen = r->generation;
        if (worker->id < r->active) walk(r, worker->id);
    }
    pthread_mutex_unlock(&r->mutex);
    return NULL;
}

void gl_rotation_close(GlRotation *r) {
    if (!r->initialized) return;
    pthread_mutex_lock(&r->mutex);
    r->stopping = 1;
    pthread_cond_broadcast(&r->changed);
    pthread_mutex_unlock(&r->mutex);
    for (int i = 0; i < r->started; i++)
        (void)salt_join_one_or_exit(r->reader[i].thread, pthread_join, "glimmer-rotation", i);
    pthread_cond_destroy(&r->changed);
    pthread_mutex_destroy(&r->mutex);
    r->initialized = 0;
}

int gl_rotation_init(Glimmer *g, size_t stride) {
    GlRotation *r = &g->rotation;
    if (r->initialized || !g->bank || !stride || stride > g->bank_bytes / BANKS ||
        stride % 4 || g->workers < 1 || g->workers > MAX_WORKERS) return -1;
#ifdef GL_METAL_TARGET_KEEP
#ifndef GL_METAL_FILE_KEEP
    if (stride > g->bank_bytes / (BANKS + GL_KEEP_COUNT)) return -1;
#endif
    if (stride == LAYER_BYTES && g->bank_bytes != GL_BANK_BYTES(g->assisted)) return -1;
#endif
    memset(r, 0, sizeof *r);
    r->width = g->workers < READERS ? g->workers : READERS;
#ifdef GL_METAL_WALK
    r->draft_width = r->width < DECODE_READERS ? r->width : DECODE_READERS;
#ifdef GL_METAL_TARGET_READERS
    r->target_width = r->width < GL_METAL_TARGET_READERS ? r->width : GL_METAL_TARGET_READERS;
#else
    r->target_width = r->draft_width;
#endif
#elif defined(GL_CUDA_GRAPH)
    int normal = r->width < DECODE_READERS ? r->width : DECODE_READERS;
    r->target_width = g->cuda.target_readers ? g->cuda.target_readers : normal;
    r->draft_width = g->cuda.draft_readers ? g->cuda.draft_readers : normal;
    if (r->target_width < 1 || r->target_width > r->width ||
        r->draft_width < 1 || r->draft_width > r->width) return -1;
#endif
#ifdef GL_METAL_RUNWAY
    if (r->target_width <= BANKS) return -1;
#endif
    r->target_parts = 1;
#ifdef GL_CUDA_GRAPH
    if (g->cuda.split) r->target_parts = 2;
#endif
    r->held = -1;
    for (int i = 0; i < BANKS * RANGE_CAP; i++) r->bank[i].owner = -1;
    r->next = LAYERS;
#ifdef GL_METAL_TARGET_KEEP
    size_t fixed_index = 0;
#endif
    for (int i = 0; i < LAYERS; i++) {
        Layer *l = g->layers + i;
        Matrix *m[] = {&l->q, &l->k, &l->v, &l->gate, &l->o, &l->up_gate, &l->up, &l->down};
        int range = gl_target_range(i);
#ifdef GL_METAL_TARGET_KEEP
        if (range < 0) {
            /* Same arena, beyond the head and any retained assistant. Keep
             * file-order components in place, including separate metadata. */
            uint64_t begin = salt_manifest_now_ns();
            size_t index = fixed_index++;
            if (index >= GL_KEEP_COUNT || gl_fixed_layer((int)index) != i) return -1;
            GlReadPlan *p = &r->plan[GL_TARGET_STREAM + index];
#ifdef GL_METAL_FILE_KEEP
            if (file_matrices(g, m, p, stride)) return -1;
            l->fixed_plan = p;
#else
            unsigned char *dst = g->bank + g->bank_bytes - (GL_KEEP_COUNT - index) * stride;
            if (plan_matrices(m, 8, p, dst, stride, r->width)) return -1;
            for (int j = 0; j < p->first[r->width]; j++) {
                const GlSlice *slice = p->slices + j;
                if (gl_read(slice->src, 0, slice->dst, slice->bytes)) return -1;
                r->fixed_bytes += slice->bytes;
            }
#endif
            if (gl_memory(g, NULL)) return -1;
            r->fixed_load_ns += salt_manifest_now_ns() - begin;
            continue;
        }
#endif
        size_t at = 0;
        for (int part = 0; part < r->target_parts; part++) {
            int start = part ? 5 : 0;
            int end = r->target_parts == 2 && !part ? 5 : 8;
            size_t bytes = stride - at;
            if (end == 5) {
                bytes = 0;
                for (int k = 0; k < 5; k++) {
                    if (m[k]->rows <= 0 || m[k]->cols <= 0 || m[k]->cols % GL_GROUP) return -1;
                    size_t size = GL_PACKED((size_t)m[k]->rows * m[k]->cols);
                    if (size > stride - bytes) return -1;
                    bytes += size;
                }
            }
            GlReadPlan *p = &r->plan[range * r->target_parts + part];
            unsigned char *dst = g->bank + (range % BANKS) * stride + at;
#ifdef GL_METAL_BLOCK_IO
            if (g->stream_fd) {
                if (stride != LAYER_BYTES || g->bank_bytes < WEIGHT_BYTES) return -1;
                p->stream_fd = g->stream_fd;
                dst += (i % BANKS) * GL_IO_BLOCK;
            }
#endif
            if (bytes < (size_t)r->width || plan_matrices(m + start, end - start,
                    p, dst, bytes, r->width)) return -1;
#ifdef GL_DRAFT_WALK
#ifdef GL_METAL_CLAIM
            if (partition(p, bytes, r->width, READ_PARTITIONS)) return -1;
#ifdef GL_METAL_SHARED_HINTS
            if (compile_cuts(p, r->width)) return -1;
#ifdef GL_METAL_PROJECTION_READY
            if (projection_plan(p, m, dst, bytes, r->width)) return -1;
#endif
#endif
#else
            if (partition(p, bytes, r->width, r->target_width)) return -1;
#endif
#endif
            at += bytes;
        }
    }
    if (pthread_mutex_init(&r->mutex, NULL)) return -1;
    if (pthread_cond_init(&r->changed, NULL)) {
        pthread_mutex_destroy(&r->mutex);
        return -1;
    }
    r->initialized = 1;
    for (int i = 0; i < r->width; i++) {
        GlReader *worker = r->reader + i;
        worker->rotation = r;
        worker->id = i;
        if (pthread_create(&worker->thread, NULL, read_layers, worker)) {
            gl_rotation_close(r);
            return -1;
        }
        r->started++;
    }
    return 0;
}

int gl_rotation_begin(GlRotation *r, int decoding) {
    if (!r->initialized || (unsigned)decoding > PHASE_MAX) return -1;
#ifdef GL_DRAFT_WALK
    if (decoding == 2 && !r->draft_plan) return -1;
#endif
    pthread_mutex_lock(&r->mutex);
    int rc = r->failed || r->stopping || r->next != LAYERS || r->part || r->held != -1 ||
             r->generation == UINT64_MAX;
    if (!rc) {
#ifdef GL_DRAFT_WALK
        r->active = decoding == 2 ? r->draft_width : decoding ? r->target_width : r->width;
#else
        r->active = decoding && r->width > DECODE_READERS ? DECODE_READERS : r->width;
#endif
        r->phase = decoding;
#ifdef GL_METAL_CLAIM
        r->claim = 0;
#ifdef GL_METAL_RUNWAY
        r->hint_cursor = READ_PARTITIONS; /* first range directly demanded */
#endif
#endif
#ifdef GL_METAL_WAIT_REUSE
        r->refill = -1;
        if (!decoding) memset(r->refill_ns, 0, sizeof r->refill_ns);
#endif
        r->part = r->next = r->published = 0;
        r->generation++;
        pthread_cond_broadcast(&r->changed);
    }
    pthread_mutex_unlock(&r->mutex);
    return rc ? -1 : 0;
}

int gl_rotation_enter(GlRotation *r, int layer, int decoding) {
    if (!r->initialized || layer < 0 || layer >= range_count(r) || (unsigned)decoding > PHASE_MAX) return -1;
    uint64_t start = salt_manifest_now_ns();
    pthread_mutex_lock(&r->mutex);
    GlBank *b = &r->bank[layer % bank_count(r)];
    int rc = r->held != -1 || next_range(r) != layer || r->phase != decoding;
    while (!rc && !r->failed && !r->stopping && r->published <= layer)
        pthread_cond_wait(&r->changed, &r->mutex);
    if (!rc && !r->failed && !r->stopping && b->owner == layer && b->copied == writes_per_range(r)) {
        GlTraffic *t;
#ifdef GL_DRAFT_WALK
        if (DRAFT(r)) t = &r->draft_traffic;
        else
#endif
            t = &r->traffic[decoding];
        uint64_t wait = salt_manifest_now_ns() - start;
        t->wait_ns += wait;
        if (!layer) t->first_wait_ns += wait;
        uint64_t earliest = UINT64_MAX, latest = 0;
        int overlap = 0;
        for (int w = 0; w < writes_per_range(r); w++) {
            const GlReadTick *tick = &b->ticks[w];
            t->bytes += tick->bytes;
#ifdef GL_METAL_ADVISE
            t->advised += tick->advised;
#endif
            if (tick->begin < earliest) earliest = tick->begin;
            if (tick->end > latest) latest = tick->end;
            if (layer && tick->begin < r->compute_end && tick->end > r->compute_begin)
                overlap = 1;
        }
#ifdef GL_CUDA_GRAPH
        t->reader_jobs += r->active;
        t->read_span_ns += latest - earliest;
#endif
        int whole = parts(r) == 1 || r->part;
#ifdef GL_CUDA_GRAPH
        if (!whole) {
            t->attention_wait_ns += wait;
            t->attention_loads++;
            t->attention_reuses += layer >= bank_count(r) && earliest >= b->released;
        } else if (parts(r) == 2) t->ffn_wait_ns += wait;
#endif
        t->loads += whole;
        t->overlaps += overlap;
        t->adjacent += layer && earliest < r->last_read_end;
        t->reuses += whole && layer >= bank_count(r) && earliest >= b->released;
        r->last_read_end = latest;
        r->held = layer;
        r->compute_begin = salt_manifest_now_ns();
#ifdef GL_METAL_WAIT_REUSE
        /* READY is already visible to Metal. The controller only needs to
         * observe completion when the first reader needs this bank back.
         * For the tail, wait for publication (or failure) of the last bank.
         * This interval overlaps GPU execution, not a device-time sample. */
        if (r->metal_owner
#ifdef GL_METAL_CLAIM
            && decoding != 1 /* Observe target DONE independently of reader demand. */
#endif
        ) {
            int refill = layer + bank_count(r);
            while (!r->failed && !r->stopping && r->refill < refill && r->published < range_count(r))
                pthread_cond_wait(&r->changed, &r->mutex);
            r->refill_ns[decoding] += salt_manifest_now_ns() - r->compute_begin;
            if (r->failed || r->stopping) rc = -1;
        }
#endif
    } else rc = -1;
    pthread_mutex_unlock(&r->mutex);
    return rc;
}

/* The executor has completed the final consumer, including its device
 * fence. Wake readers for i+BANKS now, independent of acquisition of i+1. */
int gl_rotation_leave(GlRotation *r, int layer) {
    if (!r->initialized || layer < 0 || layer >= range_count(r)) return -1;
    pthread_mutex_lock(&r->mutex);
    GlBank *b = &r->bank[layer % bank_count(r)];
    int rc = r->held != layer || next_range(r) != layer || b->owner != layer;
    if (!rc) {
        r->compute_end = b->released = salt_manifest_now_ns();
#ifdef GL_CUDA_GRAPH
        /* No successor in this range is eligible until the old pages
         * are retired. Keep this out of both compute and read timers. */
        if (!DRAFT(r) && r->map_window) {
            const GlReadPlan *p = &r->plan[layer];
            if (madvise(p->mapped, p->map_bytes, MADV_DONTNEED)) {
                r->failed = 1;
                pthread_cond_broadcast(&r->changed);
                pthread_mutex_unlock(&r->mutex);
                return -1;
            }
            b->released = salt_manifest_now_ns();
            r->traffic[r->phase].release_ns += b->released - r->compute_end;
            r->traffic[r->phase].mapped_releases++;
        }
#endif
        r->held = b->owner = -1;
        b->copied = 0;
#ifdef GL_METAL_PROJECTION_READY
        b->landed = 0;
        b->attention_sent = 0;
#endif
#ifdef GL_METAL_RUNWAY
        b->issued = 0;
        /* Only the final fence drains a possible late source-only call.
         * No helper may carry statistics or a file access into a new walk. */
        if (r->phase == 1 && layer == GL_TARGET_STREAM - 1)
            while (r->hint_active) pthread_cond_wait(&r->changed, &r->mutex);
#endif
        if (++r->part == parts(r)) {
            r->part = 0;
            r->next++;
        }
#ifdef GL_DRAFT_WALK
        if (r->next == (DRAFT(r) ? GL_DRAFT_STREAM : GL_TARGET_STREAM)) r->next = LAYERS;
#endif
        pthread_cond_broadcast(&r->changed);
    }
    pthread_mutex_unlock(&r->mutex);
    return rc ? -1 : 0;
}
