#include "prefill_rotation.h"
#include "memory_plan.h"
#include "salt/manifest.h"
#include "salt/text_token.h"

#include <stdint.h>
#include <string.h>

void q4_prefill_rotation_init(Q4PrefillRotation *rotation) {
    if (!rotation) return;
    memset(rotation, 0, sizeof *rotation);
}

static int read_plan(Q4PrefillRotation *r, const Q4ReadPlan *p, unsigned worker,
                     Q4ReadTick *tick) {
    *tick = (Q4ReadTick){.begin = salt_manifest_now_ns()};
    for (unsigned i = p->first[worker]; i < p->first[worker + 1]; i++) {
        const Q4ReadSlice *slice = &p->slices[i];
        if (q4_bin_read_mapped(r->bin, slice->offset, slice->bytes, slice->dst)) return -1;
        tick->bytes += slice->bytes;
        tick->count++;
    }
    tick->end = salt_manifest_now_ns();
    return tick->count ? 0 : -1;
}

/* Same claim discipline as SaltCache: only claim ownership under the lock.
 * Neither the address nor the payload depends on the winning reader. */
static int read_experts(Q4PrefillRotation *r, const Q4ReadPlan *p, Q4ReadTick *tick) {
    *tick = (Q4ReadTick){.begin = salt_manifest_now_ns()};
    unsigned layer = r->pending_layer;
    int landed_input = 0;
    for (;;) {
        pthread_mutex_lock(&r->mutex);
        if (landed_input && !--r->outstanding[layer & 1u])
            pthread_cond_broadcast(&r->condition);
        unsigned i = r->next_slice;
        if (i < p->first[Q4_PREFILL_READERS]) r->next_slice++;
        pthread_mutex_unlock(&r->mutex);
        if (i == p->first[Q4_PREFILL_READERS]) break;
        const Q4ReadSlice *slice = &p->slices[i];
        if (q4_bin_read_slice(r->bin, slice->offset, slice->bytes, slice->dst)) return -1;
        landed_input = i < r->inputs[layer];
        tick->bytes += slice->bytes;
        tick->count++;
    }
    tick->end = salt_manifest_now_ns();
    return 0;
}

/* One lookahead generation on the existing readers. An old working set
 * only directs reads; routing always joins any omitted experts below. */
static int read_hints(Q4PrefillRotation *r, unsigned worker, unsigned layer,
                      Q4ReadTick *tick) {
    *tick = (Q4ReadTick){.begin = salt_manifest_now_ns()};
    unsigned rank = 0;
    for (unsigned id = 0; id < Q4_ROUTED_EXPERTS; id++) {
        if (!r->hinted[layer][id] || rank++ % Q4_PREFILL_READERS != worker) continue;
        if (q4_bin_read_bank_expert(r->bin, r->source, layer, id)) return -1;
        tick->bytes += r->source->expert_bytes;
        tick->count++;
    }
    tick->end = salt_manifest_now_ns();
    return 0;
}

static int read_selected(Q4PrefillRotation *r, unsigned worker, unsigned layer) {
    Q4ReadTick *tick = &r->ticks[layer & 1u][worker][1];
    *tick = (Q4ReadTick){.begin = salt_manifest_now_ns()};
    for (unsigned j = worker; j < r->selected_count; j += Q4_PREFILL_READERS) {
        if (r->active && r->destinations[j] == UINT64_MAX) {
            uint64_t off;
            if (q4_expert_prefill_offset(r->plan, layer, r->active[j], &off) ||
                q4_bin_read_expert(r->bin, r->source, layer, r->active[j],
                    (unsigned char *)r->arena + off, r->plan->expert_bytes)) return -1;
        } else if (q4_bin_read_expert(r->bin, r->source, layer,
                       r->active ? r->active[j] : r->selected[j],
                (unsigned char *)r->arena + r->destinations[j],
                (size_t)r->plan->expert_bytes)) return -1;
        tick->bytes += r->plan->expert_bytes;
        tick->count++;
    }
    tick->end = salt_manifest_now_ns();
    return 0;
}

/* Only the engine thread appends to the manifest, after the readers join.
 * Dense extents count file slices, selected extents count complete seats. */
static void record_reads(const Q4PrefillRotation *r, unsigned layer, unsigned experts) {
    for (unsigned w = 0; w < Q4_PREFILL_READERS; w++) {
        const Q4ReadTick *t = &r->ticks[layer & 1u][w][experts];
        if (!t->count) continue;
        salt_manifest_record(SALT_MANIFEST_EVENT_EXTENT,
            salt_manifest_current_execution(), salt_manifest_current_phase(),
            w, t->count, layer, experts ? SALT_TEXT_TOKEN_EXPERT_RESOURCE_CHECK :
            SALT_TEXT_TOKEN_LAYER_ATTENTION_PARENT, 0, t->begin, t->end, r->pass, t->bytes);
    }
}

/* Under mutex, only after all readers have left the prior generation. */
static void start_bank(Q4PrefillRotation *r, uint32_t layer) {
    r->selected_count = 0;
    r->pending_layer = layer;
    r->pending = 1;
    r->dense_workers = 0;
    r->completed_workers = 0;
    r->next_slice = 0;
    r->outstanding[layer & 1u] = r->inputs[layer];
    r->generation++;
}

static void *rotation_reader(void *arg) {
    Q4RotationWorker *worker = (Q4RotationWorker *)arg;
    Q4PrefillRotation *r = worker->rotation;
    uint32_t seen = 0u;
    pthread_mutex_lock(&r->mutex);
    while (!r->stopping) {
        uint32_t layer;
        int rc;
        while (r->generation == seen && !r->stopping)
            pthread_cond_wait(&r->condition, &r->mutex);
        if (r->stopping) break;
        seen = r->generation;
        layer = r->pending_layer;
        pthread_mutex_unlock(&r->mutex);
        if (r->selected_count) {
            rc = read_selected(r, worker->id, layer);
        } else {
            Q4ReadTick *ticks = r->ticks[layer & 1u][worker->id];
            rc = r->dense[layer].first[Q4_PREFILL_READERS] ?
                 read_plan(r, &r->dense[layer], worker->id, &ticks[0]) : 0;
            if (!rc && r->prefill && !r->routed_prefill) {
                pthread_mutex_lock(&r->mutex);
                if (++r->dense_workers == Q4_PREFILL_READERS)
                    pthread_cond_broadcast(&r->condition);
                pthread_mutex_unlock(&r->mutex);
                rc = r->sparse ? read_hints(r, worker->id, layer, &ticks[1]) :
                                 read_experts(r, &r->experts[layer], &ticks[1]);
            }
        }
        pthread_mutex_lock(&r->mutex);
        if (rc) r->failed = 1;
        if (++r->completed_workers == Q4_PREFILL_READERS) {
            unsigned bank = layer & 1u;
            if (!r->failed && !r->selected_count) {
                r->ready_layer[bank] = layer;
                r->ready[bank] = 1;
            }
            r->pending = 0;
            /* next_load includes the one lookahead admitted by the engine.
             * The other bank is free, but reuse readers only after this join. */
            if (!r->failed && !r->stopping && r->prefill && !r->routed_prefill &&
                r->next_load == layer + 2u)
                start_bank(r, layer + 1u);
            pthread_cond_broadcast(&r->condition);
        }
    }
    pthread_mutex_unlock(&r->mutex);
    return NULL;
}

int q4_prefill_rotation_start(Q4PrefillRotation *r,
                              const Q4Bin *bin, const Q4BinSourceBook *source,
                              const Q4ExpertSlotPlan *plan, void *arena,
                              size_t arena_bytes, uint64_t limit_bytes) {
    if (!r || r->started || !bin || bin->fd < 0 || !source || !plan ||
        !arena || plan->arena_bytes > arena_bytes || arena_bytes != r->weight_bytes ||
        (!r->trunk_stride && r->rolling_bytes) || !r->terminal_bytes ||
        arena_bytes >= limit_bytes ||
        plan->prefill_bank_bytes != source->layer_bytes ||
        !limit_bytes || limit_bytes > Q4_PROCESS_LIMIT_BYTES) return -1;
    r->bin = bin;
    r->source = source;
    r->plan = plan;
    r->arena = arena;
    r->arena_bytes = arena_bytes;
    r->process_limit_bytes = limit_bytes;
    if (pthread_mutex_init(&r->mutex, NULL)) return -1;
    if (pthread_cond_init(&r->condition, NULL)) {
        pthread_mutex_destroy(&r->mutex);
        return -1;
    }
    for (unsigned i = 0; i < Q4_PREFILL_READERS; i++) {
        r->worker_args[i].rotation = r;
        r->worker_args[i].id = i;
        if (pthread_create(&r->readers[i], NULL, rotation_reader,
                           &r->worker_args[i])) {
            pthread_mutex_lock(&r->mutex);
            r->stopping = 1;
            pthread_cond_broadcast(&r->condition);
            pthread_mutex_unlock(&r->mutex);
            for (unsigned j = 0; j < i; j++) pthread_join(r->readers[j], NULL);
            pthread_cond_destroy(&r->condition);
            pthread_mutex_destroy(&r->mutex);
            return -1;
        }
        r->reader_count++;
    }
    r->started = 1;
    return 0;
}

int q4_prefill_rotation_reset(Q4PrefillRotation *r, uint32_t prompt_jobs) {
    if (!r || !r->started) return -1;
    pthread_mutex_lock(&r->mutex);
    if (r->stopping || r->failed || r->pending ||
        r->next_complete != r->next_load || r->ready[0] || r->ready[1]) {
        pthread_mutex_unlock(&r->mutex);
        return -1;
    }
    r->prefill = prompt_jobs != 0;
    /* Short batches: rotate dense weights ahead, then fill only the routed
     * union in the current bank. At two jobs per expert switch back to
     * full-bank lookahead; the crossover affects transport only. */
    r->routed_prefill = r->prefill && prompt_jobs < 2u * Q4_ROUTED_EXPERTS;
#if Q4_SELECTED_FIRST
    if (r->prefill && !r->pass) r->routed_prefill = 1;
#endif
    r->routed_prefill = r->prefill;
    r->sparse = 0;
    if (r->sparse) {
        for (unsigned l = 0; l < Q4_TEXT_LAYERS; l++) {
            unsigned char *h = r->hinted[l];
            memcpy(h, r->space->previous[l], Q4_ROUTED_EXPERTS);
            for (unsigned i = 0; i < r->plan->decode_seats_per_layer; i++) {
                int id = r->space->layer[l].expert[i];
                if (id >= 0) h[id] = 0;
            }
            r->hint_count[l] = 0;
            for (unsigned i = 0; i < Q4_ROUTED_EXPERTS; i++) r->hint_count[l] += h[i];
        }
    }
    r->pass++;
#if defined(__APPLE__)
    /* Darwin's snapshot is allocation-free. Count process disk reads
     * separately from successful bin-to-bank payload transfers. */
    SaltIoSnapshot io;
    r->read_begin_ns = 0;
    if (!salt_io_snapshot(&io) && io.process_read_bytes_valid) {
        r->read_begin_bytes = io.process_read_bytes;
        r->read_begin_ns = salt_manifest_now_ns();
    }
#endif
    r->next_load = r->next_complete = 0u;
    r->ready_layer[0] = r->ready_layer[1] = 0u;
    pthread_mutex_unlock(&r->mutex);
    return 0;
}

void q4_prefill_rotation_close(Q4PrefillRotation *r) {
    if (!r || !r->started) return;
    pthread_mutex_lock(&r->mutex);
    r->stopping = 1;
    pthread_cond_broadcast(&r->condition);
    pthread_mutex_unlock(&r->mutex);
    for (unsigned i = 0; i < r->reader_count; i++)
        pthread_join(r->readers[i], NULL);
    pthread_cond_destroy(&r->condition);
    pthread_mutex_destroy(&r->mutex);
    r->started = 0;
}

int q4_prefill_rotation_load(Q4PrefillRotation *rotation,
                             const Q4Bin *bin, const Q4BinSourceBook *source,
                             const Q4ExpertSlotPlan *plan,
                             void *arena, size_t arena_bytes,
                             uint64_t process_limit_bytes, uint32_t layer) {
    unsigned bank;
    if (!rotation || !rotation->started || !bin || bin->fd < 0 ||
        !source || !plan || !arena || layer >= Q4_TEXT_LAYERS ||
        !plan->expert_bytes || plan->expert_bytes != source->expert_bytes ||
        plan->prefill_bank_bytes != source->layer_bytes ||
        plan->arena_bytes > arena_bytes ||
        !process_limit_bytes || process_limit_bytes > Q4_PROCESS_LIMIT_BYTES ||
        rotation->bin != bin || rotation->source != source ||
        rotation->plan != plan || rotation->arena != arena ||
        rotation->arena_bytes != arena_bytes ||
        rotation->process_limit_bytes != process_limit_bytes)
        return -1;
    bank = layer & 1u;
    pthread_mutex_lock(&rotation->mutex);
    int defer = rotation->pending && rotation->prefill && !rotation->routed_prefill &&
                rotation->pending_layer == rotation->next_complete &&
                rotation->dense_workers == Q4_PREFILL_READERS &&
                layer == rotation->pending_layer + 1u;
    if (rotation->failed || rotation->stopping || (rotation->pending && !defer) ||
        layer != rotation->next_load ||
        layer > rotation->next_complete + 1u || rotation->ready[bank]) {
        pthread_mutex_unlock(&rotation->mutex);
        return -1;
    }
    rotation->next_load++;
    if (!rotation->dense[layer].first[Q4_PREFILL_READERS] &&
        (!rotation->prefill || rotation->routed_prefill)) {
        /* The dense inputs were read at boot. Selected experts still use
         * the usual reader join after routing, never this READY alone. */
        rotation->ready_layer[bank] = layer;
        rotation->ready[bank] = 1;
    } else if (!defer) {
        start_bank(rotation, layer);
        pthread_cond_broadcast(&rotation->condition);
    }
    pthread_mutex_unlock(&rotation->mutex);
    return 0;
}

int q4_prefill_rotation_wait(Q4PrefillRotation *r, uint32_t layer) {
    int ok;
    unsigned bank = layer & 1u;
    if (!r || !r->started || layer >= Q4_TEXT_LAYERS) return -1;
    pthread_mutex_lock(&r->mutex);
    int split = r->prefill && !r->routed_prefill;
    while (!r->stopping && r->pending && r->pending_layer == layer &&
           (!split || r->dense_workers != Q4_PREFILL_READERS))
        pthread_cond_wait(&r->condition, &r->mutex);
    ok = !r->failed && !r->stopping && r->next_complete == layer &&
         ((r->ready[bank] && r->ready_layer[bank] == layer && !r->pending) ||
          (split && r->pending && r->pending_layer == layer &&
           r->dense_workers == Q4_PREFILL_READERS));
    pthread_mutex_unlock(&r->mutex);
    if (!ok) return -1;
    if (r->dense[layer].first[Q4_PREFILL_READERS]) record_reads(r, layer, 0);
    return 0;
}

int q4_prefill_rotation_wait_inputs(Q4PrefillRotation *r, uint32_t layer) {
    unsigned bank = layer & 1u;
    if (!r || !r->started || layer >= Q4_TEXT_LAYERS || !r->prefill ||
        r->routed_prefill || r->sparse || !r->inputs[layer]) return -1;
    pthread_mutex_lock(&r->mutex);
    while (!r->stopping && !r->failed && r->pending &&
           r->pending_layer == layer && r->outstanding[bank])
        pthread_cond_wait(&r->condition, &r->mutex);
    int ok = !r->failed && !r->stopping && r->next_complete == layer &&
             !r->outstanding[bank] && ((r->pending && r->pending_layer == layer) ||
             (r->ready[bank] && r->ready_layer[bank] == layer));
    pthread_mutex_unlock(&r->mutex);
    return ok ? 0 : -1;
}

int q4_prefill_rotation_wait_experts(Q4PrefillRotation *r, uint32_t layer) {
    unsigned bank = layer & 1u;
    if (!r || !r->started || layer >= Q4_TEXT_LAYERS || !r->prefill ||
        r->routed_prefill) return -1;
    pthread_mutex_lock(&r->mutex);
    while (!r->stopping && r->pending && r->pending_layer == layer)
        pthread_cond_wait(&r->condition, &r->mutex);
    int ok = !r->failed && !r->stopping && r->next_complete == layer &&
             r->ready[bank] && r->ready_layer[bank] == layer;
    pthread_mutex_unlock(&r->mutex);
    if (!ok) return -1;
    record_reads(r, layer, 1);
    return 0;
}

static int join_selected(Q4PrefillRotation *r, uint32_t layer, uint32_t count,
                         const unsigned *active, const uint32_t *experts,
                         const uint64_t *offsets, const Q4DecodeReadWork *work);

int q4_prefill_rotation_fill(Q4PrefillRotation *r, uint32_t layer,
                             unsigned count, const unsigned *active) {
    if (!r || !r->started || !r->routed_prefill || layer >= Q4_TEXT_LAYERS ||
        !active || !count || count > Q4_ROUTED_EXPERTS) return -1;
    for (unsigned i = 0; i < count; i++)
        if (active[i] >= Q4_ROUTED_EXPERTS || (i && active[i - 1] >= active[i]))
            return -1;
    return q4_prefill_rotation_misses(r, layer, count, active, NULL, NULL);
}

int q4_prefill_rotation_misses(Q4PrefillRotation *r, uint32_t layer,
                               unsigned count, const unsigned *active,
                               const uint64_t *offsets, const Q4DecodeReadWork *work) {
    if (work && (work->rotation != r || !work->shared)) return -1;
    if (!r || !r->started || (!r->routed_prefill && !r->sparse) ||
        layer >= Q4_TEXT_LAYERS || !active || !count || count > Q4_ROUTED_EXPERTS)
        return -1;
    for (unsigned i = 0; i < count; i++) {
        if (active[i] >= Q4_ROUTED_EXPERTS || (i && active[i-1] >= active[i])) return -1;
        if (!offsets || offsets[i] == UINT64_MAX) continue;
        uint64_t base = r->plan->decode_layer_offset[layer], stride = r->plan->decode_stride;
        if (!stride || offsets[i] < r->plan->prefill_bank_offset[1] + r->plan->prefill_bank_bytes || offsets[i] < base ||
            (offsets[i] - base) % stride ||
            (offsets[i] - base) / stride >= r->plan->decode_seats_per_layer ||
            offsets[i] > r->plan->arena_bytes - r->plan->expert_bytes) return -1;
        for (unsigned j = 0; j < i; j++) if (offsets[j] == offsets[i]) return -1;
    }
    return join_selected(r, layer, count, active, NULL, offsets, work);
}

int q4_rotation_read_many(void *context, uint32_t layer, uint32_t count,
                          const uint32_t *experts, const uint64_t *offsets) {
    const Q4DecodeReadWork *work = context;
    if (!work || !work->shared) return -1;
    Q4PrefillRotation *r = work->rotation;
    if (!r || !r->started || r->prefill || layer >= Q4_TEXT_LAYERS ||
        !count || count > Q4_ROUTED_EXPERTS || !experts || !offsets) return -1;
    const uint64_t base = r->plan->decode_layer_offset[layer];
    const uint64_t bytes = r->plan->expert_bytes;
    for (unsigned j = 0; j < count; j++) {
        if (!bytes || experts[j] >= Q4_ROUTED_EXPERTS || offsets[j] > r->plan->arena_bytes ||
            bytes > r->plan->arena_bytes - offsets[j]) return -1;
        if (offsets[j] < r->plan->spill_bytes) {
            if (offsets[j] % bytes || bytes > r->plan->spill_bytes - offsets[j]) return -1;
        } else if (offsets[j] < base || !r->plan->decode_stride ||
                   (offsets[j] - base) % r->plan->decode_stride ||
                   (offsets[j] - base) / r->plan->decode_stride >= r->plan->decode_seats_per_layer) return -1;
        for (unsigned i = 0; i < j; i++) if (offsets[i] == offsets[j]) return -1;
    }
    return join_selected(r, layer, count, NULL, experts, offsets, work);
}

static int join_selected(Q4PrefillRotation *r, uint32_t layer, uint32_t count,
                         const unsigned *active, const uint32_t *experts,
                         const uint64_t *offsets, const Q4DecodeReadWork *work) {
    int ok, shared_rc = 0;
    pthread_mutex_lock(&r->mutex);
    /* Do not overwrite the next dense bank's in-flight reader generation.
     * Its READY and dense ticks survive this separate selected-seat batch. */
    while (r->pending && !r->stopping) pthread_cond_wait(&r->condition, &r->mutex);
    if (r->failed || r->stopping || r->next_complete != layer ||
        !r->ready[layer & 1u] || r->ready_layer[layer & 1u] != layer) {
        pthread_mutex_unlock(&r->mutex);
        return -1;
    }
    r->active = active;
    if (!active) memcpy(r->selected, experts, count * sizeof *experts);
    if (offsets) memcpy(r->destinations, offsets, count * sizeof *offsets);
    else memset(r->destinations, 0xff, count * sizeof *r->destinations);
    r->selected_count = count;
    r->pending_layer = layer;
    r->completed_workers = 0;
    r->pending = 1;
    r->generation++;
    pthread_cond_broadcast(&r->condition);
    if (work) {
        /* Readers own only the miss destinations. Always join them before
         * returning, including when the independent projection failed. */
        pthread_mutex_unlock(&r->mutex);
        shared_rc = work->shared(work->context);
        pthread_mutex_lock(&r->mutex);
    }
    while (r->pending && !r->stopping) pthread_cond_wait(&r->condition, &r->mutex);
    ok = !r->failed && !r->stopping && !shared_rc;
    r->active = NULL;
    pthread_mutex_unlock(&r->mutex);
    if (!ok) return -1;
    /* The graph callback doesn't own the manifest. Report after its fence. */
    return 0;
}

int q4_prefill_rotation_complete(Q4PrefillRotation *rotation, uint32_t layer) {
    unsigned bank = layer & 1u;
    if (!rotation || !rotation->started || layer >= Q4_TEXT_LAYERS) return -1;
    pthread_mutex_lock(&rotation->mutex);
    if (rotation->failed || rotation->stopping ||
        layer != rotation->next_complete || !rotation->ready[bank] ||
        rotation->ready_layer[bank] != layer) {
        pthread_mutex_unlock(&rotation->mutex);
        return -1;
    }
    rotation->ready[bank] = 0;
    rotation->next_complete++;
    pthread_mutex_unlock(&rotation->mutex);
#if defined(__APPLE__)
    if (layer + 1u == Q4_TEXT_LAYERS && rotation->read_begin_ns) {
        SaltIoSnapshot io;
        if (!salt_io_snapshot(&io) && io.process_read_bytes_valid &&
            io.process_read_bytes >= rotation->read_begin_bytes)
            salt_manifest_record(SALT_MANIFEST_EVENT_EXTENT,
                salt_manifest_current_execution(), salt_manifest_current_phase(),
                0, Q4_TEXT_LAYERS, UINT32_MAX, SALT_TEXT_TOKEN_FINALIZE, 0,
                rotation->read_begin_ns, salt_manifest_now_ns(), rotation->pass,
                io.process_read_bytes - rotation->read_begin_bytes);
    }
#endif
    return 0;
}
