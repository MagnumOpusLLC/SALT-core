#include "salt/manifest.h"
#include "salt/text_verify.h"
#include "salt/text_token.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef SALT_MANIFEST_RECORD_CAPACITY
#define SALT_MANIFEST_RECORD_CAPACITY 524288u
#endif
#define SALT_MANIFEST_CELL_CAPACITY 1024u
#ifndef SALT_MANIFEST_EXPERT_CAPACITY
#define SALT_MANIFEST_EXPERT_CAPACITY 4096u
#endif
#define SALT_MANIFEST_EXECUTION_CAPACITY 8192u

typedef struct SaltManifestRecord {
    uint64_t begin_ns;
    uint64_t end_ns;
    uint64_t generation;
    uint64_t value;
    uint32_t execution;
    uint32_t type;
    uint32_t phase;
    uint32_t first;
    uint32_t count;
    uint32_t layer;
    uint32_t kind;
    int32_t status;
} SaltManifestRecord;

typedef struct SaltManifestCell {
    uint64_t destination_offset;
    uint64_t destination_stride;
    uint32_t kind;
    uint32_t unit;
    uint32_t layer;
    uint32_t dependency_epoch;
    uint32_t completion_epoch;
    uint32_t logical_capacity;
    uint32_t flags;
} SaltManifestCell;

typedef struct SaltManifestExpert {
    uint64_t logical_id;
    uint64_t gate_value;
    uint64_t gate_scale;
    uint64_t gate_bias;
    uint64_t up_value;
    uint64_t up_scale;
    uint64_t up_bias;
    uint64_t down_value;
    uint64_t down_scale;
    uint64_t down_bias;
    uint32_t layer;
    uint32_t expert;
} SaltManifestExpert;

typedef struct SaltManifestExecution {
    uint64_t begin_ns;
    uint64_t end_ns;
    uint64_t generation;
    uint64_t initial_transfer_bytes;
    uint64_t logits_transfer_bytes;
    uint64_t kv_publish_bytes;
    uint32_t id;
    uint32_t phase;
    uint32_t source_position;
    uint32_t rows;
    uint32_t output_rows;
    uint32_t backend_kind;
    int32_t status;
    uint32_t result_position;
    uint32_t committed_rows;
    uint32_t submissions;
    uint32_t fences;
    uint32_t barriers;
    uint32_t projections;
    uint32_t expert_gate_up;
    uint32_t expert_down;
    uint32_t graph_launches;
    uint32_t physical_kernels;
    uint32_t host_launches;
    uint32_t route_events;
    uint32_t route_copies;
    uint32_t route_syncs;
} SaltManifestExecution;

typedef struct SaltManifestBook {
    SaltManifestRecord records[SALT_MANIFEST_RECORD_CAPACITY];
    SaltManifestCell cells[SALT_MANIFEST_CELL_CAPACITY];
    SaltManifestExpert experts[SALT_MANIFEST_EXPERT_CAPACITY];
    SaltManifestExecution executions[SALT_MANIFEST_EXECUTION_CAPACITY];
    uint64_t start_ns;
    uint64_t dropped;
    uint32_t record_count;
    uint32_t cell_count;
    uint32_t expert_count;
    uint32_t execution_count;
    uint32_t next_execution;
    uint32_t current_execution;
    uint32_t current_phase;
    uint32_t backend_mask;
    uint32_t layer_count;
    uint32_t hidden;
    uint32_t vocabulary;
    uint32_t maximum_candidates;
    uint32_t maximum_context;
    uint64_t canonical_bytes;
    int configured;
    int dumped;
    char path[512];
} SaltManifestBook;

static SaltManifestBook manifest_book;

uint64_t salt_manifest_static_bytes(void) {
    return (uint64_t)sizeof manifest_book;
}

uint64_t salt_manifest_now_ns(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0u;
    return (uint64_t)value.tv_sec * UINT64_C(1000000000) +
        (uint64_t)value.tv_nsec;
}

static void manifest_dump_at_exit(void) {
    (void)salt_manifest_dump();
}

/* Resolve the optional output once at bind time. An absent path leaves
 * the execution recorder inactive, including the exit-time writer. */
static int manifest_configure_output(void) {
    const char *path = getenv("SALT_TEXT_MANIFEST_DUMP");
    if (!path || !path[0] || strcmp(path, "0") == 0) return 0;
    if (strlen(path) >= sizeof manifest_book.path) return -1;
    if (atexit(manifest_dump_at_exit) != 0) return -1;
    memcpy(manifest_book.path, path, strlen(path) + 1u);
    return 0;
}

int salt_manifest_bind_text_program(
        const SaltTextVerifyProgram *program, uint32_t backend_kind) {
    if (!program || !program->ready || !program->descriptor ||
        program->dispatch.cell_count == 0u ||
        program->dispatch.cell_count > SALT_MANIFEST_CELL_CAPACITY)
        return -1;
    if (!manifest_book.configured) {
        memset(&manifest_book, 0, sizeof manifest_book);
        manifest_book.start_ns = salt_manifest_now_ns();
        manifest_book.layer_count = program->layer_count;
        manifest_book.hidden = program->hidden;
        manifest_book.vocabulary = program->vocabulary;
        manifest_book.maximum_candidates = program->maximum_candidates;
        manifest_book.maximum_context = program->maximum_context;
        manifest_book.canonical_bytes = program->layout.total_bytes;
        manifest_book.cell_count = program->dispatch.cell_count;
        for (uint32_t index = 0; index < program->dispatch.cell_count; index++) {
            const SaltTextExecutionCell *source = &program->dispatch.cells[index];
            SaltManifestCell *target = &manifest_book.cells[index];
            target->destination_offset = source->destination_offset;
            target->destination_stride = source->destination_stride;
            target->kind = (uint32_t)source->kind;
            target->unit = (uint32_t)source->unit;
            target->layer = source->layer;
            target->dependency_epoch = source->dependency_epoch;
            target->completion_epoch = source->completion_epoch;
            target->logical_capacity = source->logical_capacity;
            target->flags = source->flags;
        }
        for (uint32_t layer = 0; layer < program->layer_count; layer++) {
            const SaltTextLayerExecDesc *layer_desc =
                program->layers[layer].descriptor;
            if (!layer_desc || (layer_desc->expert_count && !layer_desc->experts))
                return -1;
            for (uint32_t expert = 0; expert < layer_desc->expert_count; expert++) {
                const SaltTextExpertDesc *source = &layer_desc->experts[expert];
                SaltManifestExpert *target;
                if (manifest_book.expert_count >= SALT_MANIFEST_EXPERT_CAPACITY)
                    return -1;
                target = &manifest_book.experts[manifest_book.expert_count++];
                target->logical_id = source->gate.storage.logical_resource_id;
                target->gate_value = source->gate.storage.value_offset;
                target->gate_scale = source->gate.storage.scale_offset;
                target->gate_bias = source->gate.storage.bias_offset;
                target->up_value = source->up.storage.value_offset;
                target->up_scale = source->up.storage.scale_offset;
                target->up_bias = source->up.storage.bias_offset;
                target->down_value = source->down.storage.value_offset;
                target->down_scale = source->down.storage.scale_offset;
                target->down_bias = source->down.storage.bias_offset;
                target->layer = layer;
                target->expert = expert;
            }
        }
        if (manifest_configure_output() != 0) return -1;
        manifest_book.configured = 1;
    } else if (manifest_book.cell_count != program->dispatch.cell_count ||
            manifest_book.layer_count != program->layer_count ||
            manifest_book.canonical_bytes != program->layout.total_bytes) {
        return -1;
    }
    if (backend_kind < 32u) manifest_book.backend_mask |= 1u << backend_kind;
    return 0;
}

int salt_manifest_bind_token_program(const SaltManifestTokenBind *bind) {
    const SaltTextTokenProgram *program;
    if (!bind || !(program = bind->program) || !program->ready ||
        !program->cells || !program->cell_count || !program->layer_count ||
        program->cell_count > SALT_MANIFEST_CELL_CAPACITY ||
        !bind->hidden || !bind->vocabulary || !bind->maximum_context ||
        !bind->experts_per_layer || !bind->expert_source ||
        program->layer_count > SALT_MANIFEST_EXPERT_CAPACITY /
            bind->experts_per_layer || manifest_book.configured)
        return -1;
    memset(&manifest_book, 0, sizeof manifest_book);
    manifest_book.start_ns = salt_manifest_now_ns();
    manifest_book.layer_count = program->layer_count;
    manifest_book.hidden = bind->hidden;
    manifest_book.vocabulary = bind->vocabulary;
    manifest_book.maximum_context = bind->maximum_context;
    manifest_book.canonical_bytes = program->canonical_write_bytes;
    manifest_book.cell_count = program->cell_count;
    for (uint32_t i = 0; i < program->cell_count; i++) {
        const SaltTextTokenCell *source = &program->cells[i];
        SaltManifestCell *target = &manifest_book.cells[i];
        target->kind = (uint32_t)source->kind;
        target->unit = (uint32_t)source->unit;
        target->layer = (uint32_t)source->layer;
        target->dependency_epoch = source->dependency_cell < 0
            ? 0u : (uint32_t)source->dependency_cell + 1u;
        target->completion_epoch = source->completion_id;
        target->destination_offset = source->destination_offset;
        target->destination_stride = source->destination_bytes;
        target->logical_capacity = 1u;
        target->flags = source->flags;
    }
    for (uint32_t layer = 0; layer < program->layer_count; layer++) {
        for (uint32_t expert = 0; expert < bind->experts_per_layer; expert++) {
            SaltManifestExpertSource source;
            SaltManifestExpert *target =
                &manifest_book.experts[manifest_book.expert_count];
            if (bind->expert_source(bind->model_context, layer, expert,
                                    &source) != 0)
                return -1;
            target->layer = layer;
            target->expert = expert;
            target->logical_id = source.logical_id;
            target->gate_value = source.gate_value;
            target->gate_scale = source.gate_scale;
            target->gate_bias = source.gate_bias;
            target->up_value = source.up_value;
            target->up_scale = source.up_scale;
            target->up_bias = source.up_bias;
            target->down_value = source.down_value;
            target->down_scale = source.down_scale;
            target->down_bias = source.down_bias;
            manifest_book.expert_count++;
        }
    }
    if (manifest_configure_output() != 0) return -1;
    manifest_book.backend_mask = 1u << SALT_MANIFEST_BACKEND_TOKEN;
    manifest_book.configured = 1;
    return 0;
}

/* Each completed request owns a distinct dump. The immutable cell and
 * expert rows stay bound for the lifetime of the engine. */
int salt_manifest_next_request(void) {
    SaltManifestBook *b = &manifest_book;
    if (!b->configured || !b->dumped || b->current_execution) return -1;
    b->execution_count = b->record_count = 0u;
    b->dropped = 0u;
    b->dumped = 0;
    return 0;
}

uint32_t salt_manifest_execution_begin(
        uint32_t phase, uint64_t generation, uint32_t source_position,
        uint32_t rows, uint32_t output_rows, uint32_t backend_kind) {
    SaltManifestExecution *execution;
    if (!manifest_book.path[0] || manifest_book.current_execution != 0u ||
        manifest_book.execution_count >= SALT_MANIFEST_EXECUTION_CAPACITY)
        return 0u;
    manifest_book.next_execution++;
    if (manifest_book.next_execution == 0u) manifest_book.next_execution++;
    execution = &manifest_book.executions[manifest_book.execution_count++];
    memset(execution, 0, sizeof *execution);
    execution->id = manifest_book.next_execution;
    execution->phase = phase;
    execution->generation = generation;
    execution->source_position = source_position;
    execution->rows = rows;
    execution->output_rows = output_rows;
    execution->backend_kind = backend_kind;
    execution->begin_ns = salt_manifest_now_ns();
    manifest_book.current_execution = execution->id;
    manifest_book.current_phase = phase;
    return execution->id;
}

static SaltManifestExecution *manifest_execution(uint32_t id) {
    if (id == 0u) return NULL;
    for (uint32_t index = manifest_book.execution_count; index > 0u; index--)
        if (manifest_book.executions[index - 1u].id == id)
            return &manifest_book.executions[index - 1u];
    return NULL;
}

void salt_manifest_execution_end(
        uint32_t execution_id, int status, uint32_t result_position,
        uint32_t committed_rows, const SaltTextVerifyBackendStats *stats) {
    SaltManifestExecution *execution = manifest_execution(execution_id);
    if (!execution) return;
    execution->end_ns = salt_manifest_now_ns();
    execution->status = status;
    execution->result_position = result_position;
    execution->committed_rows = committed_rows;
    if (stats) {
        execution->submissions = stats->engine_submissions;
        execution->fences = stats->completion_fences;
        execution->barriers = stats->internal_dependency_barriers;
        execution->projections = stats->projection_dispatches;
        execution->expert_gate_up = stats->expert_gate_up_dispatches;
        execution->expert_down = stats->expert_down_dispatches;
        execution->graph_launches = stats->backend_graph_launches;
        execution->physical_kernels = stats->backend_physical_kernel_nodes;
        execution->host_launches = stats->backend_host_kernel_launch_calls;
        execution->route_events = stats->backend_route_events;
        execution->route_copies = stats->backend_route_async_copies;
        execution->route_syncs = stats->backend_route_main_stream_syncs;
        execution->initial_transfer_bytes = stats->initial_transfer_bytes;
        execution->logits_transfer_bytes = stats->final_logits_transfer_bytes;
        execution->kv_publish_bytes = stats->final_kv_publish_bytes;
    }
    if (manifest_book.current_execution == execution_id) {
        manifest_book.current_execution = 0u;
        manifest_book.current_phase = SALT_MANIFEST_PHASE_UNKNOWN;
    }
}

void salt_manifest_execution_end_basic(
        uint32_t execution, int status, uint32_t result_position,
        uint32_t committed_rows, uint32_t submissions, uint32_t fences,
        uint32_t barriers) {
    SaltTextVerifyBackendStats stats;
    memset(&stats, 0, sizeof stats);
    stats.engine_submissions = submissions;
    stats.completion_fences = fences;
    stats.internal_dependency_barriers = barriers;
    salt_manifest_execution_end(execution, status, result_position,
        committed_rows, &stats);
}

uint32_t salt_manifest_current_execution(void) {
    return manifest_book.current_execution;
}

uint32_t salt_manifest_current_phase(void) {
    return manifest_book.current_phase;
}

void salt_manifest_record(
        uint32_t type, uint32_t execution, uint32_t phase,
        uint32_t first, uint32_t count, uint32_t layer, uint32_t kind,
        int status, uint64_t begin_ns, uint64_t end_ns,
        uint64_t generation, uint64_t value) {
    SaltManifestRecord *record;
    if (!manifest_book.path[0]) return;
    if (manifest_book.record_count >= SALT_MANIFEST_RECORD_CAPACITY) {
        manifest_book.dropped++;
        return;
    }
    record = &manifest_book.records[manifest_book.record_count++];
    record->begin_ns = begin_ns;
    record->end_ns = end_ns;
    record->generation = generation;
    record->value = value;
    record->execution = execution ? execution : manifest_book.current_execution;
    record->type = type;
    record->phase = phase ? phase : manifest_book.current_phase;
    record->first = first;
    record->count = count;
    record->layer = layer;
    record->kind = kind;
    record->status = status;
}

static const char *manifest_event_name(uint32_t type) {
    switch (type) {
    case SALT_MANIFEST_EVENT_EXTENT: return "extent";
    case SALT_MANIFEST_EVENT_BARRIER: return "barrier";
    case SALT_MANIFEST_EVENT_RESOURCE: return "resource";
    case SALT_MANIFEST_EVENT_CPU_CELL: return "cpu_cell";
    case SALT_MANIFEST_EVENT_TOKEN_CELL: return "token_cell";
    case SALT_MANIFEST_EVENT_CUDA_GRAPH: return "cuda_graph";
    case SALT_MANIFEST_EVENT_ROUTE_COPY: return "route_copy";
    case SALT_MANIFEST_EVENT_FAILURE: return "failure";
    case SALT_MANIFEST_EVENT_SUBMIT: return "submit";
    case SALT_MANIFEST_EVENT_FINISH: return "finish";
    case SALT_MANIFEST_EVENT_RESOLVE: return "resolve";
    case SALT_MANIFEST_EVENT_COMMIT: return "commit";
    case SALT_MANIFEST_EVENT_CUDA_COPY: return "cuda_copy";
    case SALT_MANIFEST_EVENT_CUDA_WAIT: return "cuda_wait";
    case SALT_MANIFEST_EVENT_STAGE: return "stage";
    default: return "unknown";
    }
}

int salt_manifest_dump(void) {
    FILE *output;
    if (!manifest_book.configured || manifest_book.dumped) return 0;
    manifest_book.dumped = 1;
    if (!manifest_book.path[0]) return 0;
    if (manifest_book.execution_count && manifest_book.executions[0].id > 1u &&
        manifest_book.backend_mask == (1u << SALT_MANIFEST_BACKEND_TOKEN)) {
        char path[560];
        (void)snprintf(path, sizeof path, "%s.%u", manifest_book.path,
                       manifest_book.executions[0].id);
        output = fopen(path, "w");
    } else output = fopen(manifest_book.path, "w");
    if (!output) return -1;
    fprintf(output, "# SALT unified text manifest v1\n");
    fprintf(output, "# process_start_ns=%llu backend_mask=%u records=%u dropped=%llu executions=%u\n",
        (unsigned long long)manifest_book.start_ns, manifest_book.backend_mask,
        manifest_book.record_count, (unsigned long long)manifest_book.dropped,
        manifest_book.execution_count);
    fprintf(output, "# cfg layers=%u hidden=%u vocabulary=%u maximum_candidates=%u maximum_context=%u canonical_bytes=%llu cells=%u experts=%u\n",
        manifest_book.layer_count, manifest_book.hidden, manifest_book.vocabulary,
        manifest_book.maximum_candidates, manifest_book.maximum_context,
        (unsigned long long)manifest_book.canonical_bytes,
        manifest_book.cell_count, manifest_book.expert_count);
    fprintf(output, "# C index kind unit layer dependency completion capacity destination stride flags\n");
    for (uint32_t index = 0; index < manifest_book.cell_count; index++) {
        const SaltManifestCell *cell = &manifest_book.cells[index];
        fprintf(output, "C %u %u %u %d %u %u %u %llu %llu %u\n",
            index, cell->kind, cell->unit, (int32_t)cell->layer,
            cell->dependency_epoch, cell->completion_epoch,
            cell->logical_capacity,
            (unsigned long long)cell->destination_offset,
            (unsigned long long)cell->destination_stride, cell->flags);
    }
    fprintf(output, "# S layer expert logical_id gate_v gate_s gate_b up_v up_s up_b down_v down_s down_b\n");
    for (uint32_t index = 0; index < manifest_book.expert_count; index++) {
        const SaltManifestExpert *expert = &manifest_book.experts[index];
        fprintf(output, "S %u %u %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
            expert->layer, expert->expert,
            (unsigned long long)expert->logical_id,
            (unsigned long long)expert->gate_value,
            (unsigned long long)expert->gate_scale,
            (unsigned long long)expert->gate_bias,
            (unsigned long long)expert->up_value,
            (unsigned long long)expert->up_scale,
            (unsigned long long)expert->up_bias,
            (unsigned long long)expert->down_value,
            (unsigned long long)expert->down_scale,
            (unsigned long long)expert->down_bias);
    }
    fprintf(output, "# P execution phase generation source rows output_rows backend status result committed wall_ms submissions fences barriers projections expert_gate_up expert_down graph_launches physical_kernels host_launches route_events route_copies route_syncs input_bytes logits_bytes kv_bytes\n");
    for (uint32_t index = 0; index < manifest_book.execution_count; index++) {
        const SaltManifestExecution *execution = &manifest_book.executions[index];
        double wall_ms = execution->end_ns >= execution->begin_ns
            ? (double)(execution->end_ns - execution->begin_ns) * 1e-6 : 0.0;
        fprintf(output, "P %u %u %llu %u %u %u %u %d %u %u %.6f %u %u %u %u %u %u %u %u %u %u %u %u %llu %llu %llu\n",
            execution->id, execution->phase,
            (unsigned long long)execution->generation,
            execution->source_position, execution->rows, execution->output_rows,
            execution->backend_kind, execution->status,
            execution->result_position, execution->committed_rows, wall_ms,
            execution->submissions, execution->fences, execution->barriers,
            execution->projections, execution->expert_gate_up,
            execution->expert_down, execution->graph_launches,
            execution->physical_kernels, execution->host_launches,
            execution->route_events, execution->route_copies,
            execution->route_syncs,
            (unsigned long long)execution->initial_transfer_bytes,
            (unsigned long long)execution->logits_transfer_bytes,
            (unsigned long long)execution->kv_publish_bytes);
    }
    fprintf(output, "# N name <- owner layer kind host_call_ms execution first count status begin_ns end_ns generation value\n");
    fprintf(output, "# stage-kind 1=ffn_dense 2=ffn_route 3=ffn_experts 4=ffn_combine 5=expert_fetch 6=expert_compute 7=expert_release 8=expert_merge 20=metal_moe_prepare 21=metal_moe_encode 22=metal_moe_commit 23=metal_moe_wait 24=metal_moe_gpu_ns 25=metal_moe_submit_to_gpu_start 26=metal_moe_gpu_end_to_wait_return 27=metal_moe_post_commit_status 28=metal_moe_status_read 29=metal_moe_submit_to_kernel 30=metal_q4_total 31=metal_q4_wait 32=metal_q4_gpu_ns 33=metal_q4_submit_to_gpu_start 34=metal_q4_gpu_end_to_wait_return 35=metal_q4_commit 40=metal_clock_calibration 41=metal_moe_kernel_schedule 42=metal_moe_kernel_to_gpu 43=metal_host_clock_calibration 44=metal_moe_residency_set\n");
    fprintf(output, "# T index cells layer phase host_submit_ms device_gpu_ms commit_ms handoff_ms execution kind\n");
    fprintf(output, "# T device_gpu_ms=-1, commit_ms=-1, or handoff_ms=-1 means that observer timing is unavailable\n");
    for (uint32_t index = 0; index < manifest_book.record_count; index++) {
        const SaltManifestRecord *record = &manifest_book.records[index];
        double wall_ms = record->end_ns >= record->begin_ns
            ? (double)(record->end_ns - record->begin_ns) * 1e-6 : 0.0;
        fprintf(output, "N %s <- engine %d %u %.6f %u %u %u %d %llu %llu %llu %llu\n",
            manifest_event_name(record->type), (int32_t)record->layer,
            record->kind, wall_ms, record->execution, record->first,
            record->count, record->status,
            (unsigned long long)record->begin_ns,
            (unsigned long long)record->end_ns,
            (unsigned long long)record->generation,
            (unsigned long long)record->value);
        if (record->type == SALT_MANIFEST_EVENT_CUDA_GRAPH)
            fprintf(output, "T %u %u %d %u %.6f -1.000000 -1.000000 -1.000000 %u %u\n",
                index, record->count, (int32_t)record->layer, record->phase,
                wall_ms, record->execution, record->kind);
        else if (record->type == SALT_MANIFEST_EVENT_RESOURCE ||
                 record->type == SALT_MANIFEST_EVENT_ROUTE_COPY)
            fprintf(output, "R %u %d %u %u %.6f %llu\n",
                record->execution, (int32_t)record->layer, record->count,
                record->status, wall_ms, (unsigned long long)record->value);
    }
    fclose(output);
    return 0;
}