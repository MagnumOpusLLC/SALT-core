#ifndef SALT_MANIFEST_H
#define SALT_MANIFEST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct SaltTextVerifyProgram;
struct SaltTextVerifyBackendStats;
struct SaltTextTokenProgram;

/* Initialization-only source view. The model resolves canonical offsets;
 * the manifest snapshots metadata, never tensor payload or runtime state. */
typedef struct SaltManifestExpertSource {
    uint64_t logical_id;
    uint64_t gate_value, gate_scale, gate_bias;
    uint64_t up_value, up_scale, up_bias;
    uint64_t down_value, down_scale, down_bias;
} SaltManifestExpertSource;
typedef struct SaltManifestTokenBind {
    const struct SaltTextTokenProgram *program;
    uint32_t hidden, vocabulary, maximum_context, experts_per_layer;
    void *model_context;
    int (*expert_source)(void *model_context, uint32_t layer,
                         uint32_t expert, SaltManifestExpertSource *out);
} SaltManifestTokenBind;

/* Observer-only operation ledger. Timers write only the startup-owned manifest
 * book and are emitted after execution; they never create backend commands,
 * mutate model/KV state, or enter transition, facts, sampler, or proof hashes. */

enum {
    SALT_MANIFEST_PHASE_UNKNOWN = 0u,
    SALT_MANIFEST_PHASE_PREFILL = 1u,
    SALT_MANIFEST_PHASE_DECODE = 2u,
    SALT_MANIFEST_PHASE_TARGET = 3u,
};

enum {
    SALT_MANIFEST_BACKEND_UNKNOWN = 0u,
    SALT_MANIFEST_BACKEND_CPU = 1u,
    SALT_MANIFEST_BACKEND_GPU = 2u,
    SALT_MANIFEST_BACKEND_TOKEN = 3u,
};

enum {
    SALT_MANIFEST_EVENT_EXTENT = 1u,
    SALT_MANIFEST_EVENT_BARRIER = 2u,
    SALT_MANIFEST_EVENT_RESOURCE = 3u,
    SALT_MANIFEST_EVENT_CPU_CELL = 4u,
    SALT_MANIFEST_EVENT_TOKEN_CELL = 5u,
    SALT_MANIFEST_EVENT_CUDA_GRAPH = 6u,
    SALT_MANIFEST_EVENT_ROUTE_COPY = 7u,
    SALT_MANIFEST_EVENT_FAILURE = 8u,
    SALT_MANIFEST_EVENT_SUBMIT = 9u,
    SALT_MANIFEST_EVENT_FINISH = 10u,
    SALT_MANIFEST_EVENT_RESOLVE = 11u,
    SALT_MANIFEST_EVENT_COMMIT = 12u,
    SALT_MANIFEST_EVENT_CUDA_COPY = 13u,
    SALT_MANIFEST_EVENT_CUDA_WAIT = 14u,
    SALT_MANIFEST_EVENT_STAGE = 15u,
};

/* Generic execution-stage observations. Model and backend code write these
 * into the same initialization-owned manifest book; they are observational
 * only and never enter inference state, proof hashes, or device scheduling. */
enum {
    SALT_MANIFEST_STAGE_FFN_DENSE = 1u,
    SALT_MANIFEST_STAGE_FFN_ROUTE = 2u,
    SALT_MANIFEST_STAGE_FFN_EXPERTS = 3u,
    SALT_MANIFEST_STAGE_FFN_COMBINE = 4u,
    SALT_MANIFEST_STAGE_EXPERT_FETCH = 5u,
    SALT_MANIFEST_STAGE_EXPERT_COMPUTE = 6u,
    SALT_MANIFEST_STAGE_EXPERT_RELEASE = 7u,
    SALT_MANIFEST_STAGE_EXPERT_MERGE = 8u,

    SALT_MANIFEST_STAGE_METAL_MOE_PREPARE = 20u,
    SALT_MANIFEST_STAGE_METAL_MOE_ENCODE = 21u,
    SALT_MANIFEST_STAGE_METAL_MOE_COMMIT = 22u,
    SALT_MANIFEST_STAGE_METAL_MOE_WAIT = 23u,
    SALT_MANIFEST_STAGE_METAL_MOE_GPU = 24u,
    SALT_MANIFEST_STAGE_METAL_MOE_QUEUE = 25u,
    SALT_MANIFEST_STAGE_METAL_MOE_COMPLETE = 26u,
    SALT_MANIFEST_STAGE_METAL_MOE_POST_COMMIT_STATUS = 27u,
    SALT_MANIFEST_STAGE_METAL_MOE_STATUS_READ = 28u,
    SALT_MANIFEST_STAGE_METAL_MOE_SUBMIT_TO_KERNEL = 29u,

    SALT_MANIFEST_STAGE_METAL_Q4_TOTAL = 30u,
    SALT_MANIFEST_STAGE_METAL_Q4_WAIT = 31u,
    SALT_MANIFEST_STAGE_METAL_Q4_GPU = 32u,
    SALT_MANIFEST_STAGE_METAL_Q4_QUEUE = 33u,
    SALT_MANIFEST_STAGE_METAL_Q4_COMPLETE = 34u,
    SALT_MANIFEST_STAGE_METAL_Q4_COMMIT = 35u,

    SALT_MANIFEST_STAGE_METAL_CLOCK_CALIBRATION = 40u,
    SALT_MANIFEST_STAGE_METAL_MOE_KERNEL_SCHEDULE = 41u,
    SALT_MANIFEST_STAGE_METAL_MOE_KERNEL_TO_GPU = 42u,
    SALT_MANIFEST_STAGE_METAL_HOST_CLOCK_CALIBRATION = 43u,
    SALT_MANIFEST_STAGE_METAL_MOE_RESIDENCY_SET = 44u,
};

uint64_t salt_manifest_now_ns(void);
/* Initialization-owned book storage compiled into this binary, not a
 * model-provided estimate or a count of emitted records. */
uint64_t salt_manifest_static_bytes(void);
int salt_manifest_bind_text_program(
    const struct SaltTextVerifyProgram *program, uint32_t backend_kind);
int salt_manifest_next_request(void);
int salt_manifest_bind_token_program(const SaltManifestTokenBind *bind);
uint32_t salt_manifest_execution_begin(
    uint32_t phase, uint64_t generation, uint32_t source_position,
    uint32_t rows, uint32_t output_rows, uint32_t backend_kind);
void salt_manifest_execution_end(
    uint32_t execution, int status, uint32_t result_position,
    uint32_t committed_rows,
    const struct SaltTextVerifyBackendStats *stats);
void salt_manifest_execution_end_basic(
    uint32_t execution, int status, uint32_t result_position,
    uint32_t committed_rows, uint32_t submissions, uint32_t fences,
    uint32_t barriers);
uint32_t salt_manifest_current_execution(void);
uint32_t salt_manifest_current_phase(void);
void salt_manifest_record(
    uint32_t type, uint32_t execution, uint32_t phase,
    uint32_t first, uint32_t count, uint32_t layer, uint32_t kind,
    int status, uint64_t begin_ns, uint64_t end_ns,
    uint64_t generation, uint64_t value);
int salt_manifest_dump(void);

#ifdef __cplusplus
}
#endif

#endif
