#ifndef SALT_QWEN4_RUNTIME_H
#define SALT_QWEN4_RUNTIME_H

#include "decode_residency.h"
#include "embedding.h"
#include "hyper.h"
#include "memory_plan.h"
#include "prefill_rotation.h"
#include "token_program.h"
#include "salt/attn.h"
#include "salt/text_exec.h"
#include "salt/tokenizer.h"

/* All arms in a bundle use the same state layout. Only B limits the
 * transient projection work, never the length of the prompt. */
#ifndef Q4_CONTEXT_LIMIT
#define Q4_CONTEXT_LIMIT 2048
#endif
#if Q4_WHOLE_PROMPT && (!defined(Q4_WIDE_PREFILL) || Q4_SPEC_WIDTH != 1 || \
    defined(Q4_MTP) || defined(Q4_DFLASH) || Q4_SPLIT_INPUTS || !Q4_OVERLAP_SHARED)
#error Whole-prompt rotation requires the tiled X1 profile
#endif
#ifdef Q4_WIDE_PREFILL
enum { Q4_BATCH = 512 };
#else
enum { Q4_BATCH = 192 };
#endif
enum { Q4_CONTEXT = Q4_CONTEXT_LIMIT, Q4_MAX_OUTPUT = 1024,
       Q4_WALK_ROWS = Q4_WHOLE_PROMPT ? Q4_CONTEXT : Q4_BATCH,
       Q4_H = 2048, Q4_W = 8192, Q4_F = 512, Q4_K = 8,
       Q4_JOBS = Q4_BATCH * Q4_K, Q4_VOCAB = 248320 };

typedef struct {
    const uint32_t *values;
    const uint16_t *scales, *biases;
    const float *x;
    float *y;
    int rows, columns, batch;
} Q4Projection;

typedef struct {
    const Q4BinAffine *weight;
    float *output;
} Q4ProjectionTarget;

typedef struct {
    float qkv[Q4_BATCH * Q4_W], z[Q4_BATCH * 4096];
    float a[Q4_BATCH * 32], b[Q4_BATCH * 32];
    Q4DeltaConvWeightSeat weights;
    Q4DeltaGateSeat parameters;
    unsigned char norm[256];
    Q4DeltaPreparedSeat prepared;
    Q4DeltaRecurrentScratch scratch[Q4_WORKERS];
    const Q4DeltaConvHistory *history;
    const float *parent_matrix;
    float *matrix[Q4_SPEC_WIDTH];
} Q4DeltaWork;

typedef struct {
    float q[Q4_BATCH * Q4_W], k[Q4_BATCH * 512], v[Q4_BATCH * 512];
    float index[Q4_BATCH * 640];
    Q4AttentionNormSeat weights;
    Q4AttentionFirstSeat row[Q4_BATCH];
    const float *keys, *values;
    float scores[Q4_WORKERS][Q4_CONTEXT];
#if Q4_CONTEXT_LIMIT > 2048
    unsigned char index_q_gain[256], index_k_gain[256];
    uint16_t selected[Q4_BATCH][2048 + 3];
    unsigned char included[Q4_WORKERS][Q4_CONTEXT / 4];
#endif
} Q4AttentionWork;

typedef struct {
    float scores[Q4_BATCH * Q4_ROUTED_EXPERTS];
    Q4RouterChoice choices[Q4_BATCH];
    /* Jobs are in expert order; reduction visits them in original rank order. */
    unsigned start[Q4_ROUTED_EXPERTS + 1], cursor[Q4_ROUTED_EXPERTS];
    unsigned rank_job[Q4_JOBS], active[Q4_ROUTED_EXPERTS], count;
    uint64_t offset[Q4_ROUTED_EXPERTS];
    int32_t demand[Q4_SPEC_WIDTH * Q4_K];
    unsigned demand_count;
    unsigned missing[Q4_ROUTED_EXPERTS];
    uint64_t destination[Q4_ROUTED_EXPERTS];
    float input[Q4_JOBS * Q4_H], gate[Q4_JOBS * Q4_F];
    float up[Q4_JOBS * Q4_F], output[Q4_JOBS * Q4_H];
    float shared[Q4_BATCH * Q4_H], shared_weight[Q4_BATCH];
} Q4MoeWork;

/* Only the per-position updates survive a layer; KV history stays live. */
typedef struct {
    Q4StateTokenTransition transition;
    Q4DeltaStepSeat linear[30];
    Q4AttentionFirstResult full[10];
    Q4PleLayerSeat ple;
} Q4TargetRow;

typedef struct {
    int proof;
    unsigned char witness[Q4_MAX_OUTPUT][64]; /* explicit proof only: logits then full state */
#if defined(Q4_MTP) || defined(Q4_DFLASH)
#ifdef Q4_MTP
    const unsigned char *side;
#else
    int side_fd;
#endif
    int draft_end, short_until, next_width;
    float draft_scores[Q4_CONTEXT + Q4_SPEC_WIDTH];
    struct {
        const unsigned char *w, *scale, *bias;
        const float *x;
        float *y;
        int rows, cols, n, bits, routed, down, stride;
    } mat;
#ifdef Q4_MTP
    float key[Q4_CONTEXT * 512], val[Q4_CONTEXT * 512];
#else
    float key[5 * (Q4_CONTEXT + Q4_SPEC_WIDTH) * 256], val[5 * (Q4_CONTEXT + Q4_SPEC_WIDTH) * 256], features[Q4_BATCH*5*Q4_H];
    int shortlist[7][16];
#endif
#endif
#if Q4_CONTEXT_LIMIT > 2048
    /* Derived index keys, not canonical state. A new request overwrites
     * every group before use, as does a retry from a partial commit. */
    float compressed[10][Q4_CONTEXT / 4][128];
#endif
    uint64_t indexed_rows;
    Q4Bin bin;
    Q4BinTextConfig config;
    Q4BinSourceBook source;
    Q4ExpertSlotPlan slots;
    Q4StatePlan state_plan;
    unsigned char *arena, *state;
    Q4PrefillRotation rotation;
    Q4ExpertSpace experts;
    Q4ExpertLease lease;
    unsigned reused, seeded, prefetched, corrections;
    SaltKvCache pool;
    SaltTokenizer tokenizer;
    SaltTextTokenProgram program;
    SaltTextTokenCell cells[Q4_TOKEN_MAX_CELLS];
    SaltTextPrefillScratch scratch;
    SaltTextPrefillPlan prefill;
    Q4PleHashPlan hash;
    Q4PleRowSeat ple_rows[Q4_PLE_TABLES];
    Q4PleHistory hashes[Q4_BATCH + 1];
    Q4PleConvHistory draft_history;
    Q4TokenRowSeat token_row;
    Q4HyperNormSeat norm;
    Q4Projection projection[4];
#if Q4_METAL
    /* Dispatch arguments only. Each task owns one complete output vector.
     * Gate and up share a dispatch; no staging of weights or activations. */
    uint32_t metal_args[2 * Q4_JOBS][8];
    void *metal_queue, *metal_pipeline, *metal_weights, *metal_work;
#endif
    int projection_count, mix_stride;
    int error[Q4_WORKERS];
    SaltTextTokenCellKind expert_op;
    uint32_t cursor, attention_end[Q4_TEXT_LAYERS], layer_end[Q4_TEXT_LAYERS];
    /* Carry rows between layers in their final seats. All operator work
     * below stays tile-sized. Both planes are charged by sizeof(Q4Engine). */
    float states[Q4_WALK_ROWS * Q4_W], branches[Q4_WALK_ROWS * Q4_W];
#if Q4_WHOLE_PROMPT
    int tile_offset, prompt_rows;
#endif
    float augmented[Q4_BATCH * Q4_W], normalized[Q4_BATCH * Q4_W];
    float down[Q4_BATCH * 260], activated[Q4_BATCH * 256];
    float up[Q4_BATCH * Q4_W], inject[Q4_BATCH * 4];
    float mixed[Q4_BATCH * Q4_H], branch[Q4_BATCH * Q4_H];
    float gated[Q4_BATCH * 4096], logits[Q4_SPEC_WIDTH * Q4_VOCAB];
    union { Q4AttentionWork attn; Q4DeltaWork delta; Q4MoeWork moe; } work;
    /* A failed decode never modifies its parent. PREFILL owns a fresh state. */
    Q4TargetRow row[Q4_SPEC_WIDTH];
    int candidates[Q4_SPEC_WIDTH], predictions[Q4_SPEC_WIDTH];
    uint32_t blocks, verified_rows, committed_rows;
    const int *tokens;
    int token, selected, batch, layer, prefill_active;
    uint32_t position, layers_done, prefill_layers;
    uint64_t generation, prefill_ns, decode_ns, misses, planned_bytes;
} Q4Engine;

static inline int q4_tile_offset(const Q4Engine *e) {
#if Q4_WHOLE_PROMPT
    return e->tile_offset;
#else
    (void)e;
    return 0;
#endif
}

/* The committed position does not advance between tiles or layers. */
static inline uint32_t q4_row_position(const Q4Engine *e) {
    return e->position + (uint32_t)q4_tile_offset(e);
}

#if Q4_METAL
static inline int q4_use_metal(const Q4Engine *e) {
#if Q4_CPU_DECODE
    return e->prefill_active;
#else
    (void)e;
    return 1;
#endif
}
int q4_metal_init(Q4Engine *e);
void q4_metal_close(Q4Engine *e);
int q4_metal_project(Q4Engine *e, const Q4Projection *p, int count);
int q4_metal_experts(Q4Engine *e, SaltTextTokenCellKind op);
#endif
Q4Projection q4_expert_projection(const Q4Engine *e, unsigned id, int projection,
                                  int batch, const float *x, float *y);

int q4_parallel(Q4Engine *e, void (*task)(int, void *));
int q4_project(Q4Engine *e, const Q4BinAffine *w, int batch,
               const float *x, float *y);
int q4_project_mixed(Q4Engine *e, const Q4ProjectionTarget *targets, int count);
int q4_multiply(const Q4Projection *p, int first, int end);
int q4_mix(Q4Engine *e, const Q4HyperSource *w, const float *x, int final);
int q4_inject(Q4Engine *e, const float *x, float *y);
int q4_augment(Q4Engine *e);
int q4_attention(Q4Engine *e);
int q4_delta(Q4Engine *e);
int q4_route(Q4Engine *e);
int q4_select_experts(Q4Engine *e);
int q4_group(Q4Engine *e);
int q4_prefill_shared(Q4Engine *e);
int q4_experts(Q4Engine *e, SaltTextTokenCellKind op);
int q4_combine(Q4Engine *e);
int q4_compile(Q4Engine *e);
int q4_generate(Q4Engine *e, const int *ids, int n, int *out, int cap);
#endif
