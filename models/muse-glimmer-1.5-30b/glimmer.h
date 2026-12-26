#ifndef SALT_GLIMMER_H
#define SALT_GLIMMER_H

#include "salt/attn.h"
#include "salt/text_exec.h"
#include "salt/text_token.h"
#include <stdint.h>
#include <pthread.h>

#include "projection.h"
#ifdef GL_INT4
#include "salt/fractional.h"
#define GL_GROUP 256
#ifdef GL_BF_SPLIT
/* Absolute boundaries are part of the portable arithmetic, not a GPU knob. */
#define GL_BF_PART 2048
#define GL_FORMAT "glimmer-int4-bf16-split-v1"
#elif defined(GL_BF16_C99)
#define GL_FORMAT "glimmer-int4-bf16-c99-v1"
#elif defined(GL_BF16_ATTENTION)
#ifndef GL_LONG_CUDA
#error "The BF16 text attention profile requires long CUDA"
#endif
#define GL_FORMAT "glimmer-int4-bf16-attn-v1"
#else
#define GL_FORMAT "glimmer-int4-v1"
#endif
#if defined(GL_METAL)
#define GL_VISION "metal-mixed-int4-int8"
#elif defined(GL_CUDA)
#define GL_VISION "cuda-mixed-int4-int8"
#else
#define GL_VISION "cpu-int4-int8"
#endif
#define GL_SIDE_BYTES 1750416504
#else
#define GL_GROUP 64
#define GL_FORMAT "glimmer-mlx4"
#define GL_VISION "cpu-bf16"
#define GL_SIDE_BYTES 1711014953
#endif
#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_WALK)
#define GL_DRAFT_WALK 1
#endif
#define GL_META(n) ((size_t)(n) / (GL_GROUP / 2))
#define GL_PACKED(n) ((size_t)(n) / 2 + 2 * GL_META(n))
#if defined(GL_METAL) && defined(GL_CUDA)
#error "Select one projection executor"
#elif defined(GL_METAL_GRAPH) && defined(GL_RESIDENT)
#define GL_BACKEND "metal-graph-resident"
#elif defined(GL_METAL_GRAPH)
#define GL_BACKEND "metal-graph"
#elif defined(GL_INT4) && defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH)
#if defined(GL_METAL)
#define GL_BACKEND "metal-resident"
#elif defined(GL_CUDA)
#define GL_BACKEND "cuda-mixed-resident"
#else
#define GL_BACKEND "cpu-resident"
#endif
#elif defined(GL_METAL)
#define GL_BACKEND "metal-mixed"
#elif defined(GL_RESIDENT) && defined(GL_CUDA_GRAPH)
#define GL_BACKEND "cuda-resident"
#elif defined(GL_CUDA_GRAPH)
#define GL_BACKEND "cuda-graph"
#elif defined(GL_CUDA)
#define GL_BACKEND "cuda-mixed"
#else
#define GL_BACKEND "cpu"
#endif

/* Opt-in live serving uses the existing split track, not offline WAVE files. */
#if defined(GL_BF_SPLIT) && (defined(GL_METAL_RING_PREFILL) || defined(GL_LONG_CUDA))
#define GL_SESSION_V1 1
#endif

/* Target bank count is part of the compiled host/device layout. */
#ifndef GL_TARGET_BANKS
#define GL_TARGET_BANKS 3
#endif
#ifdef GL_METAL_SPREAD5
#if GL_TARGET_BANKS != 7 || !defined(GL_METAL_TARGET_KEEP) || !defined(GL_METAL_SHARED_HINTS) || GL_METAL_DRAFT_KEEP != 5
#error "Distributed target retention requires seven banks and the fixed Metal assistant"
#endif
#elif GL_TARGET_BANKS != 3 && GL_TARGET_BANKS != 6
#error "Seven banks require the spread5 profile"
#endif

/* Model geometry shared by the independent and append entry points. */
enum {
    H = 6656, F = 19968, VOCAB = 202048, LAYERS = 52, HEADS = 32,
    DIM = 128, Q = HEADS * DIM, KV = 2 * DIM, WINDOW = 2048,
#ifdef GL_METAL_CONTEXT
    CONTEXT = GL_METAL_CONTEXT,
#else
    CONTEXT = 4096,
#endif
#if defined(GL_BF_SPLIT) && defined(GL_METAL_GRAPH)
    GL_BF_PARTS = CONTEXT / GL_BF_PART,
#endif
    MAX_BATCH = 512, MAX_OUTPUT = 256, MAX_WORKERS = 8,
    /* One extra tile lets a whole causal batch land without overwriting
     * local history still read by its earliest query. */
    SHARDS = 3, RING = WINDOW + MAX_BATCH, KV_ROWS = 39 * RING + 13 * CONTEXT,
    CELL_CAP = 13 * LAYERS + 5, READERS = MAX_WORKERS, DECODE_READERS = 4,
    BANKS = GL_TARGET_BANKS, LAYER_PARTS = 8 * 3,
#ifdef GL_METAL_CLAIM
    READ_PARTITIONS = 4 * READERS,
#else
    READ_PARTITIONS = READERS,
#endif
#ifdef GL_CUDA_GRAPH
    RANGE_CAP = 2
#else
    RANGE_CAP = 1
#endif
};

/* Compute always visits logical layers 0..51. The rotating reader, bank
 * and Metal event counters index the same compact sequence of loads. */
#ifdef GL_METAL_TARGET_KEEP
#if !defined(GL_METAL_CLAIM) || !defined(GL_METAL_WALK) || defined(GL_RESIDENT) || defined(GL_METAL_BLOCK_IO)
#error "Fixed target layers require the Metal claim profile"
#endif
#if defined(GL_METAL_SPREAD9) || defined(GL_METAL_SPREAD30)
#ifdef GL_METAL_SPREAD30
#if GL_TARGET_BANKS != 3 || !defined(GL_METAL_CLAIM_AHEAD) || defined(GL_METAL_READER_READY) || GL_METAL_DRAFT_KEEP != 4
#error "Distributed 30-layer retention requires three banks, host READY and claim-ahead"
#endif
#ifdef GL_METAL_PL30
/* Center each stream in its share of the walk. Both ends are fixed;
 * each recycled bank has six or seven intervening logical layers. */
static const unsigned char gl_spread_layers[] = {
    0, 2, 4, 6, 7, 9, 11, 12, 14, 16, 18, 19, 21, 23, 25,
    26, 28, 30, 32, 33, 35, 37, 38, 40, 42, 44, 45, 47, 49, 51
};
#else
/* Prime the first three streamed layers, then interleave the remaining
 * streams with one or two retained layers. Finish on a streamed layer. */
static const unsigned char gl_spread_layers[] = {
    3, 5, 6, 8, 10, 11, 13, 15, 16, 18, 19, 21, 23, 24, 26,
    28, 29, 31, 33, 34, 36, 37, 39, 41, 42, 44, 46, 47, 49, 50
};
#endif
#else
#if GL_TARGET_BANKS != 3 || !defined(GL_METAL_SHARED_HINTS) || GL_METAL_DRAFT_KEEP != 5
#error "Distributed nine-layer retention requires three banks and the fixed Metal assistant"
#endif
static const unsigned char gl_spread_layers[] = {5, 11, 16, 21, 26, 31, 36, 41, 47};
#endif
enum { GL_KEEP_COUNT = sizeof gl_spread_layers / sizeof gl_spread_layers[0] };
#elif defined(GL_METAL_SPREAD5)
/* Every ninth logical layer is fixed. Each group has eight streamed
 * ordinals; the last group has only seven, all streamed. */
enum { GL_KEEP_STRIDE = 9, GL_KEEP_COUNT = LAYERS / GL_KEEP_STRIDE };
#else
enum { GL_KEEP_FIRST = 3, GL_KEEP_END = 12, GL_KEEP_COUNT = GL_KEEP_END - GL_KEEP_FIRST };
#endif
#else
enum { GL_KEEP_COUNT = 0 };
#endif
enum { GL_TARGET_STREAM = LAYERS - GL_KEEP_COUNT };
#if defined(GL_METAL_CLAIM_AHEAD) && !defined(GL_METAL_ADVICE_FIRST_STREAM)
#define GL_METAL_ADVICE_FIRST_STREAM 1
#endif
#ifdef GL_METAL_TARGET_KEEP
static inline int gl_fixed_layer(int index) {
#if defined(GL_METAL_SPREAD9) || defined(GL_METAL_SPREAD30)
    return gl_spread_layers[index];
#elif defined(GL_METAL_SPREAD5)
    return (index + 1) * GL_KEEP_STRIDE - 1;
#else
    return GL_KEEP_FIRST + index;
#endif
}
static inline int gl_stream_layer(int range) {
#if defined(GL_METAL_SPREAD9) || defined(GL_METAL_SPREAD30)
    for (int i = 0; i < GL_KEEP_COUNT && gl_fixed_layer(i) <= range; i++) range++;
    return range;
#elif defined(GL_METAL_SPREAD5)
    return range + range / (GL_KEEP_STRIDE - 1);
#else
    return range < GL_KEEP_FIRST ? range : range + GL_KEEP_COUNT;
#endif
}
#endif
static inline int gl_target_range(int layer) {
#if defined(GL_METAL_SPREAD9) || defined(GL_METAL_SPREAD30)
    int i = 0;
    while (i < GL_KEEP_COUNT && gl_fixed_layer(i) < layer) i++;
    return i < GL_KEEP_COUNT && gl_fixed_layer(i) == layer ? -1 : layer - i;
#elif defined(GL_METAL_SPREAD5)
    return (layer + 1) % GL_KEEP_STRIDE ? layer - layer / GL_KEEP_STRIDE : -1;
#elif defined(GL_METAL_TARGET_KEEP)
    if (layer >= GL_KEEP_FIRST) return layer < GL_KEEP_END ? -1 : layer - GL_KEEP_COUNT;
#endif
    return layer;
}

/* Components can live in different shards. Offsets are absolute file offsets. */
typedef struct { int fd; uint64_t offset; } Source;

/* One 32x32 patch window. Every local and global attention layer spans
 * the same complete grid in this profile, including rectangular images. */
enum { VI_SIDE = 32, VI_PATCH = 14, VI_D = 1536, VI_F = 8960, VI_A = 4096,
       VI_LAYERS = 50, VI_HEADS = 16, VI_DIM = VI_D / VI_HEADS,
       VI_INPUT = 2 * 3 * VI_PATCH * VI_PATCH, VI_ROWS = VI_SIDE * VI_SIDE,
       VI_START = 200080, VI_TOKEN = 200092, VI_END = 200081 };
typedef struct {
    Source weight, bias;
#ifdef GL_INT4
    Source scale, minimum;
    SaltTensorEncoding encoding;
#endif
} GlVisionPair;
typedef struct { GlVisionPair norm1, q, k, v, out, norm2, fc1, fc2; } GlVisionLayer;
typedef struct {
    Source patch, position, adapter1, adapter2, projection;
    GlVisionPair pre, post;
    GlVisionLayer layers[VI_LAYERS];
    int enabled, height, width, first, tokens, completed;
    uint64_t ns, read_bytes;
} GlVision;
/* This lifetime ends before the language model's first residual write. */
typedef struct {
    uint16_t weight[VI_A * H];
    uint16_t vector[VI_F];
    float gain[VI_D], bias[VI_F];
    float cosine[VI_ROWS][VI_DIM / 2], sine[VI_ROWS][VI_DIM / 2];
    unsigned char rgb[VI_ROWS * VI_PATCH * VI_PATCH * 3];
} GlVisionScratch;
#ifdef GL_METAL_FILE_KEEP
/* The pinned package has two runs per fixed layer, four at a shard cut. */
enum { GL_FILE_RUNS = 4, GL_FILE_PAGE = 16384 };
typedef struct {
    void *address, *buffer;
    size_t length;
} GlFileRun;
#endif
typedef struct {
    Source values, scales, biases;
#ifdef GL_METAL_FILE_KEEP
    const GlFileRun *file[3]; /* values, scales and offsets can cross shards */
#endif
    int rows, cols;
    const uint32_t *v;
    const uint16_t *s, *b;
#ifdef GL_CUDA_GRAPH
    const struct GlReadPlan *view;
#endif
} Matrix;
typedef struct {
    Matrix q, k, v, gate, o, up_gate, up, down;
    float gain[4][H];
    int base, capacity;
#ifdef GL_METAL_FILE_KEEP
    const struct GlReadPlan *fixed_plan;
#endif
} Layer;

/* File slices and final component pointers are immutable after startup. */
typedef struct { Source src; size_t bytes; unsigned char *dst; } GlSlice;
typedef struct GlReadPlan {
#ifdef GL_METAL_FILE_KEEP
    GlFileRun file[GL_FILE_RUNS];
    int file_count;
#endif
#ifdef GL_METAL_BLOCK_IO
    int stream_fd;
#endif
#ifdef GL_CUDA_GRAPH
    unsigned char *mapped;
    size_t map_bytes, page;
#endif
#ifdef GL_DRAFT_WALK
    GlSlice slices[LAYER_PARTS + 3 + READERS]; /* nine draft matrices */
#else
    GlSlice slices[LAYER_PARTS + READERS];
#endif
    int first[READERS + 1];
#ifdef GL_METAL_PROJECTION_READY
#if !defined(GL_METAL_SPREAD9) || !defined(GL_METAL_WAIT_REUSE) || !defined(GL_METAL_CAPTURE)
#error "Projection readiness requires the distributed nine captured Metal reuse profile"
#endif
    uint32_t attention_mask[2]; /* PREFILL slices, decode partitions */
    uint8_t issue_order[READ_PARTITIONS];
#endif
#ifdef GL_DRAFT_WALK
    /* Even byte partitions over these same slices, including when
     * decode width does not divide the PREFILL reader count. */
    struct { int slice; size_t skip, bytes; } partition[READ_PARTITIONS];
#ifdef GL_METAL_SHARED_HINTS
    /* Cuts into slices[], not a second address book. Each partition
     * boundary can split at most one existing slice. */
    int cut_first[READ_PARTITIONS + 1];
    struct { int slice; uint32_t skip, bytes; } cuts[LAYER_PARTS + 3 + READERS + READ_PARTITIONS];
#endif
#endif
} GlReadPlan;
typedef struct {
    uint64_t loads, bytes, overlaps, wait_ns, layer_ns, head_ns;
    uint64_t adjacent, reuses, first_wait_ns;
#ifdef GL_METAL_ADVISE
    uint64_t advised;
#ifdef GL_METAL_RUNWAY
    uint64_t early_hints, hints, retired_starts;
#endif
#endif
    int64_t disk_bytes;
#ifdef GL_CUDA_GRAPH
    uint64_t mapped_releases, release_ns;
    uint64_t reader_jobs, read_span_ns, attention_wait_ns, ffn_wait_ns;
    uint64_t attention_loads, attention_reuses;
#endif
} GlTraffic;
typedef struct GlRotation GlRotation;
typedef struct {
    GlRotation *rotation;
    pthread_t thread;
    int id;
} GlReader;
typedef struct {
    uint64_t begin, end, bytes;
#ifdef GL_METAL_ADVISE
    uint64_t advised;
#endif
} GlReadTick;
typedef struct {
    GlReadTick ticks[READ_PARTITIONS];
    int copied, owner;
#ifdef GL_METAL_PROJECTION_READY
    uint32_t landed;
    int attention_sent;
#endif
#ifdef GL_METAL_RUNWAY
    int issued; /* local to this bank, reset only on release */
#endif
    uint64_t released;
} GlBank;
struct GlRotation {
    GlReadPlan plan[LAYERS * RANGE_CAP];
    GlReader reader[READERS];
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    int width, started, initialized, failed, stopping;
    GlBank bank[BANKS * RANGE_CAP]; /* disjoint ranges in each target bank */
    int target_parts, part;
    int active, phase, published, next, held;
#ifdef GL_METAL_CLAIM
    int claim; /* Total target partitions claimed in this walk. */
#ifdef GL_METAL_RUNWAY
    int hint_cursor, hint_active; /* immutable source only; no bank writes */
#endif
#endif
#ifdef GL_METAL_TARGET_KEEP
    uint64_t fixed_bytes, fixed_load_ns;
#ifdef GL_METAL_FILE_KEEP
    size_t file_bytes;
    unsigned file_count;
#endif
#endif
    uint64_t generation, compute_begin, compute_end, last_read_end;
    GlTraffic traffic[2]; /* PREFILL, DECODE including verification */
#ifdef GL_METAL_READER_READY
    void *metal_owner; /* Installed before the first walk, valid through reader join. */
#ifdef GL_METAL_WAIT_REUSE
    int refill; /* First reader requesting a bank still owned by the GPU. */
    uint64_t refill_ns[3];
#endif
#endif
#ifdef GL_CUDA_GRAPH
    size_t map_window;
#endif
#ifdef GL_DRAFT_WALK
#ifdef GL_METAL_DRAFT_KEEP
    uint64_t draft_load_ns;
#endif
    int target_width, draft_width;
    const GlReadPlan *draft_plan;
    GlTraffic draft_traffic;
#endif
};

/* Assistant-only tail of the existing startup work allocation. Taps are
 * packed by row; after the prompt, only the committed prefix is consumed. */
enum { DF_LAYERS = 5, DF_KV = 8 * DIM, DF_RANK = 256, DF_TOP = 16,
       DF_MASK = 201818, DF_ROWS = 8, DF_COEF = H / 4, DF_INPUT = DF_LAYERS * H };
#ifdef GL_METAL_TREE
/* Physical rows are not positions. Path column 0 is logical depth; the
 * following columns give the physical ancestor at each depth, self last. */
enum { DF_NODES = GL_METAL_TREE, DF_RECORDINGS = DF_ROWS + 1 };
typedef struct {
    uint32_t path[DF_NODES][1 + DF_ROWS];
    int parent[DF_NODES], choice[DF_NODES];
    float cost[DF_NODES], next[DF_NODES][DF_TOP];
    float edge[1 + (DF_ROWS - 2) * DF_TOP][DF_TOP];
} GlDraftTree;
#else
enum { DF_NODES = DF_ROWS, DF_RECORDINGS = DF_ROWS };
#endif
typedef struct {
    Matrix conv[2], q, k, v, o, gate, up, down;
    float input[H], post[H], q_norm[DIM], k_norm[DIM], kernel[2][4 * H];
} GlDraftLayer;

typedef struct {
    uint64_t draft_ns, target_ns, projections, weight_bytes;
    int blocks, rows, committed, ordinary, max_width;
#ifdef GL_METAL_TREE
    int trees, side_rows, side_blocks;
#endif
} GlDraftStats;

typedef struct {
    Matrix fc;
    GlDraftLayer layer[DF_LAYERS];
    float hidden_norm[H], norm[H];
    uint16_t selector[DF_RANK * H];
    Source predecessor, successor;
    float features[(WINDOW - 1) * DF_INPUT];
#ifdef GL_METAL_CONTEXT
    uint16_t (*keys)[CONTEXT * DF_KV], (*values)[CONTEXT * DF_KV];
#elif defined(GL_INT4)
    uint16_t keys[DF_LAYERS][CONTEXT * DF_KV], values[DF_LAYERS][CONTEXT * DF_KV];
#else
    float keys[DF_LAYERS][CONTEXT * DF_KV], values[DF_LAYERS][CONTEXT * DF_KV];
#endif
    float coef[DF_ROWS * DF_COEF], code[DF_RANK];
    uint16_t prev[DF_RANK], next[DF_RANK];
#if defined(GL_INT4) && defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH) && !defined(GL_METAL_GRAPH)
    const uint16_t *predecessor_rows, *successor_rows;
#endif
    int candidates[DF_NODES], predictions[DF_NODES];
    int context_end, layer_id;
    GlDraftStats stats;
#ifdef GL_DRAFT_WALK
    GlReadPlan plan[DF_LAYERS];
#endif
#if defined(GL_CUDA_GRAPH) || defined(GL_METAL_GRAPH)
    int shortlist[DF_ROWS][DF_TOP];
    float codes[DF_ROWS][DF_RANK];
#ifdef GL_RESIDENT
    const uint16_t *predecessor_rows, *successor_rows;
#else
    uint16_t from[1 + DF_ROWS * DF_TOP][DF_RANK], to[DF_ROWS * DF_TOP][DF_RANK];
#endif
#endif
} GlDraft;

#ifdef GL_METAL_CAPTURE
/* Driver command arguments in the same startup work allocation. Per-width
 * command ranges use the compiled program's layer order. Only the fields
 * depending on the current parent position are patched before submission. */
typedef struct {
    uint32_t x,y,z,w,u,v,m,n;
    float scale;
#ifdef GL_METAL_TREE
    uint32_t tree;
#endif
} MgArgs;
typedef struct { uint64_t x,y,z; uint32_t rows,width,aux; float eps,scalar; } MgNorm;
enum { MG_NODE_CAP = 23 * LAYERS + 8 };
typedef struct {
    void *icb;
    uint32_t count, projections, panels, quantized, local, global;
#ifdef GL_METAL_FFN_SG2
    uint32_t ffn_sg2;
#endif
#ifdef GL_METAL_KV_TILE
    uint32_t tiled_layers;
#endif
#ifdef GL_METAL_TREE_WIDE
    uint32_t tree_wide;
#endif
    uint32_t begin[LAYERS+1];
#ifdef GL_METAL_PROJECTION_READY
    uint32_t ffn[LAYERS];
#endif
    struct { uint32_t k,v,key,query,cache,attention,tap; } pos[LAYERS];
    union { GlProjection job; MgArgs args; MgNorm norm; uint64_t align[8]; } node[MG_NODE_CAP];
} GlMetalRecording;
#endif

typedef struct {
    SaltKvCache pool;
    SaltTextTokenProgram program;
    SaltTextTokenCell cells[CELL_CAP];
    uint32_t attention_end[LAYERS], layer_end[LAYERS], cursor;
    SaltTextPrefillScratch scratch;
    SaltTextPrefillPlan prefill;
    Matrix embedding, head;
    Layer layers[LAYERS];
    float final_gain[H], cosine[CONTEXT][DIM / 2], sine[CONTEXT][DIM / 2];
#ifdef GL_INT4
    /* Projection/attention work rows are not live KV. Layer i owns its
     * compact bytes until overwritten by the ordinary ring/position rules. */
    struct {
        uint16_t local[39][RING * KV];
        SaltFractionalBlock32 global[13][CONTEXT * KV / 32];
    } cached[2];
    float keys[CONTEXT * KV], values[CONTEXT * KV];
    int8_t codes[MAX_BATCH * F];
    int32_t sums[MAX_BATCH * F / 256];
    float scales[MAX_BATCH];
    uint64_t quantized_rows, global_rows, local_rows, visited;
    uint32_t gpu_vision, gpu_draft;
#if defined(GL_RESIDENT) && !defined(GL_CUDA_GRAPH)
    struct { size_t loaded; uint64_t load_ns; } resident;
#endif
#else
    float keys[KV_ROWS * KV], values[KV_ROWS * KV];
#endif
    float states[CONTEXT * H];
    union {
        float branches[CONTEXT * H];
        GlVisionScratch image;
#ifdef GL_METAL_CONTEXT
        /* The whole prompt plane retires at PREFILL completion. During
         * decode the low WINDOW rows serve verified features (n < WINDOW)
         * and narrow target residuals. Keep full absolute draft K/V above
         * that prefix; live target KV and tap features never alias it. */
        struct {
            float prefix[WINDOW * H];
            uint16_t keys[DF_LAYERS][CONTEXT * DF_KV], values[DF_LAYERS][CONTEXT * DF_KV];
        } decode;
#endif
    } phase;
    float norm[MAX_BATCH * H];
    float queries[MAX_BATCH * Q], gated[MAX_BATCH * Q], attention[MAX_BATCH * Q];
    float mlp[MAX_BATCH * F], up[MAX_BATCH * F], projected[MAX_BATCH * H];
    float logits[VOCAB];
    /* A single startup allocation covers the rolling layers and, when
     * admitted, the fixed output head. Embedding overlaps initial fill. */
    uint32_t embedding_row[GL_PACKED(H) / sizeof(uint32_t)];
    int retained_head;
#ifdef GL_METAL_EMBED_KEEP
    uint64_t embedding_load_ns;
#endif
#ifdef GL_METAL_BLOCK_IO
    int stream_fd;
#endif
    GlRotation rotation;
    GlDevice device;
    int tile, walk_rows, decoding;
    unsigned char *bank;
    size_t bank_bytes;
    const Matrix *matrix;
    const float *x;
    float *y;
    int workers, rows, errors[MAX_WORKERS];
    uint64_t limit, generation, prefill_ns, decode_ns;
    int prompt[CONTEXT], output[MAX_OUTPUT];
    int count, cap, selected, token, batch, start, position, layer;
    const int *ids;
    int assisted, drafting, verifying;
    size_t work_bytes;
#ifdef GL_CUDA_GRAPH
    struct {
        void *graph[DF_ROWS];
        struct GlEdge { void *owner; int layer; } edge[LAYERS * RANGE_CAP + 1];
        float scale;
        int target_readers, draft_readers, split;
        int status, host_error, ready;
#ifdef GL_RESIDENT
        uint32_t captured_layers[DF_ROWS];
        size_t loaded;
        uint64_t load_ns;
#endif
        uint64_t launches, waits[3], visits[3], head_begin;
        uint32_t nodes[DF_ROWS], forks[DF_ROWS], projections[DF_ROWS], encoding;
#ifdef GL_INT4
        struct { uint32_t quantized, local, global; } captured[DF_ROWS];
#endif
    } cuda;
#endif
#ifdef GL_METAL_GRAPH
    struct {
        void *ready_event, *done_event, *command, *encoder, *scope;
#ifdef GL_METAL_FILE_RESIDENT
        void *file_set;
        unsigned file_requested;
#endif
#ifdef GL_METAL_DECODE_IO
        const int *target_fds; /* Borrowed from main for the serving lifetime. */
#endif
        uint64_t epoch;
        uint32_t status, ready, layers;
#ifdef GL_METAL_CAPTURE
        GlMetalRecording width[DF_RECORDINGS], *record;
#ifdef GL_METAL_TREE
        GlDraftTree tree;
#endif
        void *indirect;
#endif
        float scale;
        struct {
            uint32_t submissions[3], completions[3], visits[3];
            uint32_t received, released, panels, draft_panels, dispatches, replays;
#ifdef GL_METAL_GLOBAL_LINEAR
            uint32_t global_linear;
#endif
#ifdef GL_METAL_LOCAL_DIRECT
            uint32_t local_direct;
#endif
#ifdef GL_METAL_FFN_SG2
            uint32_t ffn_sg2;
#endif
#ifdef GL_METAL_PACKED_DECODE
            uint32_t compact_rows;
#ifdef GL_METAL_KV_TILE
            uint32_t tiled_layers;
#endif
#ifdef GL_METAL_TREE_WIDE
            uint32_t tree_wide;
#endif
#endif
#ifdef GL_METAL_TARGET_KEEP
            uint32_t fixed_visits[2];
#ifdef GL_METAL_PROJECTION_READY
            uint32_t attention_early[2], ffn_waits[2];
#endif
#ifdef GL_METAL_EMBED_KEEP
            uint32_t embedding_rows[2], embedding_reads;
#endif
#endif
#ifdef GL_METAL_READER_READY
            uint32_t ahead, wait_calls;
#endif
        } stats;
    } metal;
#endif
    GlVision vision;
#ifdef GL_SESSION_V1
    struct {
        int dir, turns, effort, stream;
        unsigned char compatibility[32];
    } session;
#endif
    GlDraft draft[];
} Glimmer;
#ifdef GL_LONG_CUDA
#include "long_cuda.h"
#else
#define GL_POSITIONS CONTEXT
#define GL_IMAGE_SIDE VI_SIDE
#define GL_PROMPT(g) ((g)->prompt)
#define GL_IMAGE_RGB(g) ((g)->phase.image.rgb)
#define GL_STATE_BYTES(g) (sizeof (g)->cached)
#define GL_RESIDENT_GB 20
#endif

#define HEAD_BYTES GL_PACKED((size_t)VOCAB * H)
#define LAYER_BYTES GL_PACKED((size_t)H * (3 * Q + 2 * KV + 3 * F))
#if defined(GL_INT4) && defined(GL_RESIDENT)
#define GL_TARGET_BYTES (LAYERS * LAYER_BYTES + 2 * HEAD_BYTES)
#define GL_BOOK_BYTES ((size_t)VOCAB * DF_RANK * sizeof(uint16_t))
#define GL_ASSISTANT_BYTES (GL_PACKED((size_t)H * DF_INPUT) + 2 * GL_BOOK_BYTES + \
    DF_LAYERS * (GL_PACKED((size_t)H * (2 * Q + 2 * DF_KV + 3 * F)) + 4u * DF_COEF * H))
#endif
#ifdef GL_METAL_BLOCK_IO
/* Three 4 KiB alignment allowances fit inside the 16 KiB rounding of
 * the original three-bank allocation with its retained head. */
#define GL_IO_BLOCK 4096u
#define ROLLING_BYTES (BANKS * (LAYER_BYTES + GL_IO_BLOCK))
#else
#define ROLLING_BYTES (BANKS * LAYER_BYTES)
#endif
#define WEIGHT_BYTES (ROLLING_BYTES + HEAD_BYTES)
#ifdef GL_METAL_DRAFT_KEEP
#if !defined(GL_METAL_GRAPH) || defined(GL_RESIDENT) || GL_METAL_DRAFT_KEEP < 1 || GL_METAL_DRAFT_KEEP > 5
#error "Draft retention requires rotating Metal INT4"
#endif
#if GL_METAL_DRAFT_KEEP == 5
#if !defined(GL_METAL_EMBED_VALUES) || !defined(GL_METAL_CAPTURE) || !defined(GL_METAL_SHARED_HINTS)
#error "All five draft layers require the full-embedding shared Metal rotation profile"
#endif
#define GL_METAL_DRAFT_FIXED 1
#endif
#define GL_DRAFT_PREFIX GL_METAL_DRAFT_KEEP
#define GL_DRAFT_KEEP_BYTES (GL_DRAFT_PREFIX * DF_LAYER_BYTES + GL_PACKED((size_t)H * DF_INPUT))
#else
#define GL_DRAFT_PREFIX 0
#define GL_DRAFT_KEEP_BYTES ((size_t)0)
#endif
#define GL_DRAFT_STREAM (DF_LAYERS - GL_DRAFT_PREFIX)
#define GL_TARGET_KEEP_BYTES ((size_t)GL_KEEP_COUNT * LAYER_BYTES)
/* Embeddings follow the retained assistant. The fixed target range stays
 * last, so its existing relative Metal offsets and rotation map still apply. */
#ifdef GL_METAL_EMBED_VALUES
#define GL_EMBED_BYTES HEAD_BYTES
#elif defined(GL_METAL_EMBED_KEEP)
#define GL_EMBED_BYTES (2 * GL_META((size_t)VOCAB * H))
#else
#define GL_EMBED_BYTES ((size_t)0)
#endif
#define GL_EMBED_OFFSET(assisted) (WEIGHT_BYTES + ((assisted) ? GL_DRAFT_KEEP_BYTES : 0))
#ifdef GL_METAL_FILE_KEEP
#define GL_BANK_BYTES(assisted) (GL_EMBED_OFFSET(assisted) + GL_EMBED_BYTES)
/* Charge both partial pages per run even when two views share an edge. */
#define GL_FILE_CHARGE(page) (GL_TARGET_KEEP_BYTES + 2u * GL_FILE_RUNS * GL_KEEP_COUNT * (size_t)(page))
int gl_file_view(Glimmer *g, GlFileRun *run, Source src, size_t bytes);
void gl_file_close(GlRotation *r);
#else
#define GL_BANK_BYTES(assisted) (GL_EMBED_OFFSET(assisted) + GL_EMBED_BYTES + GL_TARGET_KEEP_BYTES)
#endif
#ifdef __cplusplus
extern "C" {
#endif
#if defined(GL_METAL) || defined(GL_CUDA)
int gl_projection(const Glimmer *g, const Matrix *m, const float *x, float *y,
                  int batch, int stream, GlProjection *d);
#endif
#ifdef GL_DRAFT_WALK
#ifdef GL_INT4
#define DF_LAYER_BYTES (GL_PACKED((size_t)H * (2 * Q + 2 * DF_KV + 3 * F)) + 4u * DF_COEF * H)
#else
#define DF_LAYER_BYTES ((size_t)H * (2 * DF_COEF + 2 * Q + 2 * DF_KV + 3 * F) / 16u * 9u)
#ifdef GL_RESIDENT
#define GL_TARGET_BYTES (LAYERS * LAYER_BYTES + 2 * HEAD_BYTES)
#define GL_BOOK_BYTES ((size_t)VOCAB * DF_RANK * sizeof(uint16_t))
#define GL_ASSISTANT_BYTES (DF_LAYERS * DF_LAYER_BYTES + (size_t)H * DF_INPUT / 16 * 9 + 2 * GL_BOOK_BYTES)
#endif
#endif
int gl_draft_rotation_init(Glimmer *g);
int gl_draft_rotation_begin(Glimmer *g);
#endif
#ifdef GL_CUDA_GRAPH
int gl_graph_pageable(void);
int gl_map_target(Glimmer *g, size_t page, size_t *planned);
void gl_unmap_target(GlRotation *r);
int gl_graph_prepare(Glimmer *g, size_t size, size_t tail);
void gl_graph_close(Glimmer *g);
int gl_graph_cell(Glimmer *g, const SaltTextTokenCell *cell);
int gl_graph_propose(Glimmer *g, int rows);
#endif
#ifdef GL_METAL_GRAPH
#ifdef GL_METAL_READER_READY
int gl_metal_loaded(void *context, int layer);
#ifdef GL_METAL_PROJECTION_READY
void gl_metal_attention_loaded(void *context, int layer);
#endif
#endif
#ifdef GL_METAL_DECODE_IO
int gl_metal_stream(const Glimmer *g, int on);
#endif
int gl_metal_request(void *context);
int gl_metal_prepare(Glimmer *g);
int gl_metal_cell(Glimmer *g, const SaltTextTokenCell *cell);
int gl_metal_propose(Glimmer *g, int rows);
void gl_metal_close(Glimmer *g);
#endif
Glimmer *gl_allocate(size_t bank_bytes, size_t *planned, uint64_t limit);
void gl_free(Glimmer *g);
int gl_rotation_init(Glimmer *g, size_t stride);
void gl_rotation_close(GlRotation *r);
int gl_rotation_begin(GlRotation *r, int decoding);
int gl_rotation_enter(GlRotation *r, int layer, int decoding);
int gl_rotation_leave(GlRotation *r, int layer);
int gl_read(Source s, size_t offset, void *dst, size_t bytes);
int gl_memory(const Glimmer *g, SaltMemSnapshot *m);
void gl_image_add_position(const uint16_t *table, float *out, int t, int height, int width);
int gl_image_encode(Glimmer *g);
int gl_compile(Glimmer *g);
int gl_generate(void *context);
int gl_dflash_window_start(int prompt, int cap);
int gl_dflash_propose(Glimmer *g, int rows);
int gl_dflash_resolve(Glimmer *g, int rows, int *out);
#ifdef GL_METAL_TREE
static inline int gl_tree_eligible(int position, int depth) {
    return depth == DF_ROWS && position >= 0 && position <= CONTEXT - DF_NODES &&
           position % RING <= RING - DF_NODES;
}
int gl_tree_expand(Glimmer *g);
#endif
#ifdef GL_BF16_C99
void gl_bf16_head(const float *q, const float *keys, const float *values,
                  int capacity, int pos, float scale, float *out);
#endif
int gl_operation(Glimmer *g, const SaltTextTokenCell *cell);
#ifdef __cplusplus
}
#endif

#endif
