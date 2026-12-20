/* One-bin, model-owned source-span reader. No weight allocation or copying. */
#ifndef SALT_QWEN4_BIN_H
#define SALT_QWEN4_BIN_H

#include <stddef.h>
#include <stdint.h>
#include "salt/tokenizer.h"

struct JDoc;
typedef struct Q4Bin {
    int fd;                 /* retained duplicate of caller-authenticated FD */
    uint64_t bytes;
    uint64_t payload_end;
    char *directory_bytes;  /* initialization-owned, at most 1 MiB */
    struct JDoc *directory;
} Q4Bin;

typedef enum Q4TensorDtype {
    Q4_TENSOR_BF16 = 2,
    Q4_TENSOR_U32 = 4
} Q4TensorDtype;

typedef struct Q4BinTensor {
    uint64_t offset;         /* absolute byte position in the one bin */
    uint64_t bytes;
    uint64_t shape[8];
    unsigned rank;
    Q4TensorDtype dtype;
    /* Optional aligned destination assigned at boot. The source offset is
     * always absolute; the pointer is usable only while its bank is READY. */
    unsigned char *data;
} Q4BinTensor;

typedef struct Q4BinAffine {
    Q4BinTensor values, scales, biases; /* original spans in the same bin */
} Q4BinAffine;

#define Q4_TEXT_LAYERS 40u
#define Q4_ROUTED_EXPERTS 256u
#define Q4_EXPERT_PROJECTIONS 3u /* gate, up, down */
#define Q4_PLE_TABLES 16u

/* Checked model geometry read from config.json inside the same authenticated
 * bin at initialization. An adapter must not silently apply Qwen3.x defaults
 * to the different Qwen4 attention/recurrent and PLE program. */
typedef struct Q4BinTextConfig {
    uint32_t hidden, vocabulary, layers, attention_heads, kv_heads, head_dim;
    uint32_t experts, topk, expert_intermediate;
    uint32_t linear_key_heads, linear_value_heads;
    uint32_t linear_key_dim, linear_value_dim, conv_kernel;
    uint32_t full_interval, ple_layer;
    uint32_t eos_token, ngram_size, heads_per_ngram, ngram_vocab_base;
    uint32_t ple_embed_dim, seed;
    uint32_t hc_count, ple_conv_kernel;
    uint32_t indexer_kv_heads, indexer_head_dim;
    uint32_t indexer_n_heads, indexer_budget, indexer_compress_ratio;
    uint32_t rotary_dim, max_position;
    float rope_theta;
    float rms_norm_eps; /* checked against the authenticated bin config */
    unsigned char full_attention[Q4_TEXT_LAYERS];
} Q4BinTextConfig;

/* Within one preallocated expert seat: projection then weight/scales/biases.
 * Relative offsets only. The same fixed layout applies to every routed layer. */
typedef struct Q4ExpertSeatSegment {
    uint64_t offset, bytes;
} Q4ExpertSeatSegment;

/* Model-only source positions for the non-expert block operators. No tensor
 * payloads or secondary source index; each descriptor is in the same bin. */
typedef struct Q4HyperSource {
    Q4BinTensor norm;
    Q4BinAffine mix_up, mix_down;
} Q4HyperSource;

typedef struct Q4AttentionSource {
    Q4BinAffine q, k, v, output, index_qk;
    Q4BinTensor q_norm, k_norm, index_q_norm, index_k_norm;
} Q4AttentionSource;

typedef struct Q4DeltaSource {
    Q4BinAffine a, b, qkv, z, output;
    Q4BinTensor a_log, dt_bias, conv, norm;
} Q4DeltaSource;

typedef struct Q4PleBlockSource {
    Q4BinAffine key, value;
    Q4BinTensor conv, norm_conv, norm_key, norm_query;
} Q4PleBlockSource;

typedef struct Q4TrunkLayerSource {
    Q4HyperSource attention_hyper, mlp_hyper;
    Q4BinTensor router;
    Q4BinAffine shared_gate, shared_up, shared_down, shared_expert_gate;
    Q4AttentionSource attention;
    Q4DeltaSource delta;
    Q4PleBlockSource ple; /* present only on the configured PLE layer */
} Q4TrunkLayerSource;

/* Source descriptors only, fixed before execution. No cache, arena, residency
 * decision or weight payload is duplicated in this model-owned book. The PLE
 * table bytes are source extent, not a permitted resident allocation. */
typedef struct Q4BinSourceBook {
    Q4BinAffine layer[Q4_TEXT_LAYERS][Q4_EXPERT_PROJECTIONS];
    Q4BinAffine embedding, head, ple[Q4_PLE_TABLES];
    Q4HyperSource final_hyper;
    Q4TrunkLayerSource trunk[Q4_TEXT_LAYERS];
    Q4ExpertSeatSegment expert_seat[Q4_EXPERT_PROJECTIONS][3];
    uint64_t expert_bytes, layer_bytes, ple_source_bytes, text_source_bytes;
    uint64_t tokenizer_source_bytes; /* input span; not a resident allocation */
} Q4BinSourceBook;

/* Initialization-only census of ORIGINAL bin source extents, not RSS or a
 * resident-weight plan. Never materializes tensors or retains a second index. */
typedef struct Q4BinSourceCensus {
    uint64_t expert_bytes, ple_bytes, vision_bytes, text_bytes;
    uint32_t tensors;
} Q4BinSourceCensus;

/* One selected 128-column PLE row: original packed Q4 + two BF16 affine
 * groups. These are caller-owned seats, not another copy of a PLE table. */
typedef struct Q4PleRowSeat {
    uint32_t values[16];
    uint16_t scales[2], biases[2];
} Q4PleRowSeat;

/* One selected token embedding row, not a resident vocabulary table. */
typedef struct Q4TokenRowSeat {
    uint32_t values[256];
    uint16_t scales[32], biases[32];
} Q4TokenRowSeat;

/* The caller authenticates the immutable bin at materialization and verifies
 * its host-local receipt at startup. This reader checks shape and bounds only.
 * A successful open is NOT a payload-hash verification. */
int q4_bin_read_mapped(const Q4Bin *, uint64_t, size_t, unsigned char *);
int q4_bin_open(Q4Bin *bin, int authenticated_fd);
/* Initialization-only, bounded config read. Rejects a changed model workshape
 * before any weight seat, state arena or execution program is admitted. */
int q4_bin_text_config_init(const Q4Bin *bin, Q4BinTextConfig *out);
int q4_bin_span(const Q4Bin *bin, const char *name,
                uint64_t *offset, uint64_t *bytes);
/* Initialization only: resolve the embedded source index against the shard
 * header, returning the original tensor bytes' position in this same FD.
 * Neither index nor tensor payload remains copied after this call. */
int q4_bin_tensor(const Q4Bin *bin, const char *name, Q4BinTensor *tensor);
/* Select one contiguous first-axis row after initialization-time binding.
 * Returns its original bin span; never reads or copies the payload. */
int q4_bin_row_span(const Q4Bin *bin, const Q4BinTensor *tensor,
                    uint64_t row, uint64_t *offset, uint64_t *bytes);
/* Read one bound BF16 vector into a caller-owned fixed seat. Never allocate
 * or materialize any larger tensor/table. Raw bytes are little-endian. */
int q4_bin_read_bf16_vector(const Q4Bin *bin, const Q4BinTensor *source,
                            uint32_t elements, unsigned char *raw,
                            size_t capacity_bytes);
/* One checked BF16 matrix row from the authenticated bin into a fixed seat. */
int q4_bin_read_bf16_row(const Q4Bin *bin, const Q4BinTensor *source,
                          uint32_t row, uint32_t columns,
                          void *raw, size_t capacity_bytes);
/* Initialization only: bind all three MLX affine-Q4 components at their
 * original bin offsets. Geometry is logical [rows, columns], group size 64.
 * No dequantization, payload copy, or runtime resource policy is installed. */
int q4_bin_affine_q4(const Q4Bin *bin, const char *base,
                     uint64_t rows, uint64_t columns, Q4BinAffine *out);
/* Initialization-only routed FFN binding: validate the original fused
 * [experts, rows, packed columns] MLX affine triplet in this same bin. */
int q4_bin_affine_q4_experts(const Q4Bin *bin, const char *base,
                             uint64_t experts, uint64_t rows,
                             uint64_t columns, Q4BinAffine *out);
/* Select one expert's three original spans without splitting or copying the
 * weight payload. The returned descriptors have ordinary 2-D affine shape. */
int q4_bin_affine_q4_expert(const Q4Bin *bin, const Q4BinAffine *whole,
                            uint64_t expert, Q4BinAffine *out);
/* Select one token-dependent PLE/embedding row as three original-bin spans.
 * The model supplies the exact row index; this function does not hash tokens
 * or read, dequantize or retain table payloads. */
int q4_bin_affine_q4_row(const Q4Bin *bin, const Q4BinAffine *whole,
                         uint64_t row, Q4BinAffine *out);
/* Initialization: validate all routed layers, embeddings/head and PLE tables
 * against the authenticated bin, then publish immutable source descriptors.
 * This does not allocate a weight arena or license full-table residency. */
int q4_bin_source_book_init(const Q4Bin *bin, Q4BinSourceBook *out);
/* Pinned tokenizer's C JSON parser allocation upper bound: input + all
 * count-pass growth allocations (even if freed pages remain resident) +
 * the simultaneous real-pass pool. Only valid for the authenticated source. */
int q4_bin_tokenizer_parse_reserve(uint64_t source_bytes, uint64_t *out);
/* Minimum payload for retained tokenizer tables and simultaneous merge strings
 * in the pinned source; malloc metadata/rounding belongs in process overhead. */
int q4_bin_tokenizer_table_reserve(uint64_t source_bytes, uint64_t *out);
/* Bind all non-expert per-layer source spans into the SAME source book.
 * Called by q4_bin_source_book_init before publishing its descriptors. */
int q4_bin_trunk_bind(const Q4Bin *bin, const Q4BinTextConfig *config,
                       Q4BinSourceBook *book);
int q4_bin_source_census(const Q4Bin *bin, Q4BinSourceCensus *out);
/* Copy only the 16 token-selected rows from the authenticated bin into
 * caller-preallocated seats. All row IDs are validated before the first read;
 * on I/O failure the caller must not publish the partially written seats.
 * The n-gram hash/row IDs are model semantics supplied by the caller. */
int q4_bin_read_ple_rows(const Q4Bin *bin, const Q4BinSourceBook *source,
                         const uint64_t rows[Q4_PLE_TABLES],
                         Q4PleRowSeat seats[Q4_PLE_TABLES]);
/* Read one model.embed_tokens affine-Q4 row into a caller-owned fixed seat.
 * On I/O failure the seat may be partial and must not be published. */
int q4_bin_read_embedding_row(const Q4Bin *bin,
                               const Q4BinSourceBook *source,
                               uint32_t token, Q4TokenRowSeat *seat);
int q4_bin_read_tensor(const Q4Bin *bin, const Q4BinTensor *tensor,
                       void *seat, size_t bytes);
int q4_bin_read_slice(const Q4Bin *bin, uint64_t offset, size_t bytes,
                      unsigned char *dst);
/* Checked contiguous 2-D affine row slice. Source remains in the original
 * authenticated bin; caller supplies three boot-owned, bounded seats.
 * Failure can partially write seats but never publishes computation. */
int q4_bin_read_affine_rows(const Q4Bin *bin, const Q4BinAffine *source,
                            uint32_t first, uint32_t count,
                            void *values, size_t value_capacity,
                            void *scales, size_t scale_capacity,
                            void *biases, size_t bias_capacity);
/* Move one selected expert's original affine-Q4 bytes directly from the
 * authenticated bin into a caller-preallocated seat in the planned arena.
 * No allocation, repacking, dequantization or second weight artifact. The
 * caller owns seat readiness and must not publish a partially read seat. */
int q4_bin_read_expert(const Q4Bin *bin, const Q4BinSourceBook *source,
                       uint32_t layer, uint32_t expert,
                       void *seat, size_t seat_capacity);
/* Same fragments, directly into their boot-bound PREFILL component rows. */
int q4_bin_read_bank_expert(const Q4Bin *bin, const Q4BinSourceBook *source,
                            uint32_t layer, uint32_t expert);
/* Read one layer's source-contiguous expert components directly into the
 * existing fixed bank seats; no staging payload or second expert arena. */
int q4_bin_read_expert_layer(const Q4Bin *bin,
                             const Q4BinSourceBook *source, uint32_t layer,
                             void *bank, size_t bank_capacity,
                             uint64_t process_limit_bytes);
/* Fixed, disjoint 16-expert-aligned slice of the same layer bank. The
 * initiation-owned rotation workers may read slices concurrently. */
int q4_bin_read_expert_layer_range(const Q4Bin *bin,
                             const Q4BinSourceBook *source, uint32_t layer,
                             void *bank, size_t bank_capacity,
                             uint64_t process_limit_bytes,
                             uint32_t first_expert, uint32_t end_expert);
/* Initialization only: existing Salt BPE implementation, no extracted file. */
int q4_bin_load_tokenizer(const Q4Bin *bin, SaltTokenizer *tokenizer);
void q4_bin_close(Q4Bin *bin);

#endif
