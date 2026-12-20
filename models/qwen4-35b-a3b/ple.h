/* Qwen4 model-owned n-gram row selection; no weight copy or allocation. */
#ifndef SALT_QWEN4_PLE_H
#define SALT_QWEN4_PLE_H

#include "bin.h"


#define Q4_PLE_STREAMS 4u
#define Q4_PLE_WIDTH 2048u
#define Q4_PLE_HYPER_WIDTH (Q4_PLE_STREAMS * Q4_PLE_WIDTH)
#define Q4_PLE_CONV_TAPS 4u
#define Q4_PLE_DILATION 3u
#define Q4_PLE_CONV_HISTORY ((Q4_PLE_CONV_TAPS - 1u) * Q4_PLE_DILATION)

/* BF16 norms read from the original bin into a caller-owned fixed seat. */
typedef struct Q4PleGateSeat {
    unsigned char key_weight[Q4_PLE_HYPER_WIDTH * 2u];
    unsigned char query_weight[Q4_PLE_HYPER_WIDTH * 2u];
} Q4PleGateSeat;

/* Nine previous normalized 8192-wide rows, oldest at head. One session-owned
 * state seat and one tentative update seat are allocated at engine startup. */
typedef struct Q4PleConvHistory {
    float row[Q4_PLE_CONV_HISTORY][Q4_PLE_HYPER_WIDTH];
    uint32_t head;
    uint64_t step;
} Q4PleConvHistory;

/* Borrow the canonical row range without copying the convolution history.
 * The session owns the rows and supplies the committed head/step. */
typedef struct Q4PleConvView {
    const float (*row)[Q4_PLE_HYPER_WIDTH];
    uint32_t head;
    uint64_t step;
} Q4PleConvView;

typedef struct Q4PleConvSeat {
    unsigned char norm[Q4_PLE_HYPER_WIDTH * 2u];
    unsigned char conv[Q4_PLE_HYPER_WIDTH * Q4_PLE_CONV_TAPS * 2u];
} Q4PleConvSeat;

/* Only the new row is tentative; do not copy the entire recurrent state. */
typedef struct Q4PleConvUpdate {
    float normalized[Q4_PLE_HYPER_WIDTH];
    uint32_t head;
    uint64_t step;
} Q4PleConvUpdate;

/* Immutable initialization-derived hash inputs, source-bound to all 16
 * affine-Q4 tables in the authenticated bin. No separate table/index. */
typedef struct Q4PleHashPlan {
    uint64_t multiplier[3];
    uint64_t table_rows[Q4_PLE_TABLES];
    uint32_t vocabulary, eos_token;
} Q4PleHashPlan;

/* Two-token context retained across PREFILL chunks and DECODE steps. */
typedef struct Q4PleHistory {
    uint32_t previous, before_previous;
} Q4PleHistory;

int q4_ple_hash_plan_init(const Q4BinTextConfig *config,
                          const Q4BinSourceBook *book, Q4PleHashPlan *out);
void q4_ple_history_reset(const Q4PleHashPlan *plan, Q4PleHistory *history);
/* Compute indices in individual original tables, not concatenated offsets.
 * On refusal, rows and history are unchanged. This is only PLE address
 * selection; the original-bin row loader is q4_bin_read_ple_rows(). */
int q4_ple_hash_step(const Q4PleHashPlan *plan, Q4PleHistory *history,
                      uint32_t token, uint64_t rows[Q4_PLE_TABLES]);
/* One token's actual PLE embedding from 16 selected original-bin rows.
 * Caller provides fixed seats and a 2048-float output, both admitted at
 * initiation. No table residency, heap allocation, or alternate Q4 math.
 * History/output publish only after all selected bin reads succeed; seats
 * may be partially written on I/O failure and must not be consumed then. */
int q4_ple_decode_token(const Q4Bin *bin, const Q4BinSourceBook *book,
                         const Q4PleHashPlan *plan, Q4PleHistory *history,
                         uint32_t token, Q4PleRowSeat seats[Q4_PLE_TABLES],
                         float *embedding, size_t embedding_floats);
/* Grouped norms, signed-sqrt dot gate and sigmoid-weighted value. The
 * subsequent depthwise causal convolution remains a separate operation.
 * All inputs/output/weight seats must be disjoint and initialization-owned. */
int q4_ple_gate_token(const Q4Bin *bin, const Q4BinTextConfig *config,
                       const Q4BinSourceBook *book,
                       const float *key, size_t key_floats,
                       const float *query, size_t query_floats,
                       const float *value, size_t value_floats,
                       Q4PleGateSeat *seat,
                       float *gated, size_t gated_floats);
int q4_ple_conv_step_view(const Q4Bin *bin, const Q4BinTextConfig *config,
                          const Q4BinSourceBook *book,
                          const float *gated, size_t gated_floats,
                          const Q4PleConvView *history,
                          Q4PleConvSeat *seat, Q4PleConvUpdate *update,
                          float *output, size_t output_floats);
typedef struct Q4PleLayerSeat {
    Q4PleGateSeat gate;
    Q4PleConvSeat conv;
    Q4PleConvUpdate update;
    Q4PleHistory parent_hash, next_hash;
    uint32_t ready;
    float gated[Q4_PLE_HYPER_WIDTH];
} Q4PleLayerSeat;
#endif
