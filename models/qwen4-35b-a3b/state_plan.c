#include "state_plan.h"
#include "delta_recurrent.h"

#include <stdint.h>
#include <string.h>

static int disjoint(const void *a, size_t an, const void *b, size_t bn) {
    uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    if (!a || !b || x > UINTPTR_MAX - an || y > UINTPTR_MAX - bn)
        return 0;
    return x + an <= y || y + bn <= x;
}

static int mul(uint64_t a, uint64_t b, uint64_t *out) {
    if (b && a > UINT64_MAX / b) return -1;
    *out = a * b;
    return 0;
}

static int append(uint64_t *end, uint64_t bytes) {
    if (!bytes || bytes > UINT64_MAX - *end) return -1;
    *end += bytes;
    return 0;
}

int q4_state_plan_init(const Q4BinTextConfig *c, uint32_t context,
                       Q4StatePlan *out) {
    Q4StatePlan plan = {0};
    uint64_t index_width, conv_width, matrix, full_bytes = 0;
    uint64_t linear_bytes = 0, kv_rows_bytes, index_rows_bytes;
    uint64_t matrix_bytes, conv_bytes;
    uint64_t ple_rows_bytes, history_bytes, total = 0;
    unsigned full = 0;
    if (!c || !out || !context || c->layers != Q4_TEXT_LAYERS ||
        c->hidden != 2048u || c->kv_heads != 2u || c->head_dim != 256u ||
        c->linear_key_heads != 16u || c->linear_value_heads != 32u ||
        c->linear_key_dim != 128u || c->linear_value_dim != 128u ||
        c->conv_kernel != 4u || c->indexer_kv_heads != 1u ||
        c->indexer_head_dim != 128u || c->hc_count != 4u ||
        c->ple_conv_kernel != 4u || c->ngram_size != 3u ||
        c->ple_layer != 2u || c->ple_embed_dim != c->hidden)
        return -1;
    /* QSA stores unpooled raw index keys in addition to K and V. The
     * DeltaNet matrix has one K×V plane per VALUE head; its convolution
     * retains kernel-1 Q/K/V rows, not a second full context. */
    index_width = (uint64_t)c->indexer_kv_heads * c->indexer_head_dim;
    conv_width = 2u * (uint64_t)c->linear_key_heads * c->linear_key_dim +
                 (uint64_t)c->linear_value_heads * c->linear_value_dim;
    matrix = (uint64_t)c->linear_value_heads * c->linear_key_dim *
             c->linear_value_dim;
    if (mul((uint64_t)context * c->kv_heads * c->head_dim,
            sizeof(float), &kv_rows_bytes) ||
        mul((uint64_t)context * index_width, sizeof(float),
            &index_rows_bytes) ||
        mul(matrix, sizeof(float), &matrix_bytes) ||
        mul((c->conv_kernel - 1u) * conv_width, sizeof(float),
            &conv_bytes) ||
        append(&full_bytes, kv_rows_bytes) ||
        append(&full_bytes, kv_rows_bytes) ||
        append(&full_bytes, index_rows_bytes) ||
        append(&linear_bytes, matrix_bytes) ||
        append(&linear_bytes, conv_bytes) ||
        mul((uint64_t)(c->ple_conv_kernel - 1u) * c->ngram_size *
            c->hc_count * c->hidden, sizeof(float), &ple_rows_bytes) ||
        mul(c->ngram_size - 1u, sizeof(uint32_t), &history_bytes))
        return -1;
    plan.context = context;
    for (uint32_t layer = 0; layer < Q4_TEXT_LAYERS; layer++) {
        uint64_t bytes;
        if (c->full_attention[layer] != ((layer + 1u) % 4u == 0u))
            return -1;
        if (c->full_attention[layer]) {
            full++;
            plan.key_offset[layer] = total;
            plan.value_offset[layer] = total + kv_rows_bytes;
            plan.index_key_offset[layer] = total + 2u * kv_rows_bytes;
            plan.matrix_offset[layer] = UINT64_MAX;
            plan.conv_offset[layer] = UINT64_MAX;
        } else {
            plan.key_offset[layer] = UINT64_MAX;
            plan.value_offset[layer] = UINT64_MAX;
            plan.index_key_offset[layer] = UINT64_MAX;
            plan.matrix_offset[layer] = total;
            plan.conv_offset[layer] = total + matrix_bytes;
        }
        bytes = c->full_attention[layer] ? full_bytes : linear_bytes;
        plan.layer_offset[layer] = total;
        plan.layer_bytes[layer] = bytes;
        if (append(&total, bytes)) return -1;
    }
    if (full != 10u) return -1;
    plan.ple_conv_offset = total;
    if (append(&total, ple_rows_bytes)) return -1;
    plan.ple_head_offset = total;
    if (append(&total, sizeof(uint32_t))) return -1;
    plan.ple_step_offset = total;
    if (append(&total, sizeof(uint64_t))) return -1;
    plan.ple_conv_bytes = total - plan.ple_conv_offset;
    plan.ngram_history_offset = total;
    plan.ngram_history_bytes = history_bytes;
    if (append(&total, history_bytes)) return -1;
    plan.total_bytes = total;
    *out = plan;
    return 0;
}

int q4_state_full_history_view(const Q4StatePlan *plan, const void *state,
                               size_t state_bytes, uint32_t layer,
                               size_t committed_rows, const float **keys,
                               const float **values, const float **index_keys) {
    uint64_t base, kv_bytes, index_bytes, layer_bytes;
    if (!plan || !state || !keys || !values || !index_keys ||
        layer >= Q4_TEXT_LAYERS || !committed_rows ||
        committed_rows > plan->context || plan->total_bytes > state_bytes ||
        plan->key_offset[layer] == UINT64_MAX ||
        ((uintptr_t)state % sizeof(float))) return -1;
    base = plan->layer_offset[layer];
    layer_bytes = plan->layer_bytes[layer];
    kv_bytes = (uint64_t)plan->context * 512u * sizeof(float);
    index_bytes = (uint64_t)plan->context * 128u * sizeof(float);
    if (base > plan->total_bytes ||
        layer_bytes > plan->total_bytes - base ||
        kv_bytes > UINT64_MAX - base ||
        kv_bytes > UINT64_MAX - (base + kv_bytes) ||
        index_bytes > UINT64_MAX - (base + 2u * kv_bytes) ||
        plan->key_offset[layer] != base ||
        plan->value_offset[layer] != base + kv_bytes ||
        plan->index_key_offset[layer] != base + 2u * kv_bytes ||
        base + 2u * kv_bytes + index_bytes != base + layer_bytes)
        return -1;
    *keys = (const float *)((const unsigned char *)state + base);
    *values = (const float *)((const unsigned char *)state +
                              plan->value_offset[layer]);
    *index_keys = (const float *)((const unsigned char *)state +
                                  plan->index_key_offset[layer]);
    return 0;
}

int q4_state_full_row_write(const Q4StatePlan *plan, void *state,
                            size_t state_bytes, uint32_t layer,
                            uint32_t position,
                            const Q4AttentionFirstResult *tentative) {
    const float *keys, *values, *index_keys;
    unsigned char *base = (unsigned char *)state;
    if (!plan || !tentative || position >= plan->context ||
        plan->total_bytes > SIZE_MAX ||
        !disjoint(state, (size_t)plan->total_bytes,
                  tentative, sizeof *tentative) ||
        q4_state_full_history_view(plan, state, state_bytes, layer,
                                   (size_t)position + 1u,
                                   &keys, &values, &index_keys)) return -1;
    memcpy(base + plan->key_offset[layer] +
           (uint64_t)position * sizeof tentative->key,
           tentative->key, sizeof tentative->key);
    memcpy(base + plan->value_offset[layer] +
           (uint64_t)position * sizeof tentative->value,
           tentative->value, sizeof tentative->value);
    memcpy(base + plan->index_key_offset[layer] +
           (uint64_t)position * sizeof tentative->index_key,
           tentative->index_key, sizeof tentative->index_key);
    return 0;
}

int q4_state_linear_history_view(const Q4StatePlan *plan, const void *state,
                                 size_t state_bytes, uint32_t layer,
                                 const float **matrix,
                                 const Q4DeltaConvHistory **history) {
    const uint64_t matrix_bytes = (uint64_t)Q4_DELTA_MATRIX_FLOATS *
                                  sizeof(float);
    const uint64_t conv_bytes = sizeof(Q4DeltaConvHistory);
    uint64_t base;
    if (!plan || !state || !matrix || !history ||
        layer >= Q4_TEXT_LAYERS || !plan->context ||
        plan->total_bytes > state_bytes ||
        plan->matrix_offset[layer] == UINT64_MAX ||
        ((uintptr_t)state % sizeof(float))) return -1;
    base = plan->layer_offset[layer];
    if (base > plan->total_bytes ||
        matrix_bytes > plan->total_bytes - base ||
        conv_bytes > plan->total_bytes - base - matrix_bytes ||
        plan->layer_bytes[layer] != matrix_bytes + conv_bytes ||
        plan->matrix_offset[layer] != base ||
        plan->conv_offset[layer] != base + matrix_bytes)
        return -1;
    *matrix = (const float *)((const unsigned char *)state + base);
    *history = (const Q4DeltaConvHistory *)
        ((const unsigned char *)state + base + matrix_bytes);
    return 0;
}

int q4_state_linear_write(const Q4StatePlan *plan, void *state,
                          size_t state_bytes, uint32_t layer,
                          const float next_matrix[Q4_DELTA_MATRIX_FLOATS],
                          const Q4DeltaConvHistory *next_history) {
    const float *prior_matrix;
    const Q4DeltaConvHistory *prior_history;
    const size_t matrix_bytes = (size_t)Q4_DELTA_MATRIX_FLOATS * sizeof(float);
    if (!plan || plan->total_bytes > SIZE_MAX ||
        !disjoint(state, (size_t)plan->total_bytes,
                  next_matrix, matrix_bytes) ||
        !disjoint(state, (size_t)plan->total_bytes,
                  next_history, sizeof *next_history) ||
        !disjoint(next_matrix, matrix_bytes,
                  next_history, sizeof *next_history) ||
        q4_state_linear_history_view(plan, state, state_bytes, layer,
                                     &prior_matrix, &prior_history)) return -1;
    memcpy((void *)prior_matrix, next_matrix, matrix_bytes);
    memcpy((void *)prior_history, next_history, sizeof *next_history);
    return 0;
}

static int ple_metadata_valid(const Q4StatePlan *plan, const void *state,
                              size_t state_bytes) {
    const uint64_t rows = (uint64_t)Q4_PLE_CONV_HISTORY *
        Q4_PLE_HYPER_WIDTH * sizeof(float);
    return plan && state && plan->total_bytes <= state_bytes &&
        plan->ple_conv_offset <= plan->total_bytes &&
        rows <= plan->total_bytes - plan->ple_conv_offset &&
        plan->ple_head_offset == plan->ple_conv_offset + rows &&
        plan->ple_head_offset <= plan->total_bytes &&
        4u <= plan->total_bytes - plan->ple_head_offset &&
        plan->ple_step_offset == plan->ple_head_offset + 4u &&
        plan->ple_step_offset <= plan->total_bytes &&
        8u <= plan->total_bytes - plan->ple_step_offset &&
        plan->ngram_history_offset == plan->ple_step_offset + 8u &&
        plan->ple_conv_bytes == rows + 12u &&
        plan->ngram_history_bytes == 8u &&
        plan->ngram_history_offset <= plan->total_bytes &&
        8u <= plan->total_bytes - plan->ngram_history_offset &&
        plan->ngram_history_offset + 8u == plan->total_bytes;
}

static uint64_t load_le(const unsigned char *bytes, unsigned count) {
    uint64_t value = 0u;
    for (unsigned i = 0u; i < count; i++)
        value |= (uint64_t)bytes[i] << (i * 8u);
    return value;
}

static void store_le(unsigned char *bytes, uint64_t value, unsigned count) {
    for (unsigned i = 0u; i < count; i++)
        bytes[i] = (unsigned char)(value >> (i * 8u));
}

int q4_state_ple_metadata_read(const Q4StatePlan *plan, const void *state,
                               size_t state_bytes, Q4PleHistory *hash,
                               uint32_t *head, uint64_t *step) {
    const unsigned char *bytes = state;
    uint32_t found_head;
    uint64_t found_step;
    if (!ple_metadata_valid(plan, state, state_bytes) ||
        !disjoint(state, (size_t)plan->total_bytes, hash, sizeof *hash) ||
        !disjoint(state, (size_t)plan->total_bytes, head, sizeof *head) ||
        !disjoint(state, (size_t)plan->total_bytes, step, sizeof *step) ||
        !disjoint(hash, sizeof *hash, head, sizeof *head) ||
        !disjoint(hash, sizeof *hash, step, sizeof *step) ||
        !disjoint(head, sizeof *head, step, sizeof *step)) return -1;
    found_head = (uint32_t)load_le(bytes + plan->ple_head_offset, 4u);
    found_step = load_le(bytes + plan->ple_step_offset, 8u);
    if (found_head >= Q4_PLE_CONV_HISTORY || found_step == UINT64_MAX)
        return -1;
    hash->previous = (uint32_t)load_le(bytes + plan->ngram_history_offset, 4u);
    hash->before_previous = (uint32_t)load_le(
        bytes + plan->ngram_history_offset + 4u, 4u);
    *head = found_head;
    *step = found_step;
    return 0;
}

int q4_state_ple_history_view(const Q4StatePlan *plan, const void *state,
                              size_t state_bytes, Q4PleHistory *hash,
                              Q4PleConvView *view) {
    Q4PleHistory found_hash;
    uint32_t head;
    uint64_t step;
    if (!ple_metadata_valid(plan, state, state_bytes) ||
        plan->total_bytes > SIZE_MAX ||
        ((uintptr_t)state + plan->ple_conv_offset) % sizeof(float) ||
        !disjoint(state, (size_t)plan->total_bytes, hash, sizeof *hash) ||
        !disjoint(state, (size_t)plan->total_bytes, view, sizeof *view) ||
        !disjoint(hash, sizeof *hash, view, sizeof *view) ||
        q4_state_ple_metadata_read(plan, state, state_bytes, &found_hash,
                                    &head, &step)) return -1;
    view->row = (const float (*)[Q4_PLE_HYPER_WIDTH])
        ((const unsigned char *)state + plan->ple_conv_offset);
    view->head = head;
    view->step = step;
    *hash = found_hash;
    return 0;
}

int q4_state_ple_metadata_write(const Q4StatePlan *plan, void *state,
                                size_t state_bytes, const Q4PleHistory *hash,
                                uint32_t head, uint64_t step) {
    unsigned char *bytes = state;
    if (!ple_metadata_valid(plan, state, state_bytes) ||
        head >= Q4_PLE_CONV_HISTORY || step == UINT64_MAX ||
        !disjoint(state, (size_t)plan->total_bytes, hash, sizeof *hash))
        return -1;
    store_le(bytes + plan->ple_head_offset, head, 4u);
    store_le(bytes + plan->ple_step_offset, step, 8u);
    store_le(bytes + plan->ngram_history_offset, hash->previous, 4u);
    store_le(bytes + plan->ngram_history_offset + 4u,
             hash->before_previous, 4u);
    return 0;
}

int q4_state_ple_row_write(const Q4StatePlan *plan, void *state,
                           size_t state_bytes,
                           const Q4PleHistory *parent_hash,
                           const Q4PleHistory *next_hash,
                           const Q4PleConvUpdate *update) {
    unsigned char *bytes = state;
    uint32_t head;
    uint64_t step;
    const uint64_t row_bytes = (uint64_t)Q4_PLE_HYPER_WIDTH * sizeof(float);
    if (!ple_metadata_valid(plan, state, state_bytes) || !update ||
        !disjoint(state, (size_t)plan->total_bytes,
                  parent_hash, sizeof *parent_hash) ||
        !disjoint(state, (size_t)plan->total_bytes,
                  next_hash, sizeof *next_hash) ||
        !disjoint(state, (size_t)plan->total_bytes,
                  update, sizeof *update)) return -1;
    head = (uint32_t)load_le(bytes + plan->ple_head_offset, 4u);
    step = load_le(bytes + plan->ple_step_offset, 8u);
    if (head >= Q4_PLE_CONV_HISTORY || step == UINT64_MAX ||
        head != update->head || step != update->step ||
        parent_hash->previous !=
            (uint32_t)load_le(bytes + plan->ngram_history_offset, 4u) ||
        parent_hash->before_previous !=
            (uint32_t)load_le(bytes + plan->ngram_history_offset + 4u, 4u))
        return -1;
    memcpy(bytes + plan->ple_conv_offset + (uint64_t)head * row_bytes,
           update->normalized, (size_t)row_bytes);
    store_le(bytes + plan->ple_head_offset,
             (head + 1u) % Q4_PLE_CONV_HISTORY, 4u);
    store_le(bytes + plan->ple_step_offset, step + 1u, 8u);
    store_le(bytes + plan->ngram_history_offset, next_hash->previous, 4u);
    store_le(bytes + plan->ngram_history_offset + 4u,
             next_hash->before_previous, 4u);
    return 0;
}

int q4_state_token_commit(const Q4BinTextConfig *config,
                          const Q4StatePlan *plan, void *state,
                          size_t state_bytes, uint32_t *committed_position,
                          const Q4StateTokenTransition *transition) {
    Q4StatePlan expected;
    unsigned char *bytes = (unsigned char *)state;
    const Q4PleLayerSeat *ple;
    uint32_t position, head;
    uint64_t step;
    const uint64_t row_bytes = (uint64_t)Q4_PLE_HYPER_WIDTH * sizeof(float);
    if (!config || !plan || !state || !committed_position || !transition ||
        q4_state_plan_init(config, plan->context, &expected) ||
        memcmp(plan, &expected, sizeof expected) ||
        plan->total_bytes > SIZE_MAX || plan->total_bytes > state_bytes ||
        !disjoint(state, (size_t)plan->total_bytes,
                  committed_position, sizeof *committed_position) ||
        !disjoint(state, (size_t)plan->total_bytes,
                  transition, sizeof *transition) ||
        !disjoint(state, (size_t)plan->total_bytes, plan, sizeof *plan) ||
        !disjoint(committed_position, sizeof *committed_position,
                  transition, sizeof *transition) ||
        !disjoint(committed_position, sizeof *committed_position,
                  plan, sizeof *plan) ||
        ((uintptr_t)state % sizeof(float)) ||
        *committed_position >= plan->context ||
        transition->input_token_id >= config->vocabulary ||
        !ple_metadata_valid(plan, state, state_bytes)) return -1;
    position = *committed_position;
    ple = transition->ple;
    if (!disjoint(state, (size_t)plan->total_bytes, ple, sizeof *ple) ||
        !disjoint(committed_position, sizeof *committed_position,
                  ple, sizeof *ple) ||
        ple->ready != 1u ||
        ple->next_hash.previous != transition->input_token_id ||
        ple->next_hash.before_previous != ple->parent_hash.previous)
        return -1;
    head = (uint32_t)load_le(bytes + plan->ple_head_offset, 4u);
    step = load_le(bytes + plan->ple_step_offset, 8u);
    if (head >= Q4_PLE_CONV_HISTORY || step != (uint64_t)position ||
        ple->update.head != head || ple->update.step != step ||
        ple->parent_hash.previous !=
            (uint32_t)load_le(bytes + plan->ngram_history_offset, 4u) ||
        ple->parent_hash.before_previous !=
            (uint32_t)load_le(bytes + plan->ngram_history_offset + 4u, 4u))
        return -1;
    for (uint32_t layer = 0u; layer < Q4_TEXT_LAYERS; layer++) {
        if (config->full_attention[layer]) {
            const Q4AttentionFirstResult *row = transition->full[layer];
            if (transition->linear[layer] ||
                !disjoint(state, (size_t)plan->total_bytes,
                          row, sizeof *row) ||
                !disjoint(committed_position, sizeof *committed_position,
                          row, sizeof *row)) return -1;
        } else {
            const Q4DeltaStepSeat *next = transition->linear[layer];
            if (transition->full[layer] || !next ||
                !disjoint(state, (size_t)plan->total_bytes,
                          next->next_matrix, sizeof next->next_matrix) ||
                !disjoint(state, (size_t)plan->total_bytes,
                          &next->next_history, sizeof next->next_history) ||
                !disjoint(committed_position, sizeof *committed_position,
                          next, sizeof *next)) return -1;
        }
    }
    /* All refusal paths precede the first write. The reconstructed plan
     * fixes disjoint destinations and the validated source seats are outside
     * the canonical state. No allocation, weight read, or arithmetic here. */
    for (uint32_t layer = 0u; layer < Q4_TEXT_LAYERS; layer++) {
        if (config->full_attention[layer]) {
            const Q4AttentionFirstResult *row = transition->full[layer];
            memcpy(bytes + plan->key_offset[layer] +
                   (uint64_t)position * sizeof row->key,
                   row->key, sizeof row->key);
            memcpy(bytes + plan->value_offset[layer] +
                   (uint64_t)position * sizeof row->value,
                   row->value, sizeof row->value);
            memcpy(bytes + plan->index_key_offset[layer] +
                   (uint64_t)position * sizeof row->index_key,
                   row->index_key, sizeof row->index_key);
        } else {
            const Q4DeltaStepSeat *next = transition->linear[layer];
            memcpy(bytes + plan->matrix_offset[layer],
                   next->next_matrix, sizeof next->next_matrix);
            memcpy(bytes + plan->conv_offset[layer],
                   &next->next_history, sizeof next->next_history);
        }
    }
    memcpy(bytes + plan->ple_conv_offset + (uint64_t)head * row_bytes,
           ple->update.normalized, (size_t)row_bytes);
    store_le(bytes + plan->ple_head_offset,
             (head + 1u) % Q4_PLE_CONV_HISTORY, 4u);
    store_le(bytes + plan->ple_step_offset, step + 1u, 8u);
    store_le(bytes + plan->ngram_history_offset,
             ple->next_hash.previous, 4u);
    store_le(bytes + plan->ngram_history_offset + 4u,
             ple->next_hash.before_previous, 4u);
    *committed_position = position + 1u;
    return 0;
}
