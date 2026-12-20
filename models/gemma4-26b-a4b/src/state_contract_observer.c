#include "state_contract_observer.h"
#include "sha256.h"

#include <float.h>
#include <limits.h>
#include <string.h>

enum {
    H_MAGIC = 0,
    H_ABI = 8,
    H_MODE = 12,
    H_POSITION_CAPACITY = 16,
    H_SEAM_CAPACITY = 20,
    H_WITNESS_WIDTH = 24,
    H_OUTPUT_TOPK = 28,
    H_POSITION_COUNT = 32,
    H_DROPPED_COUNT = 36,
    H_ERROR_COUNT = 40,
    H_COMPATIBILITY = 44,
    H_INITIAL_STATE = 76,
    H_RESERVED = 108,
    P_PARENT_ROOT = 0,
    P_CHILD_ROOT = 32,
    P_POSITION = 64,
    P_EVENT_METADATA = 72,
    P_INPUT_TOKEN = 80,
    P_CHILD_TOKEN = 84,
    P_PREVIOUS_TOKEN_2 = 88,
    P_PREVIOUS_TOKEN_1 = 92,
    P_PHASE = 96,
    P_FLAGS = 100,
    P_ROUTE_LAYER_MASK = 104,
    P_TOPK_COUNT = 108,
    P_SEAM_MASK = 112,
    P_ROUTE_IDS = 120,
    P_ROUTE_WEIGHTS = 360,
    P_OUTPUT_IDS = 1320,
    P_OUTPUT_LOGITS = 1384,
    P_RESERVED = 1448
};

static const uint8_t g4_state_contract_magic[8] = {
    'G', '4', 'S', 'C', 'O', 'V', '1', 0
};

static void put_u32(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8);
    p[2] = (uint8_t)(value >> 16);
    p[3] = (uint8_t)(value >> 24);
}

static uint32_t get_u32(const uint8_t *p) {
    return (uint32_t)p[0] |
        ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) |
        ((uint32_t)p[3] << 24);
}

static void put_u64(uint8_t *p, uint64_t value) {
    for (unsigned index = 0; index < 8; index++)
        p[index] = (uint8_t)(value >> (index * 8u));
}

static uint64_t get_u64(const uint8_t *p) {
    uint64_t value = 0;
    for (unsigned index = 0; index < 8; index++)
        value |= (uint64_t)p[index] << (index * 8u);
    return value;
}

static void put_i32(uint8_t *p, int32_t value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    put_u32(p, bits);
}

static void put_f32(uint8_t *p, float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    put_u32(p, bits);
}

static int bytes_zero(const uint8_t *p, size_t count) {
    if (!p) return 0;
    for (size_t index = 0; index < count; index++)
        if (p[index] != 0) return 0;
    return 1;
}

static int observer_ready(const G4StateContractObserver *observer) {
    return observer && observer->arena &&
        observer->arena_bytes == g4_state_contract_required_bytes(observer->mode) &&
        observer->position_capacity != 0 && observer->seam_capacity != 0 &&
        observer->witness_width == G4_STATE_CONTRACT_WITNESS_WIDTH;
}

static uint8_t *record_at(const G4StateContractObserver *observer,
        uint32_t record_index) {
    return observer->arena + G4_STATE_CONTRACT_HEADER_BYTES +
        (size_t)record_index * G4_STATE_CONTRACT_RECORD_BYTES;
}

static uint8_t *witness_at(const G4StateContractObserver *observer,
        uint32_t record_index, uint32_t seam) {
    size_t record_bytes =
        (size_t)observer->position_capacity * G4_STATE_CONTRACT_RECORD_BYTES;
    size_t witness_index =
        (size_t)record_index * observer->seam_capacity + seam;
    return observer->arena + G4_STATE_CONTRACT_HEADER_BYTES + record_bytes +
        witness_index * observer->witness_width * sizeof(float);
}

static int observer_error(G4StateContractObserver *observer) {
    if (observer_ready(observer) && observer->error_count != UINT32_MAX) {
        observer->error_count++;
        put_u32(observer->arena + H_ERROR_COUNT, observer->error_count);
    }
    return G4_STATE_CONTRACT_ERROR;
}

static int record_valid(const G4StateContractObserver *observer,
        uint32_t record_index) {
    return observer_ready(observer) && record_index < observer->position_count;
}

size_t g4_state_contract_required_bytes(uint32_t mode) {
    uint32_t positions;
    uint32_t seams;
    if (mode == G4_STATE_CONTRACT_CALIBRATION) {
        positions = G4_STATE_CONTRACT_CALIBRATION_POSITIONS;
        seams = G4_STATE_CONTRACT_CALIBRATION_SEAMS;
    } else if (mode == G4_STATE_CONTRACT_RUNWAY) {
        positions = G4_STATE_CONTRACT_RUNWAY_POSITIONS;
        seams = G4_STATE_CONTRACT_RUNWAY_SEAMS;
    } else {
        return 0;
    }
    return G4_STATE_CONTRACT_HEADER_BYTES +
        (size_t)positions * G4_STATE_CONTRACT_RECORD_BYTES +
        (size_t)positions * seams * G4_STATE_CONTRACT_WITNESS_WIDTH *
            sizeof(float);
}

int g4_state_contract_init(G4StateContractObserver *observer,
        void *arena, size_t arena_bytes, uint32_t mode,
        const uint8_t compatibility_sha256[32],
        const uint8_t initial_state_sha256[32]) {
    size_t required = g4_state_contract_required_bytes(mode);
    uint32_t positions;
    uint32_t seams;
    if (!observer || !arena || !compatibility_sha256 ||
        !initial_state_sha256 || required == 0 || arena_bytes != required ||
        sizeof(float) != 4 || FLT_RADIX != 2 || FLT_MANT_DIG != 24 ||
        FLT_MAX_EXP != 128)
        return G4_STATE_CONTRACT_ERROR;
    positions = mode == G4_STATE_CONTRACT_CALIBRATION
        ? G4_STATE_CONTRACT_CALIBRATION_POSITIONS
        : G4_STATE_CONTRACT_RUNWAY_POSITIONS;
    seams = mode == G4_STATE_CONTRACT_CALIBRATION
        ? G4_STATE_CONTRACT_CALIBRATION_SEAMS
        : G4_STATE_CONTRACT_RUNWAY_SEAMS;
    memset(observer, 0, sizeof *observer);
    memset(arena, 0, arena_bytes);
    observer->arena = (uint8_t *)arena;
    observer->arena_bytes = arena_bytes;
    observer->mode = mode;
    observer->position_capacity = positions;
    observer->seam_capacity = seams;
    observer->witness_width = G4_STATE_CONTRACT_WITNESS_WIDTH;
    memcpy(observer->arena + H_MAGIC, g4_state_contract_magic,
        sizeof g4_state_contract_magic);
    put_u32(observer->arena + H_ABI, G4_STATE_CONTRACT_ABI);
    put_u32(observer->arena + H_MODE, mode);
    put_u32(observer->arena + H_POSITION_CAPACITY, positions);
    put_u32(observer->arena + H_SEAM_CAPACITY, seams);
    put_u32(observer->arena + H_WITNESS_WIDTH,
        G4_STATE_CONTRACT_WITNESS_WIDTH);
    put_u32(observer->arena + H_OUTPUT_TOPK,
        G4_STATE_CONTRACT_OUTPUT_TOPK);
    memcpy(observer->arena + H_COMPATIBILITY, compatibility_sha256, 32);
    memcpy(observer->arena + H_INITIAL_STATE, initial_state_sha256, 32);
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_initial_root(
        const uint8_t compatibility_sha256[32],
        const uint8_t initial_state_sha256[32], uint8_t root[32]) {
    static const uint8_t domain[] = "G4SCROOT0";
    SaltSha256 state;
    if (!compatibility_sha256 || !initial_state_sha256 || !root)
        return G4_STATE_CONTRACT_ERROR;
    salt_sha256_init(&state);
    salt_sha256_update(&state, domain, sizeof domain - 1u);
    salt_sha256_update(&state, compatibility_sha256, 32);
    salt_sha256_update(&state, initial_state_sha256, 32);
    salt_sha256_final(&state, root);
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_child_root(const uint8_t parent_root[32],
        int32_t input_token, uint64_t position, uint64_t event_metadata,
        uint8_t root[32]) {
    static const uint8_t domain[] = "G4SCROOT1";
    uint8_t scalars[20];
    SaltSha256 state;
    uint32_t token_bits;
    if (!parent_root || !root) return G4_STATE_CONTRACT_ERROR;
    memcpy(&token_bits, &input_token, sizeof token_bits);
    put_u32(scalars, token_bits);
    put_u64(scalars + 4, position);
    put_u64(scalars + 12, event_metadata);
    salt_sha256_init(&state);
    salt_sha256_update(&state, domain, sizeof domain - 1u);
    salt_sha256_update(&state, parent_root, 32);
    salt_sha256_update(&state, scalars, sizeof scalars);
    salt_sha256_final(&state, root);
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_begin(G4StateContractObserver *observer,
        uint64_t position, uint64_t event_metadata,
        int32_t previous_token_2, int32_t previous_token_1,
        int32_t input_token, uint32_t phase, uint32_t flags,
        const uint8_t parent_root[32], uint32_t *record_index) {
    uint8_t *record;
    uint32_t index;
    if (!observer_ready(observer) || !parent_root || !record_index ||
        (flags & (G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN |
                  G4_STATE_CONTRACT_FLAG_SEALED)) != 0)
        return observer_error(observer);
    if (observer->position_count == observer->position_capacity) {
        if (observer->dropped_count != UINT32_MAX) observer->dropped_count++;
        put_u32(observer->arena + H_DROPPED_COUNT, observer->dropped_count);
        *record_index = UINT32_MAX;
        return G4_STATE_CONTRACT_DROPPED;
    }
    index = observer->position_count++;
    record = record_at(observer, index);
    memset(record, 0, G4_STATE_CONTRACT_RECORD_BYTES);
    memset(record + P_ROUTE_IDS, 0xff,
        G4_STATE_CONTRACT_LAYERS * G4_STATE_CONTRACT_ROUTE_TOPK);
    memset(record + P_OUTPUT_IDS, 0xff,
        G4_STATE_CONTRACT_OUTPUT_TOPK * sizeof(int32_t));
    memcpy(record + P_PARENT_ROOT, parent_root, 32);
    put_u64(record + P_POSITION, position);
    put_u64(record + P_EVENT_METADATA, event_metadata);
    put_i32(record + P_INPUT_TOKEN, input_token);
    put_i32(record + P_CHILD_TOKEN, -1);
    put_i32(record + P_PREVIOUS_TOKEN_2, previous_token_2);
    put_i32(record + P_PREVIOUS_TOKEN_1, previous_token_1);
    put_u32(record + P_PHASE, phase);
    put_u32(record + P_FLAGS, flags);
    put_u32(observer->arena + H_POSITION_COUNT, observer->position_count);
    *record_index = index;
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_write_route(G4StateContractObserver *observer,
        uint32_t record_index, uint32_t layer,
        const int32_t expert_ids[G4_STATE_CONTRACT_ROUTE_TOPK],
        const float route_weights[G4_STATE_CONTRACT_ROUTE_TOPK]) {
    uint8_t *record;
    uint32_t mask;
    if (!record_valid(observer, record_index) ||
        layer >= G4_STATE_CONTRACT_LAYERS || !expert_ids || !route_weights)
        return observer_error(observer);
    record = record_at(observer, record_index);
    mask = get_u32(record + P_ROUTE_LAYER_MASK);
    if ((mask & (1u << layer)) != 0) return observer_error(observer);
    for (uint32_t rank = 0; rank < G4_STATE_CONTRACT_ROUTE_TOPK; rank++) {
        if (expert_ids[rank] < 0 || expert_ids[rank] >= 128)
            return observer_error(observer);
        for (uint32_t prior = 0; prior < rank; prior++)
            if (expert_ids[rank] == expert_ids[prior])
                return observer_error(observer);
    }
    for (uint32_t rank = 0; rank < G4_STATE_CONTRACT_ROUTE_TOPK; rank++) {
        size_t item = (size_t)layer * G4_STATE_CONTRACT_ROUTE_TOPK + rank;
        record[P_ROUTE_IDS + item] = (uint8_t)expert_ids[rank];
        put_f32(record + P_ROUTE_WEIGHTS + item * sizeof(float),
            route_weights[rank]);
    }
    put_u32(record + P_ROUTE_LAYER_MASK, mask | (1u << layer));
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_write_witness(G4StateContractObserver *observer,
        uint32_t record_index, uint32_t seam,
        const float values[G4_STATE_CONTRACT_WITNESS_WIDTH]) {
    uint8_t *record;
    uint8_t *destination;
    uint64_t mask;
    if (!record_valid(observer, record_index) ||
        seam >= observer->seam_capacity || !values)
        return observer_error(observer);
    record = record_at(observer, record_index);
    mask = get_u64(record + P_SEAM_MASK);
    if ((mask & ((uint64_t)1u << seam)) != 0)
        return observer_error(observer);
    destination = witness_at(observer, record_index, seam);
    for (uint32_t index = 0; index < observer->witness_width; index++)
        put_f32(destination + (size_t)index * sizeof(float), values[index]);
    put_u64(record + P_SEAM_MASK, mask | ((uint64_t)1u << seam));
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_write_output(G4StateContractObserver *observer,
        uint32_t record_index, const int32_t *token_ids,
        const float *logits, uint32_t count) {
    uint8_t *record;
    uint32_t flags;
    if (!record_valid(observer, record_index) || !token_ids || !logits ||
        count == 0 || count > G4_STATE_CONTRACT_OUTPUT_TOPK)
        return observer_error(observer);
    record = record_at(observer, record_index);
    flags = get_u32(record + P_FLAGS);
    if ((flags & G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN) != 0)
        return observer_error(observer);
    for (uint32_t rank = 0; rank < count; rank++) {
        if (token_ids[rank] < 0) return observer_error(observer);
        for (uint32_t prior = 0; prior < rank; prior++)
            if (token_ids[rank] == token_ids[prior])
                return observer_error(observer);
    }
    for (uint32_t rank = 0; rank < count; rank++) {
        put_i32(record + P_OUTPUT_IDS + (size_t)rank * sizeof(int32_t),
            token_ids[rank]);
        put_f32(record + P_OUTPUT_LOGITS + (size_t)rank * sizeof(float),
            logits[rank]);
    }
    put_u32(record + P_TOPK_COUNT, count);
    put_u32(record + P_FLAGS,
        flags | G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN);
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_seal(G4StateContractObserver *observer,
        uint32_t record_index, int32_t child_token, uint32_t flags,
        const uint8_t child_root[32]) {
    uint8_t *record;
    uint32_t current_flags;
    if (!record_valid(observer, record_index) || !child_root ||
        (flags & (G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN |
                  G4_STATE_CONTRACT_FLAG_SEALED)) != 0)
        return observer_error(observer);
    record = record_at(observer, record_index);
    current_flags = get_u32(record + P_FLAGS);
    if ((current_flags & G4_STATE_CONTRACT_FLAG_SEALED) != 0)
        return observer_error(observer);
    memcpy(record + P_CHILD_ROOT, child_root, 32);
    put_i32(record + P_CHILD_TOKEN, child_token);
    put_u32(record + P_FLAGS,
        current_flags | flags | G4_STATE_CONTRACT_FLAG_SEALED);
    return G4_STATE_CONTRACT_OK;
}

int g4_state_contract_note_error(G4StateContractObserver *observer) {
    return observer_error(observer);
}

int g4_state_contract_validate(const G4StateContractObserver *observer) {
    uint32_t complete_route_mask =
        ((uint32_t)1u << G4_STATE_CONTRACT_LAYERS) - 1u;
    uint64_t complete_seam_mask;
    if (!observer_ready(observer) ||
        memcmp(observer->arena + H_MAGIC, g4_state_contract_magic,
            sizeof g4_state_contract_magic) != 0 ||
        get_u32(observer->arena + H_ABI) != G4_STATE_CONTRACT_ABI ||
        get_u32(observer->arena + H_MODE) != observer->mode ||
        get_u32(observer->arena + H_POSITION_CAPACITY) !=
            observer->position_capacity ||
        get_u32(observer->arena + H_SEAM_CAPACITY) !=
            observer->seam_capacity ||
        get_u32(observer->arena + H_WITNESS_WIDTH) !=
            observer->witness_width ||
        get_u32(observer->arena + H_OUTPUT_TOPK) !=
            G4_STATE_CONTRACT_OUTPUT_TOPK ||
        get_u32(observer->arena + H_POSITION_COUNT) !=
            observer->position_count ||
        get_u32(observer->arena + H_DROPPED_COUNT) !=
            observer->dropped_count ||
        get_u32(observer->arena + H_ERROR_COUNT) != observer->error_count ||
        observer->position_count > observer->position_capacity ||
        observer->error_count != 0 ||
        !bytes_zero(observer->arena + H_RESERVED,
            G4_STATE_CONTRACT_HEADER_BYTES - H_RESERVED))
        return G4_STATE_CONTRACT_ERROR;
    complete_seam_mask = ((uint64_t)1u << observer->seam_capacity) - 1u;
    for (uint32_t index = 0; index < observer->position_count; index++) {
        const uint8_t *record = record_at(observer, index);
        uint32_t flags = get_u32(record + P_FLAGS);
        uint32_t output_count = get_u32(record + P_TOPK_COUNT);
        if (bytes_zero(record + P_PARENT_ROOT, 32) ||
            bytes_zero(record + P_CHILD_ROOT, 32) ||
            get_u32(record + P_ROUTE_LAYER_MASK) != complete_route_mask ||
            get_u64(record + P_SEAM_MASK) != complete_seam_mask ||
            output_count == 0 ||
            output_count > G4_STATE_CONTRACT_OUTPUT_TOPK ||
            (flags & (G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN |
                      G4_STATE_CONTRACT_FLAG_SEALED)) !=
                (G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN |
                 G4_STATE_CONTRACT_FLAG_SEALED) ||
            !bytes_zero(record + P_RESERVED,
                G4_STATE_CONTRACT_RECORD_BYTES - P_RESERVED))
            return G4_STATE_CONTRACT_ERROR;
        for (uint32_t item = 0;
                item < G4_STATE_CONTRACT_LAYERS *
                    G4_STATE_CONTRACT_ROUTE_TOPK; item++)
            if (record[P_ROUTE_IDS + item] == 255u)
                return G4_STATE_CONTRACT_ERROR;
        for (uint32_t rank = output_count;
                rank < G4_STATE_CONTRACT_OUTPUT_TOPK; rank++)
            if (get_u32(record + P_OUTPUT_IDS +
                    (size_t)rank * sizeof(int32_t)) != UINT32_MAX ||
                get_u32(record + P_OUTPUT_LOGITS +
                    (size_t)rank * sizeof(float)) != 0u)
                return G4_STATE_CONTRACT_ERROR;
    }
    return G4_STATE_CONTRACT_OK;
}

const uint8_t *g4_state_contract_bytes(
        const G4StateContractObserver *observer, size_t *byte_count) {
    if (!observer_ready(observer) || !byte_count) return NULL;
    *byte_count = observer->arena_bytes;
    return observer->arena;
}
