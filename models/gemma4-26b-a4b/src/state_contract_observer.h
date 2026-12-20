#ifndef G4_STATE_CONTRACT_OBSERVER_H
#define G4_STATE_CONTRACT_OBSERVER_H

#include <stddef.h>
#include <stdint.h>

enum G4StateContractMode {
    G4_STATE_CONTRACT_CALIBRATION = 1,
    G4_STATE_CONTRACT_RUNWAY = 2
};

enum {
    G4_STATE_CONTRACT_ABI = 1,
    G4_STATE_CONTRACT_HEADER_BYTES = 128,
    G4_STATE_CONTRACT_RECORD_BYTES = 1472,
    G4_STATE_CONTRACT_WITNESS_WIDTH = 2816,
    G4_STATE_CONTRACT_LAYERS = 30,
    G4_STATE_CONTRACT_ROUTE_TOPK = 8,
    G4_STATE_CONTRACT_OUTPUT_TOPK = 16,
    G4_STATE_CONTRACT_CALIBRATION_POSITIONS = 32,
    G4_STATE_CONTRACT_CALIBRATION_SEAMS = 61,
    G4_STATE_CONTRACT_RUNWAY_POSITIONS = 256,
    G4_STATE_CONTRACT_RUNWAY_SEAMS = 10
};

enum G4StateContractResult {
    G4_STATE_CONTRACT_ERROR = -1,
    G4_STATE_CONTRACT_OK = 0,
    G4_STATE_CONTRACT_DROPPED = 1
};

enum G4StateContractRecordFlags {
    G4_STATE_CONTRACT_FLAG_TERMINAL = 1u
};

#define G4_STATE_CONTRACT_FLAG_OUTPUT_WRITTEN UINT32_C(0x40000000)
#define G4_STATE_CONTRACT_FLAG_SEALED UINT32_C(0x80000000)

typedef struct G4StateContractObserver {
    uint8_t *arena;
    size_t arena_bytes;
    uint32_t mode;
    uint32_t position_capacity;
    uint32_t seam_capacity;
    uint32_t witness_width;
    uint32_t position_count;
    uint32_t dropped_count;
    uint32_t error_count;
} G4StateContractObserver;

size_t g4_state_contract_required_bytes(uint32_t mode);
int g4_state_contract_init(G4StateContractObserver *observer,
    void *arena, size_t arena_bytes, uint32_t mode,
    const uint8_t compatibility_sha256[32],
    const uint8_t initial_state_sha256[32]);
int g4_state_contract_initial_root(
    const uint8_t compatibility_sha256[32],
    const uint8_t initial_state_sha256[32], uint8_t root[32]);
int g4_state_contract_child_root(const uint8_t parent_root[32],
    int32_t input_token, uint64_t position, uint64_t event_metadata,
    uint8_t root[32]);
int g4_state_contract_begin(G4StateContractObserver *observer,
    uint64_t position, uint64_t event_metadata,
    int32_t previous_token_2, int32_t previous_token_1,
    int32_t input_token, uint32_t phase, uint32_t flags,
    const uint8_t parent_root[32], uint32_t *record_index);
int g4_state_contract_write_route(G4StateContractObserver *observer,
    uint32_t record_index, uint32_t layer,
    const int32_t expert_ids[G4_STATE_CONTRACT_ROUTE_TOPK],
    const float route_weights[G4_STATE_CONTRACT_ROUTE_TOPK]);
int g4_state_contract_write_witness(G4StateContractObserver *observer,
    uint32_t record_index, uint32_t seam,
    const float values[G4_STATE_CONTRACT_WITNESS_WIDTH]);
int g4_state_contract_write_output(G4StateContractObserver *observer,
    uint32_t record_index, const int32_t *token_ids,
    const float *logits, uint32_t count);
int g4_state_contract_seal(G4StateContractObserver *observer,
    uint32_t record_index, int32_t child_token, uint32_t flags,
    const uint8_t child_root[32]);
int g4_state_contract_note_error(G4StateContractObserver *observer);
int g4_state_contract_validate(const G4StateContractObserver *observer);
const uint8_t *g4_state_contract_bytes(
    const G4StateContractObserver *observer, size_t *byte_count);

#endif
