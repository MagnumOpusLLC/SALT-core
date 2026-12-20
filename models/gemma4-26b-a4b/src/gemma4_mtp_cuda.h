#ifndef SALT_GEMMA4_MTP_CUDA_H
#define SALT_GEMMA4_MTP_CUDA_H
#include <stdint.h>

#define G4_MTP_BYTES 839427840u
#define G4_MTP_MAX_EXTRA 6u
#ifdef __cplusplus
extern "C" {
#endif

typedef struct G4Mtp {
    const char *path;
    void *mapping;
    const unsigned char *weights;
    void *workspace;
    uint64_t generation;
    uint32_t hidden_row;
    uint32_t resource;
} G4Mtp;

int g4_mtp_cuda_init(G4Mtp *mtp, void *backend, uint32_t resource);
int g4_mtp_cuda_draft(G4Mtp *mtp, void *backend, int32_t root,
                      uint32_t position, uint32_t extra, int32_t *suffix);
int g4_mtp_cuda_close(G4Mtp *mtp);
#ifdef __cplusplus
}
#endif
#endif
