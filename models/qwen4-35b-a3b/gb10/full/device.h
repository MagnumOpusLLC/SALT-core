#pragma once
#define Q4_CUDA_CONTEXT 2048
#include "token_program.h"
#include "state_plan.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Device Device;
typedef struct {
    unsigned error, rows, position, delta, attention, ple, mix, layers;
    int selected;
    unsigned unique[40];
} Done;
size_t gpu_scratch_bytes(void);
int gpu_alloc(Device **,unsigned char **,size_t,size_t);
int gpu_upload(unsigned char *, const unsigned char *, size_t);
int gpu_prepare(Device *,const Q4BinSourceBook *,const Q4StatePlan *,const Q4PleHashPlan *,const SaltTextTokenProgram *,size_t *,size_t *);
int gpu_input(Device *,const int *,int,unsigned,int);
int gpu_encode(Device *,const SaltTextTokenCell *,int);
int gpu_complete(Device *,int,Done *);
void gpu_publish(Device *);
int gpu_observe(Device *,unsigned char *,float *);
void gpu_close(Device *);
#ifdef __cplusplus
}
#endif
