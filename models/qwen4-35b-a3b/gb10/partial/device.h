#pragma once
#define Q4_CUDA_CONTEXT 2048
#include "token_program.h"
#include "state_plan.h"
#include "router_topk.h"
#ifndef Q4_SPEC_WIDTH
#define Q4_SPEC_WIDTH 1
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct Device Device;
typedef struct {
    unsigned error, rows, position, delta, attention, ple, mix, layers;
    int selected[Q4_SPEC_WIDTH];
    unsigned unique[40];
} Done;
size_t gpu_scratch_bytes(int);
size_t gpu_mapped_bytes(Device *);
typedef struct {
    void *owner;
    unsigned layer, count, misses;
    uint64_t start, end;
    int failed;
    Q4RouterChoice choice[192];
    uint64_t offset[256];
} SeatJob;
void q4_service_seats(void *job);
void q4_service_dense(void *job);
int q4_input_rows(void *,const int *,int,int,Q4TokenRowSeat *,Q4PleRowSeat (*)[Q4_PLE_TABLES]);
int q4_input_draft(void *,int,Q4TokenRowSeat *);
int gpu_alloc(Device **,unsigned char **,size_t,size_t,void *,size_t,unsigned char **,size_t,unsigned char **,unsigned,size_t,int,int);
const SeatJob *gpu_jobs(Device *);
int gpu_upload(unsigned char *, const unsigned char *, size_t);
int gpu_prepare(Device *,const Q4BinSourceBook *,const Q4StatePlan *,const Q4PleHashPlan *,const SaltTextTokenProgram *,size_t *,size_t *);
int gpu_input(Device *,const int *,int,unsigned,int);
int gpu_encode(Device *,const SaltTextTokenCell *,int);
int gpu_complete(Device *,int,Done *);
int gpu_dflash(Device *,int,int,int,int *);
int gpu_publish(Device *,int);
int gpu_observe(Device *,unsigned char *,float *,int);
void gpu_close(Device *);
#ifdef __cplusplus
}
#endif
