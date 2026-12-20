/* Qwen4 text-only startup memory admission; no allocation or residency claim. */
#ifndef SALT_QWEN4_MEMORY_PLAN_H
#define SALT_QWEN4_MEMORY_PLAN_H

#include "resource_plan.h"
#include "state_plan.h"
#include "salt/salt.h"

/* Set once by the native launcher before admission and worker startup. */
extern uint64_t q4_process_limit_bytes;
#define Q4_PROCESS_LIMIT_BYTES q4_process_limit_bytes

int q4_memory_sample_within_limit(uint64_t limit_bytes, SaltMemSnapshot *snapshot);
#endif
