#include "memory_plan.h"

uint64_t q4_process_limit_bytes = UINT64_C(6000000000);

static int q4_memory_snapshot_within_limit(const SaltMemSnapshot *snapshot,
                                    uint64_t limit_bytes) {
    if (!snapshot || !limit_bytes || limit_bytes > Q4_PROCESS_LIMIT_BYTES ||
        snapshot->resident_b <= 0 ||
        (uint64_t)snapshot->resident_b >= limit_bytes ||
        (snapshot->resident_os_peak_b > 0 &&
         (uint64_t)snapshot->resident_os_peak_b >= limit_bytes) ||
        snapshot->application_b <= 0 ||
        (uint64_t)snapshot->application_b >= limit_bytes ||
        (snapshot->application_os_peak_b > 0 &&
         (uint64_t)snapshot->application_os_peak_b >= limit_bytes)) return -1;
    return 0;
}

int q4_memory_sample_within_limit(uint64_t limit_bytes,
                                  SaltMemSnapshot *snapshot) {
    SaltMemSnapshot current;
    if (salt_mem_snapshot(&current) != 0 ||
        q4_memory_snapshot_within_limit(&current, limit_bytes)) return -1;
    if (snapshot) *snapshot = current;
    return 0;
}
