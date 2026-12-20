/* Single persistent engine, single-flight text requests over inherited pipes.
 * The parent authenticates the read-only descriptor before spawning us. */
#include "runtime.h"
#include "manifest_binding.h"
#include "salt/kernels.h"
#include "salt/manifest.h"
#include "sha256.h"
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { MAX_OUTPUT = Q4_MAX_OUTPUT, MAX_PROMPT_BYTES = 7296 };
typedef struct {
    int ids[Q4_CONTEXT + 1], out[MAX_OUTPUT];
    char prompt[MAX_PROMPT_BYTES + 64], text[8192];
} Request;

uint64_t q4_process_limit_bytes;

static int charge(Q4Engine *e, uint64_t bytes) {
    if (!bytes || bytes >= Q4_PROCESS_LIMIT_BYTES - e->planned_bytes) return -1;
    e->planned_bytes += bytes;
    return 0;
}

static const char *boot(Q4Engine *e, int fd, int side_fd) {
    Q4BinSourceCensus census;
    uint64_t parse, tables;
    int stream = Q4_PROCESS_LIMIT_BYTES <= UINT64_C(4000000000);
    const char *policy = getenv("QWEN4_RESIDENCY");
    const char *scope = getenv("QWEN4_EXPERT_SPACE");
    e->bin.fd = -1;
    if (scope && strcmp(scope, "request") && strcmp(scope, "shared") &&
        strcmp(scope, "lookahead")) return "expert-space";
    e->experts.retain = !scope || strcmp(scope, "request") != 0;
    e->experts.lookahead = !scope || !strcmp(scope, "lookahead");
    q4_decode_residency_reset(e->experts.layer, Q4_TEXT_LAYERS);
    if (!policy || scope) return "residency";
    if (!strcmp(policy,"seats64")) e->slots.decode_seats_per_layer = 64;
    else if (!strcmp(policy,"seats128")) e->slots.decode_seats_per_layer = 128;
    else if (!strcmp(policy,"seats224")) e->slots.decode_seats_per_layer = 224;
    else return "residency";
    e->experts.lookahead = 0;
    /* Reserve metadata, libc, worker stacks and allocator slack separately
     * from the fixed workspaces and the single weight allocation. */
    if (charge(e, sizeof *e + sizeof(Request) + Q4_MAX_OUTPUT * 64u) ||
        charge(e, salt_manifest_static_bytes()) || charge(e, UINT64_C(500000000)) ||
        q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL)) return "base";
    if (q4_bin_open(&e->bin, fd)) return "bin";
    if (q4_bin_text_config_init(&e->bin, &e->config) ||
        e->config.indexer_budget < Q4_CONTEXT || e->config.vocabulary != Q4_VOCAB ||
        q4_bin_source_book_init(&e->bin, &e->source)) return "bindings";
    if (q4_bin_source_census(&e->bin, &census) || !census.tensors ||
        census.expert_bytes != e->source.layer_bytes * Q4_TEXT_LAYERS ||
        census.ple_bytes != e->source.ple_source_bytes ||
        census.text_bytes != e->source.text_source_bytes) return "census";
    q4_prefill_rotation_init(&e->rotation);
    if (q4_state_plan_init(&e->config, Q4_CONTEXT, &e->state_plan) ||
        q4_bin_tokenizer_parse_reserve(e->source.tokenizer_source_bytes, &parse) ||
        q4_bin_tokenizer_table_reserve(e->source.tokenizer_source_bytes, &tables) ||
        charge(e, tables) || parse >= Q4_PROCESS_LIMIT_BYTES - e->planned_bytes) return "tokenizer-plan";
    e->tokenizer_peak = e->planned_bytes + parse;
    /* Parse storage is freed before GPU allocation. Bound retained pages
     * separately from the tokenizer peak and enforce real RSS throughout. */
    if (q4_bin_load_tokenizer(&e->bin, &e->tokenizer) ||
        e->tokenizer.mode != SALT_TOKENIZER_GPT2_BYTE_LEVEL) return "tokenizer";
    for (int i = 0; i < e->tokenizer.nadded; i++)
        if (e->tokenizer.added_len[i] > 64u) return "special-width";
    if (q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL)) return "tokenizer-memory";
    SaltMemSnapshot post;
    if (q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, &post)) return "tokenizer-resident";
    if ((uint64_t)post.resident_b > e->planned_bytes) e->planned_bytes = (uint64_t)post.resident_b;
    /* Reserve the proof copy in both plans so observation never changes
     * physical placement. Only proof actually allocates it. Allow for the
     * GB10 graph/context overhead beyond the original host slack. */
    if (charge(e, UINT64_C(200000000)) ||
        charge(e, 2u * e->state_plan.total_bytes) ||
        charge(e, gpu_scratch_bytes(stream) + 8u * 1024u * 1024u) ||
        charge(e, 2u * Q4_WORKERS * 8u * Q4_CONTEXT * sizeof(float))) return "plan";
    /* The cap is exclusive. Only the remaining bytes can be assigned to
     * the shared phase arena, retained components and rolling banks. */
    if (q4_rotation_layout(&e->rotation, &e->source, &e->config,
                           Q4_PROCESS_LIMIT_BYTES - e->planned_bytes - 1u,
                           1, &e->slots) ||
        charge(e, e->rotation.weight_bytes)) return "weights";
    e->runtime_plan = e->planned_bytes;
    if (e->tokenizer_peak > e->planned_bytes) e->planned_bytes = e->tokenizer_peak;
    if (e->slots.arena_bytes >= census.expert_bytes) return "partial-layout";
    e->rotation.space = &e->experts;
    if (q4_ple_hash_plan_init(&e->config, &e->source, &e->hash) || q4_compile(e))
        return "program";
    unsigned char *dense = NULL;
    if (gpu_alloc(&e->gpu, &dense, e->rotation.retained_bytes + e->rotation.terminal_bytes,
                  e->state_plan.total_bytes, e, e->slots.arena_bytes, &e->arena,
                  e->rotation.trunk_stride, &e->rotation.mapped_trunk, e->rotation.retained_layers,
                  e->slots.spill_bytes, stream, side_fd)) return "device-allocation";
#if Q4_WITNESS
    e->state = calloc(1, (size_t)e->state_plan.total_bytes);
    if (!e->state) return "witness";
#endif
    if (q4_rotation_bind(&e->rotation, &e->source, &e->config, &e->slots,
                         &e->bin, dense, e->rotation.weight_bytes) ||
        q4_prefill_rotation_start(&e->rotation, &e->bin, &e->source, &e->slots,
                         e->arena, e->rotation.weight_bytes, Q4_PROCESS_LIMIT_BYTES)) return "banks";
    if (gpu_prepare(e->gpu, &e->source, &e->state_plan, &e->hash, &e->program,
                    &e->graph_nodes, &e->device_bytes)) return "device-program";
    if (q4_manifest_bind(&e->bin, &e->source, &e->config, &e->program, Q4_CONTEXT))
        return "manifest";
    return q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL) ? "memory" : NULL;
}

static void teardown(Q4Engine *e) {
    gpu_close(e->gpu);
    q4_prefill_rotation_close(&e->rotation);
    free(e->state);
    salt_tokenizer_free(&e->tokenizer);
    q4_bin_close(&e->bin);
    free(e);
}

static void ids(const int *v, int count) {
    putchar('[');
    for (int i = 0; i < count; i++) printf("%s%d", i ? "," : "", v[i]);
    putchar(']');
}

static void hex(const void *data, int n) {
    const unsigned char *p = data;
    for (int i = 0; i < n; i++) printf("%02x", p[i]);
}

static int serve(Q4Engine *e) {
    char line[64];
    Request r;
    printf("READY %" PRIu64 " %" PRIu64 " %" PRIu64 " %u",
        e->planned_bytes, e->slots.arena_bytes, e->state_plan.total_bytes,
        e->program.cell_count);
    printf(" cuda-device %zu %zu %zu %zu %u %u %" PRIu64 " %" PRIu64 " %" PRIu64 "\n",
        e->device_bytes, e->graph_nodes, (size_t)e->rotation.weight_bytes, gpu_mapped_bytes(e->gpu),
        e->slots.decode_seats_per_layer, e->rotation.retained_layers, e->slots.spill_bytes,
        e->tokenizer_peak, e->runtime_plan);
    if (fflush(stdout)) return -1;
    while (fgets(line, sizeof line, stdin)) {
        int cap, proof, bytes, n, count, stopped, length;
        SaltMemSnapshot mem;
        unsigned char digest[32];
        if (!strcmp(line, "CLOSE\n")) return 0;
        if (sscanf(line, "RUN %d %d %d", &cap, &proof, &bytes) != 3 ||
            cap < 1 || cap > MAX_OUTPUT || (proof != 0 && proof != 1) ||
            bytes < 1 || bytes > MAX_PROMPT_BYTES ||
            fread(r.prompt, 1, (size_t)bytes, stdin) != (size_t)bytes ||
            memchr(r.prompt, 0, (size_t)bytes)) return -1;
        memset(r.prompt + bytes, 0, sizeof r.prompt - (size_t)bytes);
        n = salt_tokenizer_encode(&e->tokenizer, r.prompt, r.ids, Q4_CONTEXT + 1);
        if (n < 1 || n > Q4_CONTEXT - cap) {
            if (puts("REFUSED context") < 0 || fflush(stdout)) return -1;
            continue;
        }
        if (e->generation && salt_manifest_next_request()) return -1;
        if (proof != Q4_WITNESS) return -1;
        e->proof = proof;
        count = q4_generate(e, r.ids, n, r.out, cap);
        if (salt_manifest_dump() || count < 1 || count > cap ||
            e->position != (uint32_t)(n + count - 1) ||
            q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, &mem)) return -1;
        stopped = r.out[count - 1] == (int)e->config.eos_token || r.out[count - 1] == 248046;
        length = salt_tokenizer_decode(&e->tokenizer, r.out, count - stopped,
                                       r.text, sizeof r.text);
        if (length < 0 || (size_t)length >= sizeof r.text ||
            (proof && salt_sha256_bytes(e->state, e->state_plan.total_bytes, digest)))
            return -1;
        printf("{\"position\":%u,\"application_bytes\":%lld,\"peak_application_bytes\":%lld,"
               "\"resident_bytes\":%lld,\"peak_rss_bytes\":%lld,\"prefill_ns\":%" PRIu64
               ",\"decode_ns\":%" PRIu64 ",\"prefill_layers\":%u,\"decode_misses\":%" PRIu64
               ",\"finish_reason\":\"%s\",\"prompt_ids\":", e->position,
               (long long)mem.application_b, (long long)mem.application_os_peak_b,
               (long long)mem.resident_b, (long long)mem.resident_os_peak_b,
               e->prefill_ns, e->decode_ns, e->prefill_layers, e->misses,
               stopped ? "stop" : "length");
        ids(r.ids, n);
        fputs(",\"token_ids\":", stdout);
        ids(r.out, count);
        printf(",\"spec_width\":%u,\"spec_blocks\":%u,\"spec_proposed\":%u,"
               "\"spec_accepted\":%u", (unsigned)Q4_SPEC_WIDTH, e->blocks,
               e->verified_rows - e->blocks, e->committed_rows - e->blocks);
        printf(",\"decode_seats_per_layer\":%u,\"retained_layers\":%u,"
               "\"retained_dense_bytes\":%zu,\"rolling_dense_bytes\":%zu,"
               "\"dense_bank_bytes\":%zu,\"terminal_bytes\":%zu,\"weight_bytes\":%zu",
               e->slots.decode_seats_per_layer, e->rotation.retained_layers,
               e->rotation.retained_bytes, e->rotation.rolling_bytes,
               e->rotation.trunk_stride, e->rotation.terminal_bytes, e->rotation.weight_bytes);
        printf(",\"expert_space\":\"%s\",\"prefill_reused\":%u,\"prefill_seeded\":%u,"
               "\"prefill_lookahead_reads\":%u,\"prefill_correction_reads\":%u",
               "shared",
               e->reused, e->seeded, e->prefetched, e->corrections);
        if (proof) {
            fputs(",\"state_sha256\":\"", stdout);
            hex(digest, sizeof digest);
            extern unsigned char witness[Q4_MAX_OUTPUT][64];
            fputs("\",\"steps_sha256\":\"", stdout);
            hex(witness, count * 64);
            putchar('"');
        }
        fputs(",\"text_hex\":\"", stdout);
        hex(r.text, length);
        puts("\"}");
        if (fflush(stdout)) return -1;
    }
    return ferror(stdin) ? -1 : 0;
}

int main(int argc, char **argv) {
    char *end;
    long fd;
    if (argc != 4) return 2;
    long side_fd = strtol(argv[3], &end, 10);
    if (*end || side_fd < 3 || side_fd > INT_MAX) return 2;
    if (argv[2][0] < '3' || argv[2][0] > '8' || strcmp(argv[2]+1, "000000000")) return 2;
    q4_process_limit_bytes = (uint64_t)(argv[2][0]-'0') * UINT64_C(1000000000);
    fd = strtol(argv[1], &end, 10);
    if (*end || fd < 3 || fd > INT_MAX || fd == side_fd) return 2;
#if Q4_METAL
    Q4Engine *e = NULL;
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t bytes = (sizeof *e + page - 1u) & ~(page - 1u);
    if (posix_memalign((void **)&e, page, bytes)) return 1;
    memset(e, 0, bytes);
#else
    Q4Engine *e = calloc(1, sizeof *e);
#endif
    if (!e) return 1;
    const char *failure = boot(e, (int)fd, (int)side_fd);
    close((int)fd);
    int rc = -1;
    if (failure) printf("INIT_FAILED %s\n", failure);
    else {
        rc = serve(e);
        if (rc) printf("FATAL position=%u layer=%d cell=%u\n", e->position, e->layer, e->cursor);
    }
    teardown(e);
    return rc ? 1 : 0;
}
