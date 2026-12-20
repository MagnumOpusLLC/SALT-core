/* Single persistent engine, single-flight text requests over inherited pipes.
 * The parent authenticates the read-only descriptor before spawning us. */
#include "runtime.h"
#if defined(Q4_MTP) || defined(Q4_DFLASH)
#include <sys/stat.h>
#include <fcntl.h>
#ifdef Q4_MTP
#include <sys/mman.h>
#include "mtp.h"
#else
#include "dflash.h"
#endif
#endif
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

enum { MAX_OUTPUT = Q4_MAX_OUTPUT, MAX_PROMPT_BYTES = 131072 };
typedef struct {
    int ids[Q4_CONTEXT + 1], out[MAX_OUTPUT];
    char prompt[MAX_PROMPT_BYTES + 64], text[262144];
} Request;

static int charge(Q4Engine *e, uint64_t bytes) {
    if (!bytes || bytes >= Q4_PROCESS_LIMIT_BYTES - e->planned_bytes) return -1;
    e->planned_bytes += bytes;
    return 0;
}

static const char *boot(Q4Engine *e, int fd, int assistant) {
    Q4BinSourceCensus census;
    (void)assistant;
    const uint64_t reserve = UINT64_C(500000000);
    uint64_t parse, tables;
    uint64_t common, parse_peak, held;
    SaltMemSnapshot after_parse;
    const char *policy = getenv("QWEN4_RESIDENCY");
    const char *scope = getenv("QWEN4_EXPERT_SPACE");
    e->bin.fd = -1;
    if (scope && strcmp(scope, "request") && strcmp(scope, "shared") &&
        strcmp(scope, "lookahead")) return "expert-space";
    e->experts.retain = !scope || strcmp(scope, "request") != 0;
    e->experts.lookahead = !scope || !strcmp(scope, "lookahead");
    q4_decode_residency_reset(e->experts.layer, Q4_TEXT_LAYERS);
    if (policy && strcmp(policy, "dense") && strcmp(policy, "experts")) return "residency";
    /* Reserve metadata, libc, worker stacks and allocator slack separately
     * from the fixed workspaces and the single weight allocation. */
    if (charge(e, sizeof *e + sizeof(Request)) ||
        charge(e, salt_manifest_static_bytes()) || charge(e, reserve) ||
        q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL)) return "base";
    if (q4_bin_open(&e->bin, fd)) return "bin";
    if (q4_bin_text_config_init(&e->bin, &e->config) ||
        e->config.indexer_budget != 2048u || e->config.indexer_compress_ratio != 4u ||
        e->config.max_position < Q4_CONTEXT || e->config.vocabulary != Q4_VOCAB ||
        q4_bin_source_book_init(&e->bin, &e->source)) return "bindings";
    if (q4_bin_source_census(&e->bin, &census) || !census.tensors ||
        census.expert_bytes != e->source.layer_bytes * Q4_TEXT_LAYERS ||
        census.ple_bytes != e->source.ple_source_bytes ||
        census.text_bytes != e->source.text_source_bytes) return "census";
    q4_prefill_rotation_init(&e->rotation);
    if (q4_state_plan_init(&e->config, Q4_CONTEXT, &e->state_plan) ||
        q4_bin_tokenizer_parse_reserve(e->source.tokenizer_source_bytes, &parse) ||
        q4_bin_tokenizer_table_reserve(e->source.tokenizer_source_bytes, &tables) ||
        charge(e, tables) || parse >= Q4_PROCESS_LIMIT_BYTES - e->planned_bytes)
        return "tokenizer-plan";
    /* The JSON pools and source buffer die before the weight arena,
     * state and worker storage are allocated. Tables survive both peaks. */
    common = e->planned_bytes - reserve;
    parse_peak = e->planned_bytes + parse;
#if Q4_METAL
    /* The engine is already page rounded. Metal charges its live pad. */
    {
        long page = sysconf(_SC_PAGESIZE);
        uint64_t pad;
        if (page <= 0) return "tokenizer-page";
        pad = ((uint64_t)page - sizeof *e % (uint64_t)page) % (uint64_t)page;
        if (pad >= Q4_PROCESS_LIMIT_BYTES - parse_peak) return "tokenizer-plan";
        parse_peak += pad;
    }
#endif
#ifdef Q4_MTP
    if (charge(e, (SIDE_BYTES + 16383u) & ~16383u)) return "assistant-plan";
#endif
    if (charge(e, e->state_plan.total_bytes) ||
        charge(e, 2u * Q4_WORKERS * 8u * Q4_CONTEXT * sizeof(float))) return "plan";

    if (q4_bin_load_tokenizer(&e->bin, &e->tokenizer) ||
        e->tokenizer.mode != SALT_TOKENIZER_GPT2_BYTE_LEVEL) return "tokenizer";
    for (int i = 0; i < e->tokenizer.nadded; i++)
        if (e->tokenizer.added_len[i] > 64u) return "special-width";
    if (q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, &after_parse))
        return "tokenizer-memory";
    /* Free need not return pages to the OS. Carry observed excess over
     * common storage into live admission, preserving the full reserve. */
    held = (uint64_t)after_parse.resident_b;
    if ((uint64_t)after_parse.application_b > held)
        held = (uint64_t)after_parse.application_b;
    if (held > common && charge(e, held - common)) return "tokenizer-residual";
    /* Size the live arena only after accounting for retained parser pages. */
    if (q4_rotation_layout(&e->rotation, &e->source, &e->config,
                           Q4_PROCESS_LIMIT_BYTES - e->planned_bytes - 1u,
                           !policy || !strcmp(policy, "dense"), &e->slots) ||
        charge(e, e->rotation.weight_bytes)) return "weights";
    if (e->experts.retain && q4_expert_stripe(&e->slots)) return "expert-stride";
    e->rotation.space = &e->experts;
    if (q4_ple_hash_plan_init(&e->config, &e->source, &e->hash) || q4_compile(e))
        return "program";
#if defined(Q4_MTP) || defined(Q4_DFLASH)
    /* The parent verified the selected receipt and header on this same fd. */
    struct stat st;
    int flags = fcntl(assistant, F_GETFL);
    if (flags < 0 || (flags & O_ACCMODE) != O_RDONLY || fstat(assistant, &st) ||
        !S_ISREG(st.st_mode) || st.st_size != SIDE_BYTES) return "assistant-identity";
#ifdef Q4_MTP
    void *mapping = mmap(NULL, SIDE_BYTES, PROT_READ, MAP_PRIVATE, assistant, 0);
    if (mapping == MAP_FAILED) return "assistant-map";
    e->side = (const unsigned char *)mapping + HEADER;
#else
    e->side_fd = assistant;
#endif
#endif
#if Q4_METAL
    if (q4_metal_init(e)) return "metal";
#else
    e->arena = malloc(e->rotation.weight_bytes);
#endif
    if (parse_peak > e->planned_bytes) e->planned_bytes = parse_peak;
    e->state = calloc(1, (size_t)e->state_plan.total_bytes);
    if (!e->arena || !e->state) return "arena";
    if (q4_rotation_bind(&e->rotation, &e->source, &e->config, &e->slots,
                         &e->bin, e->arena, e->rotation.weight_bytes)) return "banks";
    salt_kernels_set_simd(1);
    salt_kernels_set_tiled(1);
    e->pool.max_tokens = Q4_CONTEXT;
    e->pool.nthreads = e->pool.aq4_threads = e->pool.apool_threads = Q4_WORKERS;
    if (salt_attn_pool_init(&e->pool)) return "workers";
    if (q4_prefill_rotation_start(&e->rotation, &e->bin, &e->source, &e->slots,
        e->arena, e->rotation.weight_bytes, Q4_PROCESS_LIMIT_BYTES)) return "rotation";
    if (q4_manifest_bind(&e->bin, &e->source, &e->config, &e->program, Q4_CONTEXT))
        return "manifest";
    return q4_memory_sample_within_limit(Q4_PROCESS_LIMIT_BYTES, NULL) ? "memory" : NULL;
}

static void teardown(Q4Engine *e) {
    q4_prefill_rotation_close(&e->rotation);
    salt_kv_free(&e->pool);
    free(e->state);
#if Q4_METAL
    q4_metal_close(e);
#endif
    free(e->arena);
    salt_tokenizer_free(&e->tokenizer);
    q4_bin_close(&e->bin);
#ifdef Q4_MTP
    if (e->side) munmap((void *)(e->side - HEADER), SIDE_BYTES);
#endif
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
    printf(" capacity=%u:%u:%u", (unsigned)Q4_CONTEXT, (unsigned)MAX_OUTPUT,
           (unsigned)MAX_PROMPT_BYTES);
#if Q4_METAL
    fputs(" metal-mixed", stdout);
#endif
#ifdef Q4_MTP
    puts(" assistant=mtp");
#elif defined(Q4_DFLASH)
    puts(" assistant=dflash");
#elif Q4_SPEC_WIDTH > 1
    puts(" assistant=history");
#else
    putchar('\n');
#endif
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
            if (puts("REFUSED context") == EOF || fflush(stdout)) return -1;
            continue;
        }
        if (e->generation && salt_manifest_next_request()) return -1;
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
        printf(",\"indexed_layer_rows\":%" PRIu64, e->indexed_rows);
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
               e->experts.lookahead ? "lookahead" : e->experts.retain ? "shared" : "request",
               e->reused, e->seeded, e->prefetched, e->corrections);
        if (proof) {
            fputs(",\"state_sha256\":\"", stdout);
            hex(digest, sizeof digest);
            fputs("\",\"steps_sha256\":\"", stdout);
            hex(e->witness, (size_t)count * sizeof e->witness[0]);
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

    int assistant = -1;
#if defined(Q4_MTP) || defined(Q4_DFLASH)
    if (argc != 4) return 2;
    long side_fd = strtol(argv[3], &end, 10);
    if (*end || side_fd < 3 || side_fd > INT_MAX) return 2;
    assistant = (int)side_fd;
#else
    if (argc != 3) return 2;
#endif
    if (argv[2][0] < '3' || argv[2][0] > '8' || strcmp(argv[2] + 1, "000000000")) return 2;
    q4_process_limit_bytes = (uint64_t)(argv[2][0] - '0') * UINT64_C(1000000000);
    fd = strtol(argv[1], &end, 10);
    if (*end || fd < 3 || fd > INT_MAX) return 2;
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
    const char *failure = boot(e, (int)fd, assistant);
    close((int)fd);
    int rc = -1;
    if (failure) printf("INIT_FAILED %s\n", failure);
    else {
        rc = serve(e);
        if (rc) printf("FATAL position=%u layer=%d cell=%u\n", e->position, e->layer, e->cursor);
    }
    teardown(e);
    if (assistant >= 0) close(assistant);
    return rc ? 1 : 0;
}
