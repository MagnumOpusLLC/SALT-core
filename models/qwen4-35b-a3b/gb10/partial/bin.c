#if defined(__linux__)
#define _GNU_SOURCE
#elif defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "bin.h"
#include "device.h"
#include "json.h"
#include "memory_plan.h"
#include "salt/tokenizer_span.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#define Q4_PREFIX 4096u
#define Q4_DIRECTORY_LIMIT (1024u * 1024u)
#define Q4_SOURCE_COUNT 15
#define Q4_INDEX_LIMIT (512u * 1024u)
#define Q4_SHARD_HEADER_LIMIT (256u * 1024u)

int q4_bin_tokenizer_parse_reserve(uint64_t source_bytes, uint64_t *out) {
    /* Census of the pinned tokenizer.json through json.h's recursive
     * two-pass j_object/j_value traversal. Its count pool grows from 64
     * through 8388608 entries; the final parse allocates npool+16 while
     * the count pool still exists. Charge even freed growth blocks because
     * process RSS need not fall when a malloc block is released. */
    const uint64_t count_entries = UINT64_C(5950954);
    const uint64_t count_capacity = UINT64_C(8388608);
    const uint64_t growth_entries = 2u * count_capacity - 64u;
    const uint64_t pool_entries = growth_entries + count_entries + 16u;
    if (!out || source_bytes != UINT64_C(13305274) ||
        pool_entries > (UINT64_MAX - source_bytes - 1u) / sizeof(JEntry))
        return -1;
    *out = source_bytes + 1u + pool_entries * sizeof(JEntry);
    return 0;
}

int q4_bin_tokenizer_table_reserve(uint64_t source_bytes, uint64_t *out) {
    /* The tokenizer keeps two copies of each vocab key, up to 64 added
     * strings, and fixed-size pointer/id/pair tables. Raw JSON string spans
     * are disjoint; json_unescape allocates at most raw length + 1. At most
     * three temporary merge strings coexist (two atoms + concatenation).
     * Four source lengths bound string payloads including merge temporaries;
     * the remaining terms cover terminators and the fixed tables. */
    const uint64_t nvocab = UINT64_C(248044);
    const uint64_t nmerges = UINT64_C(247587);
    uint64_t vcap = 16u, pcap = 16u;
    if (!out || source_bytes != UINT64_C(13305274)) return -1;
    while (vcap < 2u * nvocab) vcap *= 2u;
    while (pcap < 2u * nmerges) pcap *= 2u;
    *out = 4u * source_bytes + 2u * nvocab + 67u +
        nvocab * sizeof(char *) +
        vcap * (sizeof(char *) + sizeof(int)) +
        pcap * (sizeof(uint64_t) + 2u * sizeof(int32_t)) +
        sizeof(SaltTokenizer);
    return 0;
}

static uint64_t little_u64(const unsigned char *p) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; i++) value |= (uint64_t)p[i] << (8u * i);
    return value;
}

static int exact_string(const JEntry *value, const char *expected) {
    size_t n = strlen(expected);
    return value && value->type == 1 &&
        (size_t)(value->str_end - value->str) == n &&
        !memcmp(value->str, expected, n);
}

static int nonnegative(const JEntry *value, uint64_t *out) {
    if (!value || value->type != 0 || !value->num_integral ||
        !value->num_unsigned) return -1;
    *out = value->unum;
    return 0;
}

static int read_at(int fd, void *buffer, size_t bytes, uint64_t offset) {
    unsigned char *p = (unsigned char *)buffer;
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, p + done, bytes - done, (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return -1;
        done += (size_t)n;
    }
    return 0;
}

static const JEntry *files_of(const Q4Bin *bin) {
    const JEntry *files;
    if (!bin || !bin->directory) return NULL;
    files = json_get(bin->directory->root, bin->directory->nroot, "files");
    return files && files->type == 2 ? files : NULL;
}

static int valid_entry(const JEntry *entry, uint64_t payload_end,
                       uint64_t *offset, uint64_t *bytes) {
    uint64_t at, n;
    const JEntry *hash;
    const JEntry *oid;
    if (!entry || entry->type != 2 || entry->nchild != 4 ||
        nonnegative(json_get(entry->child, entry->nchild, "offset"), &at) ||
        nonnegative(json_get(entry->child, entry->nchild, "size"), &n) ||
        n == 0 || at < Q4_PREFIX || at > payload_end || n > payload_end - at)
        return -1;
    hash = json_get(entry->child, entry->nchild, "sha256");
    oid = json_get(entry->child, entry->nchild, "source_oid");
    if (!hash || hash->type != 1 || hash->str_end - hash->str != 64 ||
        !oid || oid->type != 1 ||
        (oid->str_end - oid->str != 40 && oid->str_end - oid->str != 64))
        return -1;
    for (const char *p = hash->str; p < hash->str_end; p++)
        if (!(*p >= '0' && *p <= '9') && !(*p >= 'a' && *p <= 'f'))
            return -1;
    for (const char *p = oid->str; p < oid->str_end; p++)
        if (!(*p >= '0' && *p <= '9') && !(*p >= 'a' && *p <= 'f'))
            return -1;
    *offset = at;
    *bytes = n;
    return 0;
}

int q4_bin_open(Q4Bin *bin, int authenticated_fd) {
    struct stat st;
    int flags;
    unsigned char header[32];
    uint64_t dir_at, dir_len, total, cursor;
    const JEntry *source, *files;
    if (!bin) return -1;
    memset(bin, 0, sizeof *bin);
    bin->fd = -1;
    if (authenticated_fd < 0 ||
        (flags = fcntl(authenticated_fd, F_GETFL)) < 0 ||
        (flags & O_ACCMODE) != O_RDONLY ||
        fstat(authenticated_fd, &st) || !S_ISREG(st.st_mode) ||
        st.st_size < (off_t)(Q4_PREFIX + 2u) ||
        read_at(authenticated_fd, header, sizeof header, 0)) return -1;
    if (memcmp(header, "SALTQ4B1", 8)) return -1;
    dir_at = little_u64(header + 8);
    dir_len = little_u64(header + 16);
    total = little_u64(header + 24);
    if (total != (uint64_t)st.st_size || dir_at < Q4_PREFIX ||
        dir_len < 2 || dir_len > Q4_DIRECTORY_LIMIT ||
        dir_at > total || dir_len != total - dir_at) return -1;
    bin->fd = dup(authenticated_fd);
    if (bin->fd < 0) return -1;
    bin->bytes = total;
    bin->payload_end = dir_at;
    bin->directory_bytes = (char *)malloc((size_t)dir_len + 1);
    if (!bin->directory_bytes ||
        read_at(bin->fd, bin->directory_bytes, (size_t)dir_len, dir_at))
        goto fail;
    bin->directory_bytes[dir_len] = 0;
    bin->directory = json_parse(bin->directory_bytes, (size_t)dir_len);
    if (!bin->directory) goto fail;
    source = json_get(bin->directory->root, bin->directory->nroot, "source");
    files = files_of(bin);
    if (bin->directory->nroot != 2 || !source || source->type != 2 ||
        source->nchild != 3 || !files ||
        files->nchild != Q4_SOURCE_COUNT ||
        !exact_string(json_get(source->child, source->nchild, "schema"),
                      "salt.qwen4-35b-a3b.affine-q4.bin.v1") ||
        !exact_string(json_get(source->child, source->nchild, "repository"),
                      "mlx-community/Qwen4-35B-A3B-4bit") ||
        !exact_string(json_get(source->child, source->nchild, "revision"),
                      "8f55c0174eea7d6ee46ccaefdc1b59b219800209")) goto fail;
    /* One nonoverlapping, gapless ordered payload. Reject duplicate keys even
     * though the generic JSON parser permits them. No second address table. */
    for (int i = 0; i < files->nchild; i++) {
        const JEntry *entry = &files->child[i];
        uint64_t at, n;
        size_t name_len = (size_t)(entry->key_end - entry->key);
        if (!name_len || name_len > 96 ||
            memchr(entry->key, '/', name_len) ||
            valid_entry(entry, dir_at, &at, &n)) goto fail;
        for (int j = 0; j < i; j++) {
            const JEntry *prior = &files->child[j];
            if (prior->key_end - prior->key == (ptrdiff_t)name_len &&
                !memcmp(prior->key, entry->key, name_len)) goto fail;
        }
    }
    cursor = Q4_PREFIX;
    for (int step = 0; step < files->nchild; step++) {
        int found = 0;
        uint64_t next_bytes = 0;
        for (int i = 0; i < files->nchild; i++) {
            uint64_t at, n;
            if (valid_entry(&files->child[i], dir_at, &at, &n)) goto fail;
            if (at == cursor) { next_bytes = n; found++; }
        }
        if (found != 1) goto fail;
        cursor += next_bytes;
    }
    if (cursor != dir_at) goto fail;
    return 0;
fail:
    q4_bin_close(bin);
    return -1;
}

int q4_bin_span(const Q4Bin *bin, const char *name,
                uint64_t *offset, uint64_t *bytes) {
    const JEntry *files = files_of(bin);
    const JEntry *entry;
    if (!files || !name || !offset || !bytes) return -1;
    entry = json_get(files->child, files->nchild, name);
    return valid_entry(entry, bin->payload_end, offset, bytes);
}

static int read_json_at(const Q4Bin *bin, uint64_t offset, uint64_t bytes,
                        size_t limit, char **raw, JDoc **doc) {
    if (bytes < 2 || bytes > limit || offset > bin->payload_end ||
        bytes > bin->payload_end - offset) return -1;
    *raw = (char *)malloc((size_t)bytes + 1u);
    if (!*raw || read_at(bin->fd, *raw, (size_t)bytes, offset) ||
        memchr(*raw, 0, (size_t)bytes)) return -1;
    (*raw)[bytes] = 0;
    *doc = json_parse(*raw, (size_t)bytes);
    return *doc ? 0 : -1;
}

static const JEntry *unique_named(const JEntry *entries, int count,
                                   const char *name) {
    size_t len = strlen(name);
    const JEntry *match = NULL;
    for (int i = 0; i < count; i++) {
        const JEntry *entry = &entries[i];
        if ((size_t)(entry->key_end - entry->key) != len ||
            memcmp(entry->key, name, len)) continue;
        if (match) return NULL;
        match = entry;
    }
    return match;
}

static int config_uint(const JEntry *entries, int count,
                       const char *key, uint32_t expected,
                       uint32_t *out) {
    uint64_t value;
    if (nonnegative(unique_named(entries, count, key), &value) ||
        value != expected) return -1;
    *out = (uint32_t)value;
    return 0;
}

int q4_bin_text_config_init(const Q4Bin *bin, Q4BinTextConfig *out) {
    char *raw = NULL;
    JDoc *doc = NULL;
    const JEntry *text, *types, *ple, *rope;
    const JEntry *fields;
    int count, rc = -1;
    uint64_t at, bytes, ple_id;
    Q4BinTextConfig found = {0};
    if (!bin || !out || q4_bin_span(bin, "config.json", &at, &bytes) ||
        read_json_at(bin, at, bytes, 65536u, &raw, &doc)) goto done;
    text = unique_named(doc->root, doc->nroot, "text_config");
    if (text && text->type != 2) goto done;
    fields = text ? text->child : doc->root;
    count = text ? text->nchild : doc->nroot;
    types = unique_named(fields, count, "layer_types");
    ple = unique_named(fields, count, "ple_layer_ids");
    rope = unique_named(fields, count, "rope_parameters");
    const JEntry *eps = unique_named(fields, count, "rms_norm_eps");
    const JEntry *partial = unique_named(fields, count,
                                          "partial_rotary_factor");
    const JEntry *output_gate = unique_named(fields, count,
                                              "output_gate_type");
    if (!rope || rope->type != 2 ||
        !partial || partial->type != 0 || partial->num != 0.25 ||
        !exact_string(unique_named(rope->child, rope->nchild, "rope_type"),
                      "default") ||
        !unique_named(rope->child, rope->nchild, "rope_theta") ||
        unique_named(rope->child, rope->nchild, "rope_theta")->type != 0 ||
        unique_named(rope->child, rope->nchild, "rope_theta")->num != 10000000.0 ||
        !unique_named(rope->child, rope->nchild, "partial_rotary_factor") ||
        unique_named(rope->child, rope->nchild, "partial_rotary_factor")->type != 0 ||
        unique_named(rope->child, rope->nchild, "partial_rotary_factor")->num != partial->num ||
        !types || types->type != 3 || types->nchild != (int)Q4_TEXT_LAYERS ||
        !ple || ple->type != 3 || ple->nchild != 1 ||
        nonnegative(&ple->child[0], &ple_id) || ple_id != 2u ||
        !eps || eps->type != 0 || eps->num != 1e-6 ||
        !output_gate || !exact_string(output_gate, "sigmoid") ||
        config_uint(fields, count, "eos_token_id", 248044u,
                    &found.eos_token) ||
        config_uint(fields, count, "ngram_size", 3u,
                    &found.ngram_size) ||
        config_uint(fields, count, "heads_per_ngram", 8u,
                    &found.heads_per_ngram) ||
        config_uint(fields, count, "ngram_vocab_size_base", 10000000u,
                    &found.ngram_vocab_base) ||
        config_uint(fields, count, "ple_embed_dim", 2048u,
                    &found.ple_embed_dim) ||
        config_uint(fields, count, "hc_count", 4u, &found.hc_count) ||
        config_uint(fields, count, "ple_conv_kernel_size", 4u,
                    &found.ple_conv_kernel) ||
        config_uint(fields, count, "indexer_kv_heads", 1u,
                    &found.indexer_kv_heads) ||
        config_uint(fields, count, "indexer_head_dim", 128u,
                    &found.indexer_head_dim) ||
        config_uint(fields, count, "indexer_n_heads", 4u,
                    &found.indexer_n_heads) ||
        config_uint(fields, count, "indexer_budget", 2048u,
                    &found.indexer_budget) ||
        config_uint(fields, count, "indexer_compress_ratio", 4u,
                    &found.indexer_compress_ratio) ||
        config_uint(fields, count, "max_position_embeddings", 1048576u,
                    &found.max_position) ||
        config_uint(fields, count, "hidden_size", 2048u, &found.hidden) ||
        config_uint(fields, count, "vocab_size", 248320u, &found.vocabulary) ||
        config_uint(fields, count, "num_hidden_layers", Q4_TEXT_LAYERS,
                    &found.layers) ||
        config_uint(fields, count, "num_attention_heads", 16u,
                    &found.attention_heads) ||
        config_uint(fields, count, "num_key_value_heads", 2u,
                    &found.kv_heads) ||
        config_uint(fields, count, "head_dim", 256u, &found.head_dim) ||
        config_uint(fields, count, "num_experts", Q4_ROUTED_EXPERTS,
                    &found.experts) ||
        config_uint(fields, count, "num_experts_per_tok", 8u,
                    &found.topk) ||
        config_uint(fields, count, "moe_intermediate_size", 512u,
                    &found.expert_intermediate) ||
        config_uint(fields, count, "linear_num_key_heads", 16u,
                    &found.linear_key_heads) ||
        config_uint(fields, count, "linear_num_value_heads", 32u,
                    &found.linear_value_heads) ||
        config_uint(fields, count, "linear_key_head_dim", 128u,
                    &found.linear_key_dim) ||
        config_uint(fields, count, "linear_value_head_dim", 128u,
                    &found.linear_value_dim) ||
        config_uint(fields, count, "linear_conv_kernel_dim", 4u,
                    &found.conv_kernel) ||
        config_uint(fields, count, "full_attention_interval", 4u,
            &found.full_interval)) goto done;
    /* The pinned package omits seed; Qwen4ExpTextConfig defaults to 1234.
     * If present, require a unique matching declaration. */
    found.seed = 1234u;
    {
        int seen_seed = 0;
        for (int i = 0; i < count; i++) {
            uint64_t seed;
            if (fields[i].key_end - fields[i].key != 4 ||
                memcmp(fields[i].key, "seed", 4)) continue;
            if (++seen_seed != 1 || nonnegative(&fields[i], &seed) ||
                seed != 1234u) goto done;
        }
    }
    found.ple_layer = (uint32_t)ple_id;
    found.rms_norm_eps = (float)eps->num;
    found.rope_theta = (float)unique_named(rope->child, rope->nchild,
                                          "rope_theta")->num;
    found.rotary_dim = (uint32_t)(found.head_dim * partial->num);
    if (found.rotary_dim != 64u) goto done;
    for (unsigned i = 0; i < Q4_TEXT_LAYERS; i++) {
        unsigned full = (i + 1u) % found.full_interval == 0u;
        if (!exact_string(&types->child[i], full ? "full_attention" :
                                               "linear_attention")) goto done;
        found.full_attention[i] = (unsigned char)full;
    }
    *out = found;
    rc = 0;
done:
    json_free(doc);
    free(raw);
    return rc;
}

int q4_bin_tensor(const Q4Bin *bin, const char *name, Q4BinTensor *tensor) {
    char *index_raw = NULL, *header_raw = NULL;
    JDoc *index = NULL, *header = NULL;
    const JEntry *map, *shard_ref, *entry, *dtype, *shape, *range;
    uint64_t index_at, index_bytes, shard_at = 0, shard_bytes = 0;
    uint64_t header_bytes, begin, end, elements = 1;
    Q4BinTensor result = {0};
    char shard[40];
    int rc = -1;
    if (!bin || bin->fd < 0 || !name || !*name || strlen(name) > 256u ||
        !tensor || q4_bin_span(bin, "model.safetensors.index.json",
                               &index_at, &index_bytes) ||
        read_json_at(bin, index_at, index_bytes, Q4_INDEX_LIMIT,
                     &index_raw, &index)) goto done;
    map = unique_named(index->root, index->nroot, "weight_map");
    if (!map || map->type != 2) goto done;
    shard_ref = unique_named(map->child, map->nchild, name);
    if (!shard_ref || shard_ref->type != 1) goto done;
    for (unsigned i = 1; i <= 7; i++) {
        snprintf(shard, sizeof shard, "model-%05u-of-00007.safetensors", i);
        if (exact_string(shard_ref, shard)) break;
    }
    if (!exact_string(shard_ref, shard) ||
        q4_bin_span(bin, shard, &shard_at, &shard_bytes) || shard_bytes < 11u)
        goto done;
    /* Decode the on-disk little-endian length; do not assume host endian. */
    {
        unsigned char prefix[8];
        if (read_at(bin->fd, prefix, sizeof prefix, shard_at)) goto done;
        header_bytes = little_u64(prefix);
    }
    if (header_bytes < 2u || header_bytes > Q4_SHARD_HEADER_LIMIT ||
        header_bytes >= shard_bytes - 8u ||
        read_json_at(bin, shard_at + 8u, header_bytes, Q4_SHARD_HEADER_LIMIT,
                     &header_raw, &header)) goto done;
    entry = unique_named(header->root, header->nroot, name);
    if (!entry || entry->type != 2 || entry->nchild != 3) goto done;
    dtype = unique_named(entry->child, entry->nchild, "dtype");
    shape = unique_named(entry->child, entry->nchild, "shape");
    range = unique_named(entry->child, entry->nchild, "data_offsets");
    if (exact_string(dtype, "U32")) result.dtype = Q4_TENSOR_U32;
    else if (exact_string(dtype, "BF16")) result.dtype = Q4_TENSOR_BF16;
    else goto done;
    if (!shape || shape->type != 3 || shape->nchild < 1 ||
        shape->nchild > 8 || !range || range->type != 3 ||
        range->nchild != 2 ||
        nonnegative(&range->child[0], &begin) ||
        nonnegative(&range->child[1], &end) ||
        begin >= end || end > shard_bytes - 8u - header_bytes) goto done;
    for (int i = 0; i < shape->nchild; i++) {
        uint64_t dim;
        if (nonnegative(&shape->child[i], &dim) || !dim ||
            elements > UINT64_MAX / dim) goto done;
        elements *= dim;
        result.shape[i] = dim;
    }
    if (elements > UINT64_MAX / (uint64_t)result.dtype ||
        end - begin != elements * (uint64_t)result.dtype) goto done;
    result.offset = shard_at + 8u + header_bytes + begin;
    result.bytes = end - begin;
    result.rank = (unsigned)shape->nchild;
    *tensor = result;
    rc = 0;
done:
    json_free(header);
    free(header_raw);
    json_free(index);
    free(index_raw);
    return rc;
}

int q4_bin_source_census(const Q4Bin *bin, Q4BinSourceCensus *out) {
    char *index_raw = NULL, *header_raw = NULL;
    JDoc *index = NULL, *header = NULL;
    const JEntry *map, *metadata, *declared;
    Q4BinSourceCensus found = {0};
    uint64_t index_at, index_bytes, expected_bytes;
    int rc = -1;
    if (!bin || bin->fd < 0 || !out ||
        q4_bin_span(bin, "model.safetensors.index.json",
                    &index_at, &index_bytes) ||
        read_json_at(bin, index_at, index_bytes, Q4_INDEX_LIMIT,
                     &index_raw, &index)) goto done;
    map = unique_named(index->root, index->nroot, "weight_map");
    metadata = unique_named(index->root, index->nroot, "metadata");
    declared = metadata && metadata->type == 2 ?
        unique_named(metadata->child, metadata->nchild, "total_size") : NULL;
    if (!map || map->type != 2 || map->nchild != 2604 ||
        nonnegative(declared, &expected_bytes)) goto done;
    for (unsigned s = 1; s <= 7; s++) {
        char shard[40];
        uint64_t shard_at, shard_bytes, header_bytes;
        unsigned char prefix[8];
        int n = snprintf(shard, sizeof shard,
                         "model-%05u-of-00007.safetensors", s);
        if (n < 0 || (size_t)n >= sizeof shard ||
            q4_bin_span(bin, shard, &shard_at, &shard_bytes) ||
            shard_bytes < 11u ||
            read_at(bin->fd, prefix, sizeof prefix, shard_at)) goto done;
        header_bytes = little_u64(prefix);
        if (header_bytes < 2u || header_bytes > Q4_SHARD_HEADER_LIMIT ||
            header_bytes >= shard_bytes - 8u ||
            read_json_at(bin, shard_at + 8u, header_bytes,
                         Q4_SHARD_HEADER_LIMIT, &header_raw, &header)) goto done;
        for (int i = 0; i < header->nroot; i++) {
            const JEntry *entry = &header->root[i];
            const JEntry *shape, *range, *dtype, *reference;
            char name[257];
            uint64_t start, end, elements = 1, bytes, *bucket;
            size_t name_bytes = (size_t)(entry->key_end - entry->key);
            if (name_bytes == sizeof "__metadata__" - 1u &&
                !memcmp(entry->key, "__metadata__", name_bytes)) continue;
            if (!name_bytes || name_bytes >= sizeof name ||
                entry->type != 2 || entry->nchild != 3) goto done;
            memcpy(name, entry->key, name_bytes);
            name[name_bytes] = 0;
            if (unique_named(header->root, header->nroot, name) != entry)
                goto done;
            reference = unique_named(map->child, map->nchild, name);
            shape = unique_named(entry->child, entry->nchild, "shape");
            range = unique_named(entry->child, entry->nchild, "data_offsets");
            dtype = unique_named(entry->child, entry->nchild, "dtype");
            if (!exact_string(reference, shard) ||
                !shape || shape->type != 3 || shape->nchild < 1 ||
                shape->nchild > 8 || !range || range->type != 3 ||
                range->nchild != 2 ||
                nonnegative(&range->child[0], &start) ||
                nonnegative(&range->child[1], &end) ||
                start >= end || end > shard_bytes - 8u - header_bytes)
                goto done;
            bytes = exact_string(dtype, "U32") ? 4u :
                    exact_string(dtype, "BF16") ? 2u : 0u;
            if (!bytes) goto done;
            for (int d = 0; d < shape->nchild; d++) {
                uint64_t dim;
                if (nonnegative(&shape->child[d], &dim) || !dim ||
                    elements > UINT64_MAX / dim) goto done;
                elements *= dim;
            }
            if (elements > UINT64_MAX / bytes ||
                end - start != elements * bytes) goto done;
            for (int j = 0; j < i; j++) {
                const JEntry *prior = &header->root[j];
                const JEntry *old_range;
                uint64_t old_start, old_end;
                if (prior->key_end - prior->key ==
                        (ptrdiff_t)(sizeof "__metadata__" - 1u) &&
                    !memcmp(prior->key, "__metadata__",
                            sizeof "__metadata__" - 1u)) continue;
                old_range = prior->type == 2 ? unique_named(
                    prior->child, prior->nchild, "data_offsets") : NULL;
                if (!old_range || old_range->type != 3 ||
                    old_range->nchild != 2 ||
                    nonnegative(&old_range->child[0], &old_start) ||
                    nonnegative(&old_range->child[1], &old_end) ||
                    (start < old_end && old_start < end)) goto done;
            }
            bucket = strstr(name, ".switch_mlp.") ? &found.expert_bytes :
                     strstr(name, ".ple_embedding.ngram_embedding.") ?
                         &found.ple_bytes :
                     !strncmp(name, "model.vision_tower.", 19u) ?
                         &found.vision_bytes : &found.text_bytes;
            if (*bucket > UINT64_MAX - (end - start)) goto done;
            *bucket += end - start;
            found.tensors++;
        }
        json_free(header);
        header = NULL;
        free(header_raw);
        header_raw = NULL;
    }
    if (found.tensors != (uint32_t)map->nchild ||
        found.expert_bytes > UINT64_MAX - found.ple_bytes ||
        found.expert_bytes + found.ple_bytes >
            UINT64_MAX - found.vision_bytes ||
        found.expert_bytes + found.ple_bytes + found.vision_bytes >
            UINT64_MAX - found.text_bytes ||
        found.expert_bytes + found.ple_bytes +
            found.vision_bytes + found.text_bytes != expected_bytes)
        goto done;
    *out = found;
    rc = 0;
done:
    json_free(header);
    free(header_raw);
    json_free(index);
    free(index_raw);
    return rc;
}

int q4_bin_row_span(const Q4Bin *bin, const Q4BinTensor *tensor,
                    uint64_t row, uint64_t *offset, uint64_t *bytes) {
    uint64_t rows, row_bytes;
    if (!bin || bin->fd < 0 || !tensor || !offset || !bytes ||
        tensor->rank < 2u || tensor->rank > 8u ||
        !(rows = tensor->shape[0]) || row >= rows ||
        !tensor->bytes || tensor->bytes % rows ||
        tensor->offset < Q4_PREFIX || tensor->offset > bin->payload_end ||
        tensor->bytes > bin->payload_end - tensor->offset)
        return -1;
    row_bytes = tensor->bytes / rows;
    if (!row_bytes) return -1;
    *offset = tensor->offset + row * row_bytes;
    *bytes = row_bytes;
    return 0;
}

int q4_bin_read_bf16_vector(const Q4Bin *bin, const Q4BinTensor *source,
                            uint32_t elements, unsigned char *raw,
                            size_t capacity_bytes) {
    uint64_t bytes = (uint64_t)elements * 2u;
    if (!bin || bin->fd < 0 || !source || !raw || !elements ||
        source->rank != 1u || source->dtype != Q4_TENSOR_BF16 ||
        source->shape[0] != elements || source->bytes != bytes ||
        bytes > capacity_bytes || source->offset < Q4_PREFIX ||
        source->offset > bin->payload_end ||
        bytes > bin->payload_end - source->offset)
        return -1;
    return q4_bin_read_tensor(bin, source, raw, (size_t)bytes);
}

int q4_bin_read_bf16_row(const Q4Bin *bin, const Q4BinTensor *source,
                          uint32_t row, uint32_t columns,
                          void *raw, size_t capacity_bytes) {
    uint64_t offset, bytes;
    if (!source || !raw || !columns ||
        source->rank != 2u || source->dtype != Q4_TENSOR_BF16 ||
        source->shape[1] != columns ||
        source->shape[0] > UINT64_MAX / columns / 2u ||
        source->bytes != source->shape[0] * columns * 2u ||
        q4_bin_row_span(bin, source, row, &offset, &bytes) ||
        bytes != (uint64_t)columns * 2u || bytes > capacity_bytes)
        return -1;
    if (!source->data) return -1;
    memcpy(raw, source->data + (offset - source->offset), (size_t)bytes);
    return 0;
}

static int affine_shape(const Q4BinTensor *t, Q4TensorDtype dtype,
                        uint64_t rows, uint64_t cols) {
    return t->dtype == dtype && t->rank == 2u &&
        t->shape[0] == rows && t->shape[1] == cols;
}

static int disjoint(const Q4BinTensor *a, const Q4BinTensor *b) {
    return a->offset < b->offset ? a->bytes <= b->offset - a->offset :
                                   b->bytes <= a->offset - b->offset;
}

static int affine_parts(const Q4Bin *bin, const char *base,
                        Q4BinAffine *found) {
    char name[257];
    const char *suffixes[3] = {".weight", ".scales", ".biases"};
    Q4BinTensor *parts[3] = {&found->values, &found->scales, &found->biases};
    size_t base_len;
    if (!bin || !base || !found) return -1;
    base_len = strlen(base);
    if (!base_len || base_len > sizeof name - sizeof ".scales") return -1;
    for (unsigned i = 0; i < 3u; i++) {
        memcpy(name, base, base_len);
        memcpy(name + base_len, suffixes[i], strlen(suffixes[i]) + 1u);
        if (q4_bin_tensor(bin, name, parts[i])) return -1;
    }
    return 0;
}

static int affine_disjoint(const Q4BinAffine *found) {
    return disjoint(&found->values, &found->scales) &&
        disjoint(&found->values, &found->biases) &&
        disjoint(&found->scales, &found->biases);
}

int q4_bin_affine_q4(const Q4Bin *bin, const char *base,
                     uint64_t rows, uint64_t columns, Q4BinAffine *out) {
    Q4BinAffine found;
    if (!out || !rows || !columns || columns % 64u ||
        affine_parts(bin, base, &found)) return -1;
    if (!affine_shape(&found.values, Q4_TENSOR_U32, rows, columns / 8u) ||
        !affine_shape(&found.scales, Q4_TENSOR_BF16, rows, columns / 64u) ||
        !affine_shape(&found.biases, Q4_TENSOR_BF16, rows, columns / 64u) ||
        !affine_disjoint(&found)) return -1;
    *out = found;
    return 0;
}

static int affine_expert_shape(const Q4BinTensor *t, Q4TensorDtype dtype,
                               uint64_t experts, uint64_t rows, uint64_t cols) {
    return t->dtype == dtype && t->rank == 3u &&
        t->shape[0] == experts && t->shape[1] == rows && t->shape[2] == cols;
}

int q4_bin_affine_q4_experts(const Q4Bin *bin, const char *base,
                             uint64_t experts, uint64_t rows,
                             uint64_t columns, Q4BinAffine *out) {
    Q4BinAffine found;
    if (!out || !experts || !rows || !columns || columns % 64u ||
        affine_parts(bin, base, &found)) return -1;
    if (!affine_expert_shape(&found.values, Q4_TENSOR_U32,
                             experts, rows, columns / 8u) ||
        !affine_expert_shape(&found.scales, Q4_TENSOR_BF16,
                             experts, rows, columns / 64u) ||
        !affine_expert_shape(&found.biases, Q4_TENSOR_BF16,
                             experts, rows, columns / 64u) ||
        !affine_disjoint(&found)) return -1;
    *out = found;
    return 0;
}

int q4_bin_affine_q4_expert(const Q4Bin *bin, const Q4BinAffine *whole,
                            uint64_t expert, Q4BinAffine *out) {
    Q4BinAffine selected;
    const Q4BinTensor *src[3];
    Q4BinTensor *dst[3];
    uint64_t count, rows, groups;
    if (!bin || !whole || !out || whole->values.rank != 3u) return -1;
    count = whole->values.shape[0];
    rows = whole->values.shape[1];
    groups = whole->scales.shape[2];
    if (!count || expert >= count || !rows || !groups ||
        groups > UINT64_MAX / 8u ||
        !affine_expert_shape(&whole->values, Q4_TENSOR_U32,
                             count, rows, groups * 8u) ||
        !affine_expert_shape(&whole->scales, Q4_TENSOR_BF16,
                             count, rows, groups) ||
        !affine_expert_shape(&whole->biases, Q4_TENSOR_BF16,
                             count, rows, groups) ||
        !affine_disjoint(whole)) return -1;
    src[0] = &whole->values; src[1] = &whole->scales;
    src[2] = &whole->biases;
    dst[0] = &selected.values; dst[1] = &selected.scales;
    dst[2] = &selected.biases;
    for (unsigned i = 0; i < 3u; i++) {
        uint64_t offset, bytes;
        if (q4_bin_row_span(bin, src[i], expert, &offset, &bytes)) return -1;
        *dst[i] = *src[i];
        dst[i]->offset = offset;
        dst[i]->bytes = bytes;
        if (src[i]->data) dst[i]->data += offset - src[i]->offset;
        dst[i]->shape[0] = rows;
        dst[i]->shape[1] = src[i]->shape[2];
        dst[i]->shape[2] = 0u;
        dst[i]->rank = 2u;
    }
    *out = selected;
    return 0;
}

int q4_bin_affine_q4_row(const Q4Bin *bin, const Q4BinAffine *whole,
                         uint64_t row, Q4BinAffine *out) {
    Q4BinAffine selected;
    const Q4BinTensor *src[3];
    Q4BinTensor *dst[3];
    uint64_t rows, groups;
    if (!bin || !whole || !out) return -1;
    rows = whole->values.shape[0];
    groups = whole->scales.shape[1];
    if (!rows || row >= rows || !groups || groups > UINT64_MAX / 8u ||
        !affine_shape(&whole->values, Q4_TENSOR_U32, rows, groups * 8u) ||
        !affine_shape(&whole->scales, Q4_TENSOR_BF16, rows, groups) ||
        !affine_shape(&whole->biases, Q4_TENSOR_BF16, rows, groups) ||
        !affine_disjoint(whole)) return -1;
    src[0] = &whole->values; src[1] = &whole->scales;
    src[2] = &whole->biases;
    dst[0] = &selected.values; dst[1] = &selected.scales;
    dst[2] = &selected.biases;
    for (unsigned i = 0; i < 3u; i++) {
        uint64_t offset, bytes;
        if (q4_bin_row_span(bin, src[i], row, &offset, &bytes)) return -1;
        *dst[i] = *src[i];
        dst[i]->offset = offset;
        dst[i]->bytes = bytes;
        if (src[i]->data) dst[i]->data += offset - src[i]->offset;
        dst[i]->shape[0] = 1u;
    }
    *out = selected;
    return 0;
}

int q4_bin_source_book_init(const Q4Bin *bin, Q4BinSourceBook *out) {
    Q4BinSourceBook found = {0};
    Q4BinTextConfig config;
    static const char *const projections[Q4_EXPERT_PROJECTIONS] = {
        "gate_proj", "up_proj", "down_proj"
    };
    if (!bin || bin->fd < 0 || !out ||
        q4_bin_text_config_init(bin, &config) || !config.ple_layer)
        return -1;
    for (unsigned layer = 0; layer < Q4_TEXT_LAYERS; layer++) {
        const Q4BinTensor *components[Q4_EXPERT_PROJECTIONS * 3u];
        uint64_t per_expert = 0;
        for (unsigned projection = 0; projection < Q4_EXPERT_PROJECTIONS;
             projection++) {
            Q4BinAffine *triplet = &found.layer[layer][projection];
            char name[128];
            unsigned rows = projection == 2u ? 2048u : 512u;
            unsigned cols = projection == 2u ? 512u : 2048u;
            int n = snprintf(name, sizeof name,
                "model.layers.%u.mlp.switch_mlp.%s", layer,
                projections[projection]);
            if (n < 0 || (size_t)n >= sizeof name ||
                q4_bin_affine_q4_experts(bin, name, Q4_ROUTED_EXPERTS,
                                          rows, cols, triplet)) return -1;
            components[3u * projection] = &triplet->values;
            components[3u * projection + 1u] = &triplet->scales;
            components[3u * projection + 2u] = &triplet->biases;
        }
        for (unsigned i = 0; i < Q4_EXPERT_PROJECTIONS * 3u; i++) {
            const Q4BinTensor *part = components[i];
            Q4ExpertSeatSegment *segment =
                &found.expert_seat[i / 3u][i % 3u];
            uint64_t part_bytes;
            if (part->bytes % Q4_ROUTED_EXPERTS ||
                part->bytes / Q4_ROUTED_EXPERTS >
                    UINT64_MAX - per_expert) return -1;
            part_bytes = part->bytes / Q4_ROUTED_EXPERTS;
            if (layer && (segment->offset != per_expert ||
                          segment->bytes != part_bytes)) return -1;
            segment->offset = per_expert;
            segment->bytes = part_bytes;
            per_expert += part_bytes;
            for (unsigned j = 0; j < i; j++)
                if (!disjoint(part, components[j])) return -1;
        }
        if (!per_expert || per_expert > UINT64_MAX / Q4_ROUTED_EXPERTS ||
            (layer && per_expert != found.expert_bytes)) return -1;
        found.expert_bytes = per_expert;
    }
    found.layer_bytes = found.expert_bytes * Q4_ROUTED_EXPERTS;
    if (q4_bin_affine_q4(bin, "model.embed_tokens", 248320u, 2048u,
                          &found.embedding) ||
        q4_bin_affine_q4(bin, "lm_head", 248320u, 2048u,
                          &found.head)) return -1;
    for (unsigned table = 0; table < Q4_PLE_TABLES; table++) {
        char name[128];
        char weight_name[140];
        Q4BinTensor weights;
        Q4BinAffine *triplet = &found.ple[table];
        int n = snprintf(name, sizeof name,
            "model.layers.%u.ple.ple_embedding.ngram_embedding.%u",
            config.ple_layer - 1u, table);
        if (n < 0 || (size_t)n >= sizeof name ||
            snprintf(weight_name, sizeof weight_name, "%s.weight", name) >=
                (int)sizeof weight_name ||
            q4_bin_tensor(bin, weight_name, &weights) ||
            weights.dtype != Q4_TENSOR_U32 || weights.rank != 2u ||
            weights.shape[1] != 16u ||
            q4_bin_affine_q4(bin, name, weights.shape[0], 128u, triplet))
            return -1;
        const Q4BinTensor *parts[3] = {
            &triplet->values, &triplet->scales, &triplet->biases
        };
        for (unsigned i = 0; i < 3u; i++) {
            if (parts[i]->bytes > UINT64_MAX - found.ple_source_bytes)
                return -1;
            found.ple_source_bytes += parts[i]->bytes;
        }
    }
    {
        uint64_t tokenizer_at;
        if (q4_bin_span(bin, "tokenizer.json", &tokenizer_at,
                        &found.tokenizer_source_bytes) ||
            !found.tokenizer_source_bytes) return -1;
    }
    if (q4_bin_trunk_bind(bin, &config, &found)) return -1;
    *out = found;
    return 0;
}

int q4_bin_read_ple_rows(const Q4Bin *bin, const Q4BinSourceBook *source,
                         const uint64_t rows[Q4_PLE_TABLES],
                         Q4PleRowSeat seats[Q4_PLE_TABLES]) {
    Q4BinAffine selected[Q4_PLE_TABLES];
    if (!bin || bin->fd < 0 || !source || !rows || !seats) return -1;
    for (unsigned table = 0; table < Q4_PLE_TABLES; table++) {
        Q4BinAffine *row = &selected[table];
        if (q4_bin_affine_q4_row(bin, &source->ple[table], rows[table], row) ||
            row->values.bytes != sizeof seats[table].values ||
            row->scales.bytes != sizeof seats[table].scales ||
            row->biases.bytes != sizeof seats[table].biases)
            return -1;
    }
    for (unsigned table = 0; table < Q4_PLE_TABLES; table++) {
        const Q4BinAffine *row = &selected[table];
        if (q4_bin_read_tensor(bin, &row->values, seats[table].values, sizeof seats[table].values) ||
            q4_bin_read_tensor(bin, &row->scales, seats[table].scales, sizeof seats[table].scales) ||
            q4_bin_read_tensor(bin, &row->biases, seats[table].biases, sizeof seats[table].biases))
            return -1;
    }
    return 0;
}

int q4_bin_read_embedding_row(const Q4Bin *bin,
                               const Q4BinSourceBook *source,
                               uint32_t token, Q4TokenRowSeat *seat) {
    Q4BinAffine row;
    if (!bin || bin->fd < 0 || !source || !seat ||
        q4_bin_affine_q4_row(bin, &source->embedding, token, &row) ||
        row.values.bytes != sizeof seat->values ||
        row.scales.bytes != sizeof seat->scales ||
        row.biases.bytes != sizeof seat->biases) return -1;
    if (q4_bin_read_tensor(bin, &row.values, seat->values, sizeof seat->values) ||
        q4_bin_read_tensor(bin, &row.scales, seat->scales, sizeof seat->scales) ||
        q4_bin_read_tensor(bin, &row.biases, seat->biases, sizeof seat->biases)) return -1;
    return 0;
}

int q4_bin_read_mapped(const Q4Bin *bin, uint64_t offset, size_t bytes, unsigned char *dst) {
    if (!bin || bin->fd < 0 || !dst || !bytes || offset < Q4_PREFIX ||
        offset > bin->payload_end || bytes > bin->payload_end - offset) return -1;
    return read_at(bin->fd, dst, bytes, offset);
}

int q4_bin_read_slice(const Q4Bin *bin, uint64_t offset, size_t bytes,
                      unsigned char *dst) {
    if (!bin || bin->fd < 0 || !dst || !bytes || offset < Q4_PREFIX ||
        offset > bin->payload_end || bytes > bin->payload_end - offset ||
        offset > INT64_MAX || bytes > (uint64_t)INT64_MAX - offset) return -1;
    static unsigned char staging[8u*1024u*1024u];
    while (bytes) {
        size_t take = bytes < sizeof staging ? bytes : sizeof staging;
        if (read_at(bin->fd, staging, take, offset) || gpu_upload(dst, staging, take)) return -1;
        dst += take; offset += take; bytes -= take;
    }
    return 0;
}

int q4_bin_read_tensor(const Q4Bin *bin, const Q4BinTensor *tensor,
                       void *seat, size_t bytes) {
    if (!bin || bin->fd < 0 || !tensor || !seat || !bytes ||
        tensor->bytes != bytes || tensor->offset < Q4_PREFIX ||
        tensor->offset > bin->payload_end || bytes > bin->payload_end - tensor->offset)
        return -1;
    if (!tensor->data) return read_at(bin->fd, seat, bytes, tensor->offset);
    memcpy(seat, tensor->data, bytes);
    return 0;
}

int q4_bin_read_affine_rows(const Q4Bin *bin, const Q4BinAffine *source,
                            uint32_t first, uint32_t count,
                            void *values, size_t value_capacity,
                            void *scales, size_t scale_capacity,
                            void *biases, size_t bias_capacity) {
    const Q4BinTensor *parts[3];
    void *seats[3];
    size_t capacities[3];
    uint64_t offsets[3], bytes[3];
    if (!bin || bin->fd < 0 || !source || !values || !scales || !biases ||
        !count) return -1;
    parts[0] = &source->values;
    parts[1] = &source->scales;
    parts[2] = &source->biases;
    seats[0] = values; seats[1] = scales; seats[2] = biases;
    capacities[0] = value_capacity;
    capacities[1] = scale_capacity;
    capacities[2] = bias_capacity;
    /* Check all components and all destination sizes BEFORE the first read. */
    for (unsigned i = 0; i < 3u; i++) {
        uint64_t last_offset, last_bytes;
        if (parts[i]->rank != 2u ||
            q4_bin_row_span(bin, parts[i], first, &offsets[i], &bytes[i]) ||
            q4_bin_row_span(bin, parts[i],
                             (uint64_t)first + count - 1u,
                             &last_offset, &last_bytes) ||
            !bytes[i] || bytes[i] != last_bytes ||
            bytes[i] > SIZE_MAX / count ||
            bytes[i] * count > capacities[i] ||
            last_offset < offsets[i] ||
            last_offset - offsets[i] != (uint64_t)(count - 1u) * bytes[i])
            return -1;
    }
    for (unsigned i = 0; i < 3u; i++) {
        if (!parts[i]->data) return -1;
        memcpy(seats[i], parts[i]->data + (offsets[i] - parts[i]->offset), bytes[i] * count);
    }
    return 0;
}

static int read_expert_parts(const Q4Bin *bin, const Q4BinSourceBook *source,
                             uint32_t layer, uint32_t expert,
                             unsigned char *seat, size_t seat_capacity) {
    Q4BinAffine selected[Q4_EXPERT_PROJECTIONS];
    if (!bin || bin->fd < 0 || !source ||
        layer >= Q4_TEXT_LAYERS || expert >= Q4_ROUTED_EXPERTS ||
        !source->expert_bytes || (seat && source->expert_bytes > seat_capacity))
        return -1;
    /* Validate the whole selected source/seat mapping before writing bytes. */
    for (unsigned projection = 0; projection < Q4_EXPERT_PROJECTIONS;
         projection++) {
        const Q4BinTensor *parts[3];
        if (q4_bin_affine_q4_expert(bin, &source->layer[layer][projection],
                                    expert, &selected[projection])) return -1;
        parts[0] = &selected[projection].values;
        parts[1] = &selected[projection].scales;
        parts[2] = &selected[projection].biases;
        for (unsigned component = 0; component < 3u; component++) {
            const Q4ExpertSeatSegment *seg =
                &source->expert_seat[projection][component];
            if (seg->offset > source->expert_bytes || !seg->bytes ||
                seg->bytes > source->expert_bytes - seg->offset ||
                parts[component]->bytes != seg->bytes ||
                (!seat && !parts[component]->data)) return -1;
#if defined(__APPLE__)
            /* As in Gemma's selected reader, advise only this miss. MLX
             * stores the nine fragments apart: queue them before the first
             * blocking read. Only completed reads can publish a seat. */
            if (seg->bytes <= INT_MAX) {
                struct radvisory hint = {
                    .ra_offset = (off_t)parts[component]->offset,
                    .ra_count = (int)seg->bytes
                };
                (void)fcntl(bin->fd, F_RDADVISE, &hint);
            }
#endif
        }
    }
    for (unsigned projection = 0; projection < Q4_EXPERT_PROJECTIONS;
         projection++) {
        const Q4BinTensor *parts[3] = {
            &selected[projection].values, &selected[projection].scales,
            &selected[projection].biases
        };
        for (unsigned component = 0; component < 3u; component++) {
            const Q4ExpertSeatSegment *seg =
                &source->expert_seat[projection][component];
            unsigned char *dst = seat ? seat + (size_t)seg->offset : parts[component]->data;
            if (read_at(bin->fd, dst,
                        (size_t)seg->bytes, parts[component]->offset))
                return -1;
        }
    }
    return 0;
}

int q4_bin_read_expert(const Q4Bin *bin, const Q4BinSourceBook *source,
                       uint32_t layer, uint32_t expert,
                       void *seat, size_t seat_capacity) {
    if (!seat) return -1;
    return read_expert_parts(bin, source, layer, expert, seat, seat_capacity);
}

int q4_bin_read_bank_expert(const Q4Bin *bin, const Q4BinSourceBook *source,
                            uint32_t layer, uint32_t expert) {
    return read_expert_parts(bin, source, layer, expert, NULL, 0);
}

/* Read source-contiguous components into existing strided bank seats. */
static int readv_at(int fd, struct iovec *iov, int count,
                    uint64_t offset, uint64_t bytes) {
    int first = 0;
    if (offset > INT64_MAX || bytes > SSIZE_MAX ||
        bytes > (uint64_t)INT64_MAX - offset) return -1;
    while (first < count) {
        ssize_t n = preadv(fd, iov + first, count - first, (off_t)offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0 || (uint64_t)n > bytes) return -1;
        offset += (uint64_t)n;
        bytes -= (uint64_t)n;
        while (n > 0) {
            if ((size_t)n >= iov[first].iov_len) {
                n -= (ssize_t)iov[first].iov_len;
                first++;
            } else {
                iov[first].iov_base =
                    (unsigned char *)iov[first].iov_base + (size_t)n;
                iov[first].iov_len -= (size_t)n;
                n = 0;
            }
        }
    }
    return bytes == 0 ? 0 : -1;
}

int q4_bin_read_expert_layer_range(const Q4Bin *bin,
                             const Q4BinSourceBook *source, uint32_t layer,
                             void *bank, size_t bank_capacity,
                             uint64_t process_limit_bytes,
                             uint32_t first_expert, uint32_t end_expert) {
    /* POSIX guarantees 16 iovecs; only the existing bank holds payload. */
    enum { BATCH = 16 };
    struct iovec iov[BATCH];
    if (!bin || bin->fd < 0 || !source || !bank ||
        layer >= Q4_TEXT_LAYERS || !process_limit_bytes ||
        first_expert >= end_expert || end_expert > Q4_ROUTED_EXPERTS ||
        first_expert % BATCH || end_expert % BATCH ||
        !source->expert_bytes ||
        source->expert_bytes > SIZE_MAX / Q4_ROUTED_EXPERTS ||
        source->layer_bytes != Q4_ROUTED_EXPERTS * source->expert_bytes ||
        source->layer_bytes > bank_capacity ||
        q4_memory_sample_within_limit(process_limit_bytes, NULL)) return -1;
    /* These are the original bin spans bound by q4_bin_source_book_init at
     * startup. Check every source/component before modifying either bank. */
    for (unsigned projection = 0; projection < Q4_EXPERT_PROJECTIONS;
         projection++) {
        const Q4BinAffine *whole = &source->layer[layer][projection];
        const Q4BinTensor *part[3] = {
            &whole->values, &whole->scales, &whole->biases
        };
        for (unsigned component = 0; component < 3u; component++) {
            const Q4ExpertSeatSegment *seg =
                &source->expert_seat[projection][component];
            const Q4BinTensor *p = part[component];
            if (!seg->bytes || seg->offset > source->expert_bytes ||
                seg->bytes > source->expert_bytes - seg->offset ||
                seg->bytes > SSIZE_MAX / BATCH ||
                p->rank != 3u || p->shape[0] != Q4_ROUTED_EXPERTS ||
                seg->bytes > UINT64_MAX / Q4_ROUTED_EXPERTS ||
                p->bytes != seg->bytes * Q4_ROUTED_EXPERTS ||
                p->offset > INT64_MAX || p->offset > bin->payload_end ||
                p->bytes > bin->payload_end - p->offset ||
                p->bytes > (uint64_t)INT64_MAX - p->offset)
                return -1;
        }
    }
    for (unsigned projection = 0; projection < Q4_EXPERT_PROJECTIONS;
         projection++) {
        const Q4BinAffine *whole = &source->layer[layer][projection];
        const Q4BinTensor *part[3] = {
            &whole->values, &whole->scales, &whole->biases
        };
        for (unsigned component = 0; component < 3u; component++) {
            const Q4ExpertSeatSegment *seg =
                &source->expert_seat[projection][component];
            for (unsigned base = first_expert; base < end_expert;
                 base += BATCH) {
                uint64_t start = part[component]->offset +
                                 (uint64_t)base * seg->bytes;
                for (unsigned j = 0; j < BATCH; j++) {
                    unsigned expert = base + j;
                    iov[j].iov_base = (unsigned char *)bank +
                        (size_t)expert * (size_t)source->expert_bytes +
                        (size_t)seg->offset;
                    iov[j].iov_len = (size_t)seg->bytes;
                }
                if (readv_at(bin->fd, iov, BATCH, start,
                             BATCH * seg->bytes))
                    return -1;
            }
            if (q4_memory_sample_within_limit(process_limit_bytes, NULL))
                return -1;
        }
    }
    return 0;
}

int q4_bin_read_expert_layer(const Q4Bin *bin,
                             const Q4BinSourceBook *source, uint32_t layer,
                             void *bank, size_t bank_capacity,
                             uint64_t process_limit_bytes) {
    return q4_bin_read_expert_layer_range(bin, source, layer, bank,
        bank_capacity, process_limit_bytes, 0u, Q4_ROUTED_EXPERTS);
}

int q4_bin_load_tokenizer(const Q4Bin *bin, SaltTokenizer *tokenizer) {
    uint64_t at, n;
    if (!bin || bin->fd < 0 || !tokenizer ||
        q4_bin_span(bin, "tokenizer.json", &at, &n) || n > (1u << 30))
        return -1;
    return salt_tokenizer_load_fd_span(tokenizer, bin->fd, at, (size_t)n);
}

void q4_bin_close(Q4Bin *bin) {
    if (!bin) return;
    json_free(bin->directory);
    free(bin->directory_bytes);
    if (bin->fd >= 0) close(bin->fd);
    memset(bin, 0, sizeof *bin);
    bin->fd = -1;
}
