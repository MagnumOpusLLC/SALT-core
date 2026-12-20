#include "manifest_binding.h"
#include "salt/manifest.h"

#include <string.h>

typedef struct Q4ManifestSource {
    const Q4Bin *bin;
    const Q4BinSourceBook *book;
} Q4ManifestSource;

static int q4_manifest_expert(void *opaque, uint32_t layer, uint32_t expert,
                              SaltManifestExpertSource *out) {
    const Q4ManifestSource *source = (const Q4ManifestSource *)opaque;
    Q4BinAffine projection[Q4_EXPERT_PROJECTIONS];
    SaltManifestExpertSource entry;
    if (!source || !source->bin || !source->book || !out ||
        layer >= Q4_TEXT_LAYERS || expert >= Q4_ROUTED_EXPERTS)
        return -1;
    for (unsigned i = 0; i < Q4_EXPERT_PROJECTIONS; i++)
        if (q4_bin_affine_q4_expert(source->bin,
                &source->book->layer[layer][i], expert, &projection[i]))
            return -1;
    memset(&entry, 0, sizeof entry);
    entry.logical_id = (uint64_t)layer * Q4_ROUTED_EXPERTS + expert;
    entry.gate_value = projection[0].values.offset;
    entry.gate_scale = projection[0].scales.offset;
    entry.gate_bias = projection[0].biases.offset;
    entry.up_value = projection[1].values.offset;
    entry.up_scale = projection[1].scales.offset;
    entry.up_bias = projection[1].biases.offset;
    entry.down_value = projection[2].values.offset;
    entry.down_scale = projection[2].scales.offset;
    entry.down_bias = projection[2].biases.offset;
    *out = entry;
    return 0;
}

int q4_manifest_bind(const Q4Bin *bin, const Q4BinSourceBook *source,
                     const Q4BinTextConfig *config,
                     const SaltTextTokenProgram *program,
                     uint32_t maximum_context) {
    Q4ManifestSource context;
    SaltManifestTokenBind bind;
    if (!bin || !source || !config || !program || !program->ready ||
        config->layers != Q4_TEXT_LAYERS ||
        config->experts != Q4_ROUTED_EXPERTS ||
        program->layer_count != config->layers || !maximum_context)
        return -1;
    context.bin = bin;
    context.book = source;
    memset(&bind, 0, sizeof bind);
    bind.program = program;
    bind.hidden = config->hidden;
    bind.vocabulary = config->vocabulary;
    bind.maximum_context = maximum_context;
    bind.experts_per_layer = config->experts;
    bind.model_context = &context;
    bind.expert_source = q4_manifest_expert;
    return salt_manifest_bind_token_program(&bind);
}
