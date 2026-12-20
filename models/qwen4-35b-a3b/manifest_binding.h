#ifndef SALT_QWEN4_MANIFEST_BINDING_H
#define SALT_QWEN4_MANIFEST_BINDING_H

#include "bin.h"
#include "salt/text_token.h"

/* Startup only: snapshot the compiled operation and original-bin expert
 * addresses in the engine-owned manifest book. No payload reads or outputs. */
int q4_manifest_bind(const Q4Bin *bin, const Q4BinSourceBook *source,
                     const Q4BinTextConfig *config,
                     const SaltTextTokenProgram *program,
                     uint32_t maximum_context);

#endif
