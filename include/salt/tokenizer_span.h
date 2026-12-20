#ifndef SALT_TOKENIZER_SPAN_H
#define SALT_TOKENIZER_SPAN_H

#include "tokenizer.h"

/* Initialization-only load from a bounded span of an authenticated bin.
 * The caller retains the descriptor; no pathname or extraction file is used. */
int salt_tokenizer_load_fd_span(SaltTokenizer *t, int fd,
                                uint64_t offset, size_t bytes);

#endif
