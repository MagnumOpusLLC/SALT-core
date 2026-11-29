# SALT-core design documents

SALT-core contains only the current public design and package documentation.
Historical discussions, experiment reports, transcripts, benchmark ledgers,
work orders, host notes, and raw qualification artifacts remain outside this
repository.

## Current design

1. [`../README.md`](../README.md) — project entry, build, package, serving, and
   repository boundary.
2. [`ARCHITECTURE.md`](ARCHITECTURE.md) — authoritative execution, resource,
   backend, state, and service ownership.
3. [`TERMINOLOGY.md`](TERMINOLOGY.md) — canonical B/N/F/Q/W/X, TARGET, DPR, and
   model-recipe vocabulary.
4. [`COGNITIVE-STATE-RISK.md`](COGNITIVE-STATE-RISK.md) — responsible-use boundary
   for persistent KV and agent state.
5. [`../models/README.md`](../models/README.md) — model-owned package contracts.

Runtime source and checked-in model recipes are operational authority. These
documents define design and public interfaces; they do not record historical
performance or experiment outcomes.
