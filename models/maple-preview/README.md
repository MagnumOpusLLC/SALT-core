# Maple preview package

Maple preview is a CPU-only INT2 model package. Its registry descriptor keeps
`runtime_ready=false`; presence in SALT-core exposes the package interface and
native state path without promoting it as a generally supported deployment.

## Package and runtime policy

`models/maple-preview/engine.config` owns the current package policy:

```text
MODEL=maple-preview
QUANT=row-int2
SALT_GPU=0
MAPLE_CONTEXT=2048
MAPLE_PREFILL_B=16
MAPLE_WORKERS=8
MAPLE_EXPERT_SLOTS=2504
MAPLE_TOKENIZER_LAYOUT=compact-merges-v1
MAPLE_RSS_LIMIT_BYTES=3500000000
MAPLE_OUTPUT_CAP=1000
```

Expert slots are a bounded demand-selected capacity, not preload and not a copied
weight pool. The INT2 path uses the shared quant row-batch interface and model-owned
bindings over canonical package offsets. CPU is the only admitted backend.

The tokenizer runtime is a derived model-local artifact. It preserves vocabulary
IDs, merge ranks, and added-token semantics while expressing merges in the format
consumed by the portable C tokenizer. Its receipt binds both source and derived
identities.

## Setup

Use a dedicated workspace and absolute project Python:

```bash
export MAPLE_ROOT=/path/to/maple-workspace
export SALT_BUILD_PYTHON=/absolute/path/to/python3
export SALT_SERVER_PYTHON="$SALT_BUILD_PYTHON"
export MAPLE_BIN_DIR="$MAPLE_ROOT/bin"
cd "$MAPLE_ROOT/repo"

"$SALT_BUILD_PYTHON" models/maple-preview/setup.py fetch \
  --source "$MAPLE_ROOT/weights/colibri-int2"
"$SALT_BUILD_PYTHON" models/maple-preview/setup.py import \
  --source "$MAPLE_ROOT/weights/colibri-int2" \
  --package "$MAPLE_ROOT/packages/int2-v1"
"$SALT_BUILD_PYTHON" models/maple-preview/setup.py prepare-tokenizer \
  --package "$MAPLE_ROOT/packages/int2-v1"
bash models/maple-preview/build.sh
```

Setup operations refuse existing outputs; do not overwrite a materialized package
or receipt.

## Serve

```bash
SALT_GPU=0 bash server/serve-launch.sh --backend maple \
  --host 127.0.0.1 --port 18095 \
  --maple-package "$MAPLE_ROOT/packages/int2-v1" \
  --maple-runner "$MAPLE_ROOT/bin/maple-server"
```

The service is loopback-only. `/v1/state/reset`, `/v1/state/export`, and
`/v1/state/import` operate on the native session and require explicit named
actions. The model package owns graph, INT2 tensor bindings, tokenizer policy,
and state layout; the shared engine owns resources, deterministic execution,
sampling, and commit.
