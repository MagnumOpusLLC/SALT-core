# Gemma 4 26B-A4B package

Model/package authority for Salt's `gemma-4-26b-a4b-it` backend.

```text
native arithmetic authority: portable C99
operating default: CPU
portable writable state: G4KVC006
legacy read-only state: G4KVC005 / G4KVC004
mindset default without attachment: empty prefix
runtime_ready: true
```

## Model contract

- 30 text layers: 25 sliding-window and five full-attention layers;
- hidden width 2816;
- parallel dense and routed GeGLU branches;
- 128 routed experts, top-k 8, routed width 704, dense width 2112;
- Gemma router normalization, residual/post-norm order, and tied head;
- BF16 vision tower and affine-Q4 vision-to-text projection;
- exact image-token insertion for the canonical 384×384 image geometry;
- configured terminal IDs 1, 50, and 106.

Malformed roles, tensor dtype/shape/extent drift, unsupported preprocessing,
nonfinite execution, or compatibility mismatch fail closed.

## Source tracks

### MLX affine-Q4

Source authority: [`mlx4-source/source-contract.json`](mlx4-source/source-contract.json).
MLX describes the external weight encoding; it is not the runtime backend. The
imported expert pool remains the canonical routed payload. State compatibility is
bound by [`kv-cache-compat.json`](kv-cache-compat.json).

### NVFP4

Source authority: [`nvfp4-source/source-contract.json`](nvfp4-source/source-contract.json).
Portable C99 owns E2M1/E4M3FN decoding, activation group-16 Q/DQ, reciprocal
divisor semantics, and canonical projection folds. State compatibility is bound
by [`kv-cache-compat-nvfp4.json`](kv-cache-compat-nvfp4.json).

The two quantization tracks are not state-compatible. Cross-track import fails.

## Package map

| Path | Role |
|---|---|
| `engine.config` | model defaults and compatibility blueprint |
| `configs/mac/engine.config` | Darwin CPU policy |
| `configs/mac-metal/engine.config` | bounded Metal policy |
| `configs/ec2/engine.config` | Linux CPU policy |
| `configs/spark/engine.config` | registered CUDA policy |
| `configs/spark-hmm/engine.config` | pageable-HMM CUDA policy |
| `configs/spark-hmm-vision/engine.config` | CPU-text/CUDA-vision policy |
| `configs/rocm/engine.config` | HIP/ROCm policy |
| `package-plan.json` | model/package geometry contract |
| `mlx4-source/`, `nvfp4-source/` | external source authority metadata |
| `mlx4-package/source-role-contract.json` | imported package role closure |
| `kv-cache-compat*.json` | quant-scoped state compatibility |
| `server.config` | serving defaults and limits |

Production weights, tokenizers, imported pools, and receipts remain external and
read-only.

## Recipe semantics

Every platform recipe is merged over `engine.config`. Values are model/platform
policy, not portable-engine constants.

- `SALT_GEMMA_COMPUTE_NODE=cpu|full` selects physical compute intent. A requested
  full backend fails closed rather than silently substituting CPU model work.
- `SALT_PREFILL_B` is the logical prompt-chunk cap; backend stage caps may be
  smaller without changing prompt order or KV.
- `SALT_TARGET_ROUTE_N/F/Q` configures the NFQ proposal/search surface.
- `SALT_TARGET_X` independently caps causal X-TARGET rows.
- `SALT_TARGET_GPU_PROGRAM` selects the complete GPU TARGET realization.
- `SALT_TEXT_FINE_TOKEN` selects the complete fine-grained ordinary-token control.
- `SALT_GEMMA_MEMORY_LIMIT_GB` is an all-inclusive decimal current-RSS ceiling;
  resident file-backed pages count.
- `SALT_EXPERT_BUDGET_GB` bounds admitted expert seats; it does not promise that
  every mapped page is resident.
- `SALT_METAL_SELECTED_RESIDENCY_SET=1` attaches existing cache-owned selected
  expert views to one initialization-owned Metal residency set; it creates no
  payload, cache, mapping, lease, or state authority.

Canonical B/N/F/Q/W/X definitions are in
[`../../docs/TERMINOLOGY.md`](../../docs/TERMINOLOGY.md).

## Validate source and package authority

```bash
python3 tools/gemma4-package.py validate-plan
python3 tools/gemma4-mlx4-source.py validate-source \
  --source-dir /path/to/pinned/mlx4/source
python3 tools/gemma4-nvfp4-source.py validate-download \
  --source-dir /path/to/pinned/nvfp4/source
make gemma4-build-receipts
```

## Serve

```bash
bash server/serve-launch.sh --backend gemma4 \
  --gemma-source-dir /path/to/pinned-source \
  --gemma-pool /path/to/imported/pool.bin \
  --gemma-context-tokens 512 \
  --gemma-max-output-tokens 128
```

The generic server owns admission, HTTP/SSE framing, process supervision, and
session affinity. The model-owned native adapter and portable engine own sampler,
KV/state, tentative execution, rollback, commit, and publication. Keep the API on
loopback or behind an authenticated gateway; it does not provide built-in TLS or
client authentication.

## Persistent state

`G4KVC006` export/import is compatibility-bound. A protected shared prefix may be
attached at startup; replaceable factual rows must be compiled under the exact
shared parent. Import validates model, quantization, package, geometry, position,
and required parent bytes before mutation. Clear returns to the protected
boundary, and combined export remains canonical.

## Verification commands

```bash
make test-gemma4-e2e-contract
make test-gemma4-phase5-strict
make test-gemma4-mindset-kv
make CC=clang test-gemma4-phase5
make CC=gcc test-gemma4-phase5
```

Authenticated model inference remains a separate explicit action using external
source, pool, and receipt paths.

## Source ownership

Gemma-specific implementation lives under `models/gemma4-26b-a4b/`. Generic
execution, resource, state, and backend mechanisms live under `src/` and
`include/salt/`. Production serving enters through `server/serve.py`; tools remain
package-preparation or bounded-check surfaces rather than serving authorities.
