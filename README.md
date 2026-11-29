![SALT logo](salt-logo-white.svg)

# SALT — State-Assured Latent-Transition Engine

**Paper:** [SALT: Reusable Computation for Stateful Language-Model Inference](https://zenodo.org/records/23111764)

SALT Core is a portable C99 inference engine for deterministic model computation,
authenticated model packages, bounded resource use, and reusable native state.
The portable engine owns arithmetic order, resource/address bookkeeping,
sampling, KV/state transitions, rollback, commit, and publication. Model packages
own geometry, tensor roles, quantization, tokenizer/template policy, and
platform-specific operating recipes. CPU, Metal, CUDA, and HIP are subordinate
physical realizations of the same admitted semantic program.

## Design authority

The public design surface is intentionally small:

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — current engine, resource, state,
  backend, and service ownership.
- [`docs/TERMINOLOGY.md`](docs/TERMINOLOGY.md) — canonical B/N/F/Q/W/X, TARGET,
  DPR, and recipe terminology.
- [`docs/COGNITIVE-STATE-RISK.md`](docs/COGNITIVE-STATE-RISK.md) — responsible-use
  boundary for persistent KV and agent state.
- [`models/README.md`](models/README.md) — model-owned package contracts.

Historical discussions, experiment reports, transcripts, benchmark ledgers,
work orders, deployment notes, and raw qualification artifacts are deliberately
not part of SALT-core.

## Core invariants

1. **Stateful inference** — one engine seat owns one mutable live session and its
   canonical KV/state.
2. **Bit-identical transitions** — within one authenticated model/quant/package
   track, physical realization cannot change operation order, output tokens,
   committed KV, or state bytes.
3. **Portable C99 authority** — model-neutral execution and state control live in
   portable C; wrappers and backends do not become peer controllers.
4. **Deterministic math** — arithmetic helpers and reduction order are explicit;
   completion order cannot select a result.
5. **Bounded resources** — arenas, slots, worker pools, queues, and backend
   resources are admitted at initialization. Runtime may populate existing seats
   but cannot grow capacity or create a second payload authority.
6. **Canonical mapped weights** — authenticated compressed files are the learned
   weight authority. Runtime repacks and backend-private weight copies are not.
7. **Controlled randomness** — sampling controls and RNG state belong to native
   compiled code and replay deterministically from the same configuration.

## Supported model packages

Model weights are not included. Obtain each source separately and follow its
license.

| Package | Native entry | Model-owned contract |
|---|---|---|
| [Gemma 4 26B-A4B](models/gemma4-26b-a4b/README.md) | `gemma4-server` via `server/serve-launch.sh` | hybrid attention/KV geometry, MLX affine-Q4 and NVFP4 tracks, CPU/Metal/CUDA/HIP recipes |
| [LFM2.5-24B-A2B](models/lfm2-24b-a2b/README.md) | `lfm-server` | short-convolution/GQA graph, affine Q4/Q6 package, tied embedding/head, bounded experts |
| [Qwen3.6 A3B](models/qwen36/README.md) | `salt` | recurrent mindset state, factual KV rows, CPU default and bounded Metal prefill policy |
| [Maple preview](models/maple-preview/README.md) | `maple-server` | INT2 CPU package and native state interface; `runtime_ready=false` |

A source or recipe appearing in the tree is not universal certification for every
context, prompt, host, or backend. Runtime admission is defined by authenticated
artifacts and the selected model recipe.

## Build and test

```bash
make
make test
shasum -a 256 -c CORE-FILES.sha256
```

On Darwin, `make test` compiles `src/gpu_metal.m` and runs bounded mapped-resource
lifecycle checks against the real Metal device. It does not invoke `xcrun`,
`xcodebuild`, or the Apple Metal command-line compiler.

Model-specific native entries are explicit targets:

```bash
make gemma4-server
make lfm-server
```

See the model README before materializing a package. Do not mix tokenizers,
weights, receipts, or exported state across model or quantization tracks.

## Gemma quick start

```bash
SOURCE=/absolute/path/to/pinned-gemma4-source
POOL=/absolute/path/to/gemma4-pool.bin

python3 tools/gemma4-mlx4-source.py validate-source --source-dir "$SOURCE"
python3 tools/gemma4-mlx4-source.py materialize-expert-pool \
  --source-dir "$SOURCE" --output "$POOL"
make gemma4-build-receipts

bash server/serve-launch.sh --backend gemma4 \
  --gemma-source-dir "$SOURCE" \
  --gemma-pool "$POOL" \
  --gemma-context-tokens 512 \
  --gemma-max-output-tokens 128
```

Probe the loopback service from another terminal:

```bash
curl -sS http://127.0.0.1:8090/v1/models
curl -sS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-26b-a4b-it","messages":[{"role":"user","content":"Hello."}],"max_tokens":32}'
```

The service owns HTTP admission, authentication, SSE presentation, process
supervision, and session affinity. Native C owns token selection, sampler/RNG,
KV/state, tentative execution, rollback, commit, and publication.

## Persistent state

Exported state is compatibility-bound native computation, not a prompt cache and
not action authority. Import validates model, quantization, package, geometry,
position, and parent boundaries before mutation. Live state remains inside the
native engine until explicit export or session close.

Persistent state may retain sensitive information and accumulated automated-agent
behavior. Possession or technical compatibility does not imply permission to
retain, inspect, transfer, resume, or commercialize it. Restoring state never
restores authority to act. Read [`docs/COGNITIVE-STATE-RISK.md`](docs/COGNITIVE-STATE-RISK.md).

## Repository layout

```text
include/salt/   public portable-C interfaces
src/            model-neutral engine, operators, resources, and backends
models/         model-owned packages, descriptors, graphs, and recipes
server/         generic HTTP admission and native-process supervision
tools/          package preparation and bounded source/component checks
docs/           current design, terminology, and state-risk statement
```

## License

Code is licensed under Apache-2.0. Model weights, tokenizers, source containers,
and derived packages retain their own licenses and terms.
