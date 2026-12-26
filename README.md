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

Model-specific performance reports are linked below. This repository excludes
work orders, deployment notes, transcripts, weights and host-local receipts.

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

**Gemma 4 26B-A4B and Qwen4-35B-A3B are the only actively supported models.**
Select the backend explicitly when running `server/serve-launch.sh`. Omitting
`--backend` selects `qwen` (legacy Qwen3.6), **not** Qwen4.

| Active package | Backend | Scope |
|---|---|---|
| [Gemma 4 26B-A4B](models/gemma4-26b-a4b/README.md) | `--backend gemma4` | Persistent sessions with hybrid KV. MLX affine Q4 and NVFP4 have separate recipes. [Quick start](#gemma-quick-start) |
| [Qwen4-35B-A3B](models/qwen4-35b-a3b/) | `--backend qwen4` | Independent text requests on CPU or mixed Metal. GB10 CUDA profiles use separate builds. [Quick start](#qwen4-quick-start) |

**Qwen4 HTTP is greedy-only.** Omit `top_p`, `top_k` and `seed`. The
[request parser](server/model/qwen4_backend.py) can accept these fields
without applying them. A successful response does not mean sampling took place.

Check reproducibility within the same model, quantization track and package.
Matching output tokens alone does not prove byte-identical KV or complete state.
Model weights are not included. Obtain each source separately and follow its license.

### Experimental: Muse Glimmer 1.5 30B

Select `--backend glimmer` for independent, greedy, loopback requests.
Use either the [Meta INT4 guide](models/muse-glimmer-1.5-30b/INT4.md)
(CPU, Metal graph, GB10 CUDA) or the [MLX Q4 guide](models/muse-glimmer-1.5-30b/SETUP.md).
The packages, assistant revisions and arithmetic tracks are not interchangeable.
Independent requests remain the default. For one trusted loopback client,
[append mode](models/muse-glimmer-1.5-30b/SERVING.md) keeps live text history,
streams responses and supports explicit checkpoint export/import. It requires
INT4 DFlash2 with BF16-split on the opt-in 8K Metal ring profile or long
CUDA-resident build. Execution-manifest dumping remains off.

### Packages outside active support

> [!WARNING]
> `runtime_ready` describes whether a package can run. It does not clear the
> defects below or qualify a package for new deployments.

| Package | Known limitations and precautions |
|---|---|
| [Qwen3.6 A3B](models/qwen36/README.md) | **RED — reproducibility.** Serial and chunked PREFILL produced different token IDs and final hidden bytes in a Mac CPU test. Allocation failure can skip penalties or change token selection. Legacy top-p sampling draws against the original mass after trimming candidates. Do not rely on exact replay. |
| Qwen3.6 HTTP sessions | Idle expiry can delete session files, and deletion errors can go unreported. A rejected request can affect later prompt formatting. Do not rely on expiry for persistence or on deletion success as proof of erasure. |
| [Maple preview](models/maple-preview/README.md) | `runtime_ready=false`. An interrupted state export can leave a partial file at the final path and block retry. Check export success and validate the artifact before reuse. |
| [LFM2.5-24B-A2B](models/lfm2-24b-a2b/README.md) | Retained for reference. Outside active support; no specific defect is implied. |

A source or recipe appearing in the tree is not universal certification for every
context, prompt, host, or backend. Runtime admission is defined by authenticated
artifacts and the selected model recipe.

## Long requests on CPU

On an Intel EC2 c6i.2xlarge, a 4,096-token prompt and 128-token reply took
**1,007.480 s for Gemma 4** and **946.276 s for Qwen4**. These are single
reference-build HTTP measurements, not SALT Core release timings. Both
matched their respective M4 Pro outputs. See the [Gemma 4 report](models/gemma4-26b-a4b/PERFORMANCE.md)
and [Qwen4 report](models/qwen4-35b-a3b/PERFORMANCE.md) for settings, phase
rates, memory limits and the initial Gemma timeout.

- **Gemma 4:** build without CUDA on Linux and select `SALT_GEMMA_PLATFORM_RECIPE=ec2`.
  For this workload set `--gemma-context-tokens 5120` in the launch array below
  and append `--gemma-timeout-s 3600`. Set the HTTP client timeout higher
  (3,700 s in the test). The default 900 s was shorter than PREFILL alone.
- **Qwen4:** use the CPU whole-prompt build with `QWEN4_CONTEXT=17408`,
  `QWEN4_PREFILL_B=512`, `QWEN4_BANK_POLICY=whole-prompt` and `QWEN4_METAL=0`.
  This capacity selects the longer native reply deadline; it does not
  increase the number of input tokens.

## Serving benchmarks

One fresh, single-client greedy HTTP request per profile, eight workers,
MLX affine Q4, proof and DPR off. P/O are **actual input/output tokens**.
The Mac run uses whole-prompt layer rotation: three banks, one 40-layer
pass, eight B512 tiles per layer. The GB10 Qwen4 builds have a 2,048-token
context, so they use P1024/O128 rather than the larger Mac workload.

| Model · profile | P/O | Prefill ms/input | Decode ms¹ | HTTP s | Whole tk/s |
|---|---:|---:|---:|---:|---:|
| Gemma 4 · GB10 full X1 | 4096/128 | 14.227 | 82.674 | 69.057 | 61.167 |
| Gemma 4 · GB10 full MTP X2 | 4096/128 | 14.233 | 66.937 | 66.976 | 63.068 |
| Qwen4 · M4 Pro mixed Metal rotation X1 | 4096/128 | 23.714 | 177.357 | 119.775 | 35.266 |
| Qwen4 · GB10 full X1 | 1024/128 | 8.961 | 21.106 | 11.886 | 96.918 |
| Qwen4 · GB10 partial X1 | 1024/128 | 8.020 | 57.627 | 15.559 | 74.041 |

¹ Gemma reports ms per completion token. Qwen4 reports ms per post-first
advance. Whole tk/s = (P + O) / HTTP seconds, excluding startup. Compare
only matching workloads and denominators. Manifest recording was off for
Gemma X1 and explicitly enabled for the other checks. These are individual
measurements, not repeat averages or a controlled comparison of MTP overhead.

- **Gemma 4:** DGX Spark GB10 CUDA `spark`, B256, NFQ 48/1/4, CTX5120,
  13 GB expert budget, 60 GB native RSS limit. [Benchmark report](models/gemma4-26b-a4b/PERFORMANCE.md)
- **Qwen4:** M4 Pro `whole-prompt` B512, CTX5120, 6 GB plan and 4.5 GB
  external RSS cutoff; DGX Spark GB10 CUDA B192, CTX2048, 36 GB full or
  6 GB partial. [Benchmark report](models/qwen4-35b-a3b/PERFORMANCE.md)

### Glimmer INT4 serving results

With eight workers, B512 and DFlash2 X8, the **M4 Pro Metal** ring build
averaged **239.745 s** for 7,936 inputs and 256 outputs (26.983 ms/input,
100.315 ms/post-first advance, 34.170 whole tk/s; three runs). Mean HTTP
time fell 5.12% at this length but rose 1.56% at 155 inputs. The **GB10
resident CUDA** default took **13.400 s** for 3,840 inputs and 256 outputs
(1.095 ms/input, 36.014 ms/advance, 305.675 whole tk/s; one run).

These are separate reference workloads, not a hardware speed ratio.
See [Glimmer performance](models/muse-glimmer-1.5-30b/PERFORMANCE.md) for
configuration, memory, the public launcher check and saved-prefix timings
through 1,044,480 restored rows.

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
make gemma4-server gemma4-server.build.json
make lfm-server
QWEN4_BIN_DIR="$PWD/build/qwen4-cpu" bash models/qwen4-35b-a3b/build.sh
```

Run from the repository root. Do not mix tokenizers,
weights, receipts, or exported state across model or quantization tracks.

## Gemma quick start

Use the [pinned MLX Q4 source](models/gemma4-26b-a4b/mlx4-source/source-contract.json).
Set `PYTHON` to an absolute Python 3 executable. Validate and materialize once
on the serving host. Skip these steps when reusing an authenticated package.

```bash
SOURCE=/absolute/path/to/pinned-gemma4-source
POOL=/absolute/path/to/pool.bin
"$PYTHON" tools/gemma4-mlx4-source.py validate-download --source-dir "$SOURCE"
"$PYTHON" tools/gemma4-mlx4-source.py materialize-expert-pool \
  --source-dir "$SOURCE" --output "$POOL"
```

Choose one build. On Apple Silicon use `make gemma4-server gemma4-server.build.json`
and `export SALT_GEMMA_PLATFORM_RECIPE=mac-metal`. On DGX Spark use:

```bash
make CUDA=1 GEMMA4_COMPAT_PYTHON="$PYTHON" gemma4-server gemma4-server.build.json
export SALT_GEMMA_PLATFORM_RECIPE=spark  # registered, full residency
```

`spark-hmm` instead uses pageable CUDA with demand-selected experts. Use a
fresh build directory or force a rebuild when changing native build options.
Authenticate once with `--gemma-verify-only`, then launch without it:

```bash
export SALT_SERVER_PYTHON="$PYTHON"
gemma=(--backend gemma4 --gemma-source-dir "$SOURCE" --gemma-pool "$POOL"
       --gemma-context-tokens 1024 --gemma-max-output-tokens 128 --gemma-workers 8)
bash server/serve-launch.sh "${gemma[@]}" --gemma-verify-only
bash server/serve-launch.sh "${gemma[@]}"
```

For the measured Spark P4096/O128 runs, change `--gemma-context-tokens`
to `5120` in the array above. For X1, append `--gemma-target-route-n 48
--gemma-target-route-f 1 --gemma-target-route-q 4 --gemma-target-x 1` to
the launch. X1 is a benchmark override, not the recipe default.

**Optional text-only MTP:** on `spark` only, download the original BF16
[`model.safetensors`](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant/tree/6e5aaaf4c42b98394530b8fda2e95cadd65c151c).
Set `MTP` to its absolute path. Authenticate it once and use this launch
**instead** of the ordinary one. The assistant proposes; only the target commits.

```bash
"$PYTHON" models/gemma4-26b-a4b/authenticate_mtp.py "$MTP"
SALT_GEMMA_MTP_SOURCE="$MTP" bash server/serve-launch.sh "${gemma[@]}" \
  --gemma-target-route-n 48 --gemma-target-route-f 1 --gemma-target-route-q 4 \
  --gemma-target-x 2 --gemma-memory-limit-gb 60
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

## Qwen4 quick start

The [importer](models/qwen4-35b-a3b/setup.py) pins the revision and file
identities for `mlx-community/Qwen4-35B-A3B-4bit`. Use an absolute `BIN`
path in an existing external directory. A new import requires at least
42,181,212,789 free bytes including the 10 GB reserve. Build and authenticate
once; skip both steps for an already authenticated bin.

```bash
BIN=/absolute/path/to/model.bin
M=models/qwen4-35b-a3b
"$PYTHON" "$M/setup.py" build --output "$BIN"
"$PYTHON" "$M/setup.py" authenticate --output "$BIN" --receipt "$BIN.auth.json"
```

Default CPU build and launch (B192, CTX2048, X1). Use a separate `OUT` for
each build. The Darwin builder defaults to Homebrew LLVM; set `CC` if needed.

```bash
OUT="$PWD/build/qwen4-cpu"
QWEN4_BIN_DIR="$OUT" bash "$M/build.sh"
SALT_SERVER_PYTHON="$PYTHON" bash server/serve-launch.sh --backend qwen4 \
  --qwen4-bin "$BIN" --qwen4-runner "$OUT/qwen4-native" --mem-limit-gb 6
```

- **Whole-prompt:** use `QWEN4_BANK_POLICY=whole-prompt QWEN4_METAL=1
  QWEN4_BIN_DIR="$OUT" bash "$M/build.sh"` for mixed Metal, or `QWEN4_METAL=0`
  for CPU. Three banks rotate over 40 layers, processing each layer in B512
  tiles. Use `QWEN4_CONTEXT=5120` at build time for P4096/O128. Capacity is not
  a memory guarantee; see the report for observed limits.
- **Adaptive Metal:** build with `QWEN4_BANK_POLICY=adaptive QWEN4_METAL=1
  QWEN4_BUILD_ASSISTANTS=1 QWEN4_PREFILL_B=512 QWEN4_BIN_DIR="$OUT" bash "$M/build.sh"`.
  Launch with the unsuffixed runner and one of `--qwen4-assistant off` (default),
  `mtp` or `dflash`. For a selected assistant, obtain the exact file pinned in
  `setup.py:ASSISTANTS`, name it `mtp-fc48007df466.safetensors` or
  `dflash-50dd263ecee4.safetensors`, and authenticate it once as below.
- **GB10 CUDA:** use a new `OUT` with an existing parent. Build on Linux arm64
  with CUDA (`sm_121`). These are separate CTX2048/B192 serial X1 builds,
  not long-context or speculative CUDA runners. Use the same root launcher.

```bash
# Full CUDA: no sidecar, 36 GB budget
OUT="$PWD/qwen4-gb10-full"
bash "$M/build-gb10.sh" x1-full-2048 live "$OUT"
QWEN4_RESIDENCY=full SALT_SERVER_PYTHON="$PYTHON" bash server/serve-launch.sh \
  --backend qwen4 --qwen4-bin "$BIN" --qwen4-runner "$OUT/qwen4-native" --mem-limit-gb 36
```

The partial profile retains the DFlash weight layout at startup but runs no
draft. `seats64` names a policy, not the number of seats actually allocated.
Set `WEIGHTS` to the sidecar directory. For adaptive Metal, substitute `mtp`
when appropriate and pass `QWEN4_ASSISTANT_DIR="$WEIGHTS"` at launch.

```bash
"$PYTHON" "$M/setup.py" authenticate-assistant --assistant dflash --assistant-dir "$WEIGHTS"
OUT="$PWD/qwen4-gb10-partial"
bash "$M/build-gb10.sh" x1-partial-2048 live "$OUT"
QWEN4_RESIDENCY=seats64 QWEN4_ASSISTANT_DIR="$WEIGHTS" SALT_SERVER_PYTHON="$PYTHON" \
  bash server/serve-launch.sh --backend qwen4 --qwen4-bin "$BIN" \
  --qwen4-runner "$OUT/qwen4-native" --mem-limit-gb 6
```

Qwen4 accepts one greedy, nonstreaming user message per request over loopback.
The process can reuse immutable weights, but each request starts with independent
model state. Use `GET /v1/models` to check the backend, assistant and limits.

```bash
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello."}],"temperature":0,"stream":false,"max_tokens":16}'
```

## Optional execution manifest

**Off by default.** For a direct Gemma 4 or Qwen4 server, set
`SALT_TEXT_MANIFEST_DUMP` to a file path **at launch**, not in the HTTP
request. For example, after preparing the Qwen4 `BIN` and `OUT` above:

```bash
SALT_TEXT_MANIFEST_DUMP="$PWD/qwen4-$(date -u +%Y%m%dT%H%M%SZ)-$$.txt" \
  SALT_SERVER_PYTHON="$PYTHON" bash server/serve-launch.sh --backend qwen4 \
  --qwen4-bin "$BIN" --qwen4-runner "$OUT/qwen4-native" --mem-limit-gb 6
```

Use the same environment variable before the Gemma launch. Omit it (or set
it to an empty string or `0`) for normal serving. Use an existing, writable,
private directory and a different absolute path per engine: files are opened
for **overwrite**. Gemma writes once per native process, normally after the
first request. Qwen4 writes the first request at that path and appends
`.N` to later **filenames**, where N is the request's first execution ID.

The text file contains the compiled cells (`C`), expert offsets (`S`), phase
summaries (`P`), and timed events (`N`). Depending on the backend, `R` and
`T` rows detail resource activity and CUDA submissions. Check `dropped=0`
before using event totals. A `-1` timing is unavailable, not zero. The file
can be large and include token IDs. It is not an exported KV state or a proof
of correctness. Keep it private and account for file I/O in latency tests.

The separate Gemma rotation runners use `manifest_emit=0` in
`rotation/engine.config` (Metal) or `rotation/engine-cpu.config` (CPU).
To enable their own record format, set `manifest_emit=1` before launch;
`SALT_TEXT_MANIFEST_DUMP` selects the output path for these runners.

## Persistent state

For backends supporting export, exported state is compatibility-bound native computation, not a prompt cache and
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