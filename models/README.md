# Model packages

Each model owns its geometry, graph, quantization/package contract, tokenizer,
state layout, native entry, and model/platform policy under `models/<model>/`.
Portable execution, resource, arithmetic, and state mechanisms remain in the
shared engine.

## Packages

Only the following two models are actively supported. Pass `--backend`
explicitly: the server default `qwen` selects legacy Qwen3.6.

- [Gemma 4 26B-A4B](gemma4-26b-a4b/README.md) (`--backend gemma4`) — hybrid
  attention/KV geometry, MLX affine-Q4 and NVFP4 tracks, and persistent sessions.
- [Qwen4-35B-A3B](../README.md#qwen4-quick-start) (`--backend qwen4`) —
  authenticated MLX affine-Q4 text package with independent greedy HTTP requests.

### Experimental adapter

- Muse Glimmer 1.5 30B (`--backend glimmer`): [Meta INT4](muse-glimmer-1.5-30b/INT4.md)
  or [MLX Q4](muse-glimmer-1.5-30b/SETUP.md). Loopback, independent requests,
  optional still image and matching DFlash2 assistant. For a single trusted
  client, [INT4 append mode](muse-glimmer-1.5-30b/SERVING.md) adds live text
  history, streaming and explicit KV export/import.
  [INT4 serving and saved-prefix measurements](muse-glimmer-1.5-30b/PERFORMANCE.md).

### Outside active support

Read the [known defects and precautions](../README.md#packages-outside-active-support)
before using these packages.

- [LFM2.5-24B-A2B](lfm2-24b-a2b/README.md) — short-convolution/GQA graph,
  affine Q4/Q6 package, tied embedding/head, and bounded expert resources.
- [Qwen3.6 A3B](qwen36/README.md) — recurrent mindset state, factual KV rows,
  CPU default, and bounded Metal PREFILL policy.
- [Maple preview](maple-preview/README.md) — INT2 CPU package and native state
  interface; the registry keeps `runtime_ready=false`.

The root [`../engine.config`](../engine.config) holds shared runner defaults.
Model `engine.config` files and setup scripts hold model- and platform-specific
policy. A new checkpoint may remain data-only only when its graph, tensor
semantics, state geometry, and byte format fit an existing adapter; a new graph
or encoding requires model-owned implementation and any genuinely generic engine
seam it needs.

Model weights are not part of SALT-core. Obtain each pinned source separately,
follow its license, materialize/authenticate it through the model's setup path,
and never combine tokenizers, packages, receipts, or exported state across model
or quantization tracks.
