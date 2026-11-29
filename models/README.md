# Model packages

Each model owns its geometry, graph, quantization/package contract, tokenizer,
state layout, native entry, and model/platform policy under `models/<model>/`.
Portable execution, resource, arithmetic, and state mechanisms remain in the
shared engine.

## Packages

- [Gemma 4 26B-A4B](gemma4-26b-a4b/README.md) — hybrid attention/KV geometry,
  MLX affine-Q4 and NVFP4 tracks, native server, and CPU/Metal/CUDA/HIP recipes.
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
