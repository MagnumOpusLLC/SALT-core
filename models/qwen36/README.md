# Qwen3.6 A3B package

The `qwen36` adapter defines a 40-layer sparse model with 256 experts, top-8
routing, one shared expert, hidden/latent width 2048, MoE intermediate width 512,
16 query heads, 2 KV heads, and model-owned recurrent mindset state plus optional
factual KV rows.

## Package contract

The complete package consists of authenticated, mutually compatible:

```text
trunk.bin       dense/shared tensors
pool.bin        routed-expert payloads
embed.bin       embedding payload
head.bin        output-head payload
layout/index    canonical shapes, encodings, and offsets
tokenizer       token IDs and chat template
receipt         model/quant/package identity and file hashes
```

No single file is the model. Tokenizer, quantization, layout, weights, and
exported state must belong to the same compatibility track.

## Execution policy

`models/qwen36/engine.config` is the model blueprint:

- `MODEL=qwen36`, `QUANT=mlx4`, `LAYERS=qwen36`;
- CPU is the default realization;
- bounded Metal is PREFILL-only and returns to CPU decode;
- expert access uses the engine's bounded zero-copy cache;
- PREFILL width, attention threads, cache budget, context, and output limits are
  model-owned settings rather than portable engine constants.

The model descriptor exposes recurrent mindset state, optional factual KV rows,
fact clearing, and hard reset. Native state remains compatibility-bound and is
never inferred from file names or wrapper metadata.

## Build and run

The root `engine.config` contains development asset defaults. For a portable run,
point the model blueprint at an authenticated package rather than relying on
host-specific paths.

```bash
make
./salt --help
```

The portable engine owns sampling, KV/state transitions, commit, resource
lifetime, and publication. The Qwen adapter supplies model geometry, tensor
bindings, layer kinds, tokenizer policy, and state layout.
