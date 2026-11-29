# LFM2.5-24B-A2B package

`Lfm2MoeForCausalLM` uses 40 layers: 30 double-gated short-convolution blocks
and 10 GQA layers, 64 routed experts with top-4 selection, hidden width 2048,
128,000-token vocabulary, 131,072-token context, and a tied embedding/output
head.

## Source authority

- Container: <https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-MLX-4bit>
- Frozen revision: `667408d494bde191c2cb9dd4f4549827816b9275`
- Architecture: `LiquidAI/LFM2.5-24B-A2B` `config.json`
- Semantics: Transformers `models/lfm2_moe/modeling_lfm2_moe.py`
- Container license: Apache-2.0; see the source `LICENSE`.

The importer pins every source file by size and SHA-256, reads shard headers with
bounded range reads, and refuses missing, extra, duplicate, mistyped, or
misshaped tensors. Source payload bytes are copied without requantization.

## Quantization

One package carries two affine group-64 tracks:

| Track | Scope | Values | Scale/bias |
|---|---|---|---|
| Q4 | projections | packed `U32` | `BF16` |
| Q6 | embedding/tied head | four values per three bytes | `BF16` |

The Q6 format is a contiguous little-endian six-bit stream. Dequantization is
`code * scale + bias`. The tied head references the embedding payload rather than
duplicating it.

## Model graph

Per layer:

```text
residual = h
h = operator_norm(h)
h = conv(h) or self_attention(h)
h = h + residual
h = h + feed_forward(ffn_norm(h))
```

- **ShortConv:** `in_proj -> (B, C, x)`, `h = B * x`, depthwise causal kernel-3
  convolution, `y = C * h`, then `out_proj`. Conv state is `[hidden, 3]` per
  convolution layer.
- **Attention:** layers where `layer % 4 == 2`; GQA with 32 query and 8 KV heads,
  head dimension 64, Q/K RMSNorm, full RoPE with theta `1e7`, and causal softmax.
- **Dense FFN:** layers 0 and 1 use `down(silu(gate(x)) * up(x))`, intermediate
  width 11776.
- **MoE FFN:** layers 2–39 use an F32 `[64, 2048]` router and F32 expert bias.
  Selection is top-4 over `sigmoid(router_logits) + bias`; carried weights are
  the unbiased sigmoid values, normalized by their sum plus `1e-6`. Expert
  intermediate width is 1536.

There is no pre-embedding norm or logit softcap. `model.embedding_norm` is the
final model norm.

## Package layout

```text
trunk.bin   embeddings, final norm, per-layer norms, conv/attention/dense
            projections, routers, expert biases, and convolution kernels
pool.bin    LFMPOOL1 header followed by routed-expert slots
index.txt   LFMIDX1 geometry, layer bases, trunk records, and expert records
auth.json   file identities, hashes, and package identity
tokenizer.runtime.json (+ receipt)
```

Expert slots contain gate, up, and down value/scale/bias regions in canonical
order. Dense layers have no routed-expert slots.

## Setup

Use a dedicated workspace and an absolute project Python:

```bash
export LFM_ROOT=/path/to/lfm-workspace
export SALT_BUILD_PYTHON=/absolute/path/to/python3
export LFM_BIN_DIR="$LFM_ROOT/bin"
cd "$LFM_ROOT/repo"

"$SALT_BUILD_PYTHON" models/lfm2-24b-a2b/setup.py fetch \
  --source "$LFM_ROOT/weights/LFM2.5-24B-A2B-MLX-4bit"
"$SALT_BUILD_PYTHON" models/lfm2-24b-a2b/setup.py import \
  --source "$LFM_ROOT/weights/LFM2.5-24B-A2B-MLX-4bit" \
  --package "$LFM_ROOT/packages/mlx4-6e-v1"
"$SALT_BUILD_PYTHON" models/lfm2-24b-a2b/setup.py prepare-tokenizer \
  --package "$LFM_ROOT/packages/mlx4-6e-v1"
bash models/lfm2-24b-a2b/build.sh
```

Setup operations refuse existing outputs; do not overwrite a materialized package
or authentication receipt.

## Build and native entry

```bash
make lfm-server
LFM_BACKEND=metal make lfm-server
LFM_BACKEND=cuda make lfm-server
LFM_BACKEND=hip make lfm-server
```

`lfm-server` receives already-open authenticated package descriptors. It validates
the pool header, layer bases, index geometry, tokenizer identity, context, worker
width, expert capacity, and RSS limit before running the compiled model program.
CPU is the default; accelerator builds require explicit backend selection.

```bash
exec 3<"$LFM_ROOT/packages/mlx4-6e-v1/trunk.bin"
exec 4<"$LFM_ROOT/packages/mlx4-6e-v1/pool.bin"
exec 5<"$LFM_ROOT/packages/mlx4-6e-v1/index.txt"
exec 6<"$LFM_ROOT/weights/LFM2.5-24B-A2B-MLX-4bit/tokenizer.json"
"$LFM_BIN_DIR/lfm-server" 3 4 5 6 PACKAGE_ID 2048 32 8 376 3500000000
```

The model package owns short-convolution arithmetic, sigmoid routing, Q6
realization, package mapping, tokenizer use, and model graph. Shared C99 seams
provide generic execution, bounded resources, state control, and backend dispatch.
