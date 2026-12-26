# Muse Glimmer 1.5 — Meta INT4 (opt-in)

The Glimmer backend defaults to MLX. To use the **original packed** Meta
[INT4 target](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4)
and [INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant),
use the dedicated settings below. Do not substitute a GGUF, MLX, PTE or
NVFP4 payload. `int4.json` pins both revisions, file sizes and Git blob or
LFS hashes. Nothing is requantized on disk. Source weights and receipts
are not part of the checkout. Download into two separate directories;
use absolute paths, an existing local Python environment with `tokenizers`
and `jinja2`, and Pillow >=9.1 for images. Keep 18 GB free plus headroom.

```bash
M=models/muse-glimmer-1.5-30b
PACK=/absolute/path/to/glimmer-int4
A=/absolute/path/to/glimmer-int4-assistant
export SALT_SERVER_PYTHON=/absolute/path/to/python3
export SALT_BUILD_PYTHON="$SALT_SERVER_PYTHON"
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-int4-cpu"
hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf --local-dir "$PACK" \
  --include LICENSE USAGE_POLICY.md '*.json' chat_template.jinja '*.safetensors'
hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 --local-dir "$A" \
  --include LICENSE USAGE_POLICY.md '*.json' '*.safetensors'
"$SALT_BUILD_PYTHON" -IB "$M/setup.py" authenticate "$PACK" --int4 --vision
"$SALT_BUILD_PYTHON" -IB "$M/setup.py" authenticate "$A" --int4 --dflash2
GLIMMER_QUANT=int4 GLIMMER_DEVICE=cpu bash "$M/build.sh" test "$PACK"
SALT_GLIMMER_QUANT=int4 SALT_GLIMMER_VISION=1 SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 \
  bash server/serve-launch.sh --backend glimmer --glimmer-package "$PACK" \
  --glimmer-dflash2 "$A" --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" \
  --threads 8 --mem-limit-gb 4
```

Run `authenticate` only on materialization or file identity change. For a
subsequent metadata-only check use `check` instead. The target receipt covers
all four shards even for text-only service. Omit `SALT_GLIMMER_VISION=1` to
keep image input disabled; omit the assistant download/authentication and
`--glimmer-dflash2` for ordinary decode. Use the same HTTP text and inline
[PNG/JPEG request format](SETUP.md#optional-still-image-input). The default
independent mode has no cross-request reuse, video, streaming or proof.

For **live multi-turn text, SSE and explicit KV export/import**, use the
[append serving guide](SERVING.md). This requires a matching DFlash2 assistant,
BF16-split and the Metal PL30 ring or long CUDA-resident build. Do not enable
vision for append mode.

Follow the model license and use policy. Run from the repository root in a
clean shell. `GLIMMER_QUANT` and `GLIMMER_DEVICE` select the build;
`SALT_GLIMMER_QUANT` selects the serving package. Keep output directories
separate. Use [the sample request](qualification.json) after startup:

```bash
curl -fsS http://127.0.0.1:8090/v1/models
curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' \
  --data-binary @models/muse-glimmer-1.5-30b/qualification.json
```

[Serving performance and saved-prefix timings](PERFORMANCE.md) cover the INT4 profiles below.

## Apple silicon: Metal graph, opt-in PL30

Instead of the CPU build and server above, use the same authenticated
`PACK`, `A`, `M` and Python paths with Homebrew LLVM clang. This configuration
keeps 30 target layers and rotates the remaining 22 through three banks;
DFlash2 retains four draft layers. It is an 8,192-position build with B512,
greedy verification and a 12 decimal GB native limit, not a 12 GB host budget.
Use a host with additional memory for the OS, service and file cache.

```bash
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-int4-metal-pl30"
GLIMMER_QUANT=int4 GLIMMER_DEVICE=metal-graph GLIMMER_ATTENTION=bf16-split \
GLIMMER_METAL_DOT=register GLIMMER_METAL_READY=host GLIMMER_METAL_STREAM_SHARD=123 \
GLIMMER_METAL_ADVISE=claim-ahead GLIMMER_METAL_TARGET_READERS=8 GLIMMER_METAL_DRAFT_KEEP=4 \
GLIMMER_METAL_CONTEXT=8192 GLIMMER_METAL_BF_STRIPES=4 GLIMMER_METAL_PACKED_DECODE=1 \
GLIMMER_METAL_TARGET_KEEP=pl30 GLIMMER_METAL_ADVICE_FIRST_STREAM=16 GLIMMER_METAL_SPLIT_EXP=1 \
GLIMMER_METAL_LAST_ROW=1 GLIMMER_METAL_TOP16=1 GLIMMER_METAL_K_UNROLL=32 \
GLIMMER_METAL_GLOBAL_LINEAR=1 GLIMMER_METAL_LOCAL_DIRECT=1 GLIMMER_METAL_RING_PREFILL=1 \
  bash "$M/build.sh" test "$PACK"
SALT_GLIMMER_QUANT=int4 SALT_GLIMMER_VISION=1 SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 \
  bash server/serve-launch.sh --backend glimmer --glimmer-package "$PACK" \
  --glimmer-dflash2 "$A" --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" \
  --threads 8 --mem-limit-gb 12
```

The last layer stores every required K/V row but only computes the final
prompt output when no other row is consumed. The assistant scans for the
ordered top 16; the target alone verifies and commits. `K_UNROLL=32` changes
unrolling within a quantization group, not the order of corrections.
Global PREFILL uses linear indexing and chronological 2,048-key partitions.
Local PREFILL stores new BF16 words in a 2,560-seat ring and attends to at
most 2,048 causal rows. Omit `GLIMMER_METAL_RING_PREFILL` to keep the
expanded local working view. The direct ring path targets long prompts;
short requests may be slower. Check `x_salt.metal_graph` for
`local_ring_prefill`, `local_direct_panels`, `global_linear_panels`,
`last_row_prefill`, `register_k_unroll` and `draft_top16_single_scan`.

## NVIDIA GB10: full-resident CUDA

Use Linux arm64 and CUDA 13 (`sm_121`). INT4 `cuda-resident` defaults to
long context (1,048,576 positions), B512, a 32 decimal GB native limit and
`bf16-split`. This is a capacity, not a requirement to process a full prompt.
The split track retains ordered partitions and uses BF16 MMA; the C99
implementation defines the block arithmetic. Do not exchange state across
arithmetic or quantization tracks. Use a separate directory for the
`GLIMMER_ATTENTION=ordered` reference. The 4K resident profile instead uses
`GLIMMER_LONG_CUDA=0` and a 20 GB native limit.

```bash
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-int4-cuda-resident-long"
GLIMMER_QUANT=int4 GLIMMER_DEVICE=cuda-resident bash "$M/build.sh" test "$PACK"
SALT_GLIMMER_QUANT=int4 SALT_GLIMMER_VISION=1 SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 \
  bash server/serve-launch.sh --backend glimmer --glimmer-package "$PACK" \
  --glimmer-dflash2 "$A" --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" \
  --threads 8 --mem-limit-gb 32
```

CUDA already specializes its local and global address calculations; the
Metal switches do not configure CUDA. For bounded offline replay see
[long-context tools](../../tools/long-context/README.md). The default HTTP
mode keeps the process alive but not the conversation. Do not enable
`SALT_TEXT_MANIFEST_DUMP` on this backend. Keep state and prompt IDs private;
see the [state notice](../../docs/COGNITIVE-STATE-RISK.md).
