# Muse Glimmer 1.5 30B — MLX affine Q4 text and optional BF16 vision

For the separate [Meta fractional INT4 target, mixed INT4/INT8 vision and
W4A16 assistant](INT4.md), follow that guide instead. The instructions and
memory geometry below describe the unchanged default MLX track.

Experimental native text adapter, not a change to the default backend. Select
`--backend glimmer` and model `muse-glimmer-1.5-30b`. Use the original
[MLX Community conversion](https://huggingface.co/mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit/tree/1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607)
only. Its group-64 U32 weights, BF16 scales and BF16 biases are not Meta's
fractional-Q4 INT4, NVFP4, GGUF, or another MLX conversion. Do not share
state or assume numerical equivalence between those tracks.

## Prepare

From the repository root, choose an absolute package path and a Python 3.10+
interpreter with `tokenizers` and `jinja2`. The tested package versions are
`tokenizers==0.22.2` and `Jinja2==3.1.6`. The server does not require MLX,
Transformers, remote Python code, or a GPU. The `hf` CLI is only for fetching
files. Respect the upstream license and usage policy.

```bash
M=models/muse-glimmer-1.5-30b
PACK=/absolute/path/to/glimmer-mlx4
export SALT_SERVER_PYTHON=/absolute/path/to/python3
export SALT_BUILD_PYTHON="$SALT_SERVER_PYTHON"
export GLIMMER_BIN_DIR="$HOME/.local/bin"
export TMPDIR="${TMPDIR:-/tmp}"
hf download mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit \
  --revision 1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607 --local-dir "$PACK" \
  --include LICENSE '*.json' chat_template.jinja 'model-0000[123]-of-00004.safetensors'
"$SALT_SERVER_PYTHON" -B "$M/setup.py" authenticate "$PACK"
"$SALT_SERVER_PYTHON" -B "$M/setup.py" check "$PACK"
bash "$M/build.sh" test "$PACK"
```

The three source shards occupy 16,019,601,952 bytes. Shard four contains no
language tensors. The [source list](source.json) pins Git blobs or LFS SHA-256
for every required file. Authentication hashes them once and publishes an
owner-only receipt. Normal startup checks the receipt against open file
identities, verifies tokenizer/template content and validates 1,463 language
tensor bindings. Reauthenticate after moving or replacing files. Never copy
another host's receipt. No converted payload or second full-weight file is needed.

## Partial-load accelerator builds

`GLIMMER_DEVICE` is a **build** selector, not an HTTP or per-request switch.
CPU remains the default. After preparing the package above, select one of
these before launching the server. Keep the outputs in different directories.

```bash
# Apple Silicon, Homebrew LLVM clang, runtime Metal shader compilation
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-metal"
GLIMMER_DEVICE=metal bash "$M/build.sh" test "$PACK"

# Or Linux arm64, GB10, CUDA 13 (sm_121), CUDA_HOME defaults to /usr/local/cuda
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-cuda"
GLIMMER_DEVICE=cuda bash "$M/build.sh" test "$PACK"
```

## Serve

```bash
SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 bash server/serve-launch.sh \
  --backend glimmer --glimmer-package "$PACK" \
  --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" --threads 8 --mem-limit-gb 4
```

From another shell at the repository root:

```bash
curl -fsS http://127.0.0.1:8090/v1/models
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data-binary @models/muse-glimmer-1.5-30b/qualification.json
```

One loopback listener and one persistent native child serve independent
single-user-message requests. No prior conversation is restored. Greedy,
nonstreaming only. `reasoning_effort` accepts `low` (default), `medium`, `high`
or `xhigh`. The pinned template omits the optional wall-clock date. The cap
includes recipient headers, reasoning, and stop tokens. A length stop before
a user-directed message yields empty content. Treat `x_salt` token IDs as
sensitive; they include the full prompt and generated sequence.

## Optional still-image input

Enable images only on the Glimmer route. The text-only installation and its
receipt remain valid without Pillow or the fourth shard. For images install
Pillow >=9.1 in the server interpreter. Use `M`, `PACK`, `GLIMMER_BIN_DIR`,
`SALT_BUILD_PYTHON` and `SALT_SERVER_PYTHON` from Prepare. Add only the missing
shard of the **same** revision. The `--vision` package check uses a separate
`glimmer-image.auth.json` receipt for the complete four-shard package. Run
`authenticate` once per materialization, never per request.

```bash
hf download mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit \
  model-00004-of-00004.safetensors \
  --revision 1ede117ae1ba2dc0b9fa8bc840bf5bd809d6b607 --local-dir "$PACK"
"$SALT_SERVER_PYTHON" -B "$M/setup.py" authenticate "$PACK" --vision
"$SALT_SERVER_PYTHON" -B "$M/setup.py" check "$PACK" --vision
GLIMMER_DEVICE=cpu bash "$M/build.sh" test "$PACK"
SALT_GLIMMER_VISION=1 SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 \
  bash server/serve-launch.sh --backend glimmer --glimmer-package "$PACK" \
  --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" --threads 8 --mem-limit-gb 4
```

Check `data[0].x_salt.image_input` on `/v1/models`. Submit a single user
message with one `text` and one `image_url` part, in either order, or send a
plain text turn as before. For example, from another shell with `SALT_SERVER_PYTHON` set:

```bash
"$SALT_SERVER_PYTHON" - image.png <<'PY' | curl -fsS http://127.0.0.1:8090/v1/chat/completions -H 'Content-Type: application/json' --data-binary @-
import base64, json, pathlib, sys
url = 'data:image/png;base64,' + base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()
parts = [{'type': 'image_url', 'image_url': {'url': url}},
         {'type': 'text', 'text': 'Describe this image in one sentence.'}]
print(json.dumps({'model': 'muse-glimmer-1.5-30b', 'max_tokens': 128,
                  'messages': [{'role': 'user', 'content': parts}]}))
PY
```

Use `data:image/jpeg;base64,` for JPEG. No URL fetching, local paths, animations,
video, or multiple pictures. Limit: 4 MiB encoded-file bytes before base64.
Images are decoded locally; consult `/v1/models` for the active image limits.

## Optional DFlash-2 assistant

Off by default. Use the separate [MLX Q4 conversion](https://huggingface.co/kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit/tree/5cff2e6493d8983b9d8510efc8163f3bd4696238)
of Meta's BF16 assistant, not the fractional INT4 checkpoint. The [assistant
pin](dflash2.json) covers config and weights. Download no remote code. Use the
same `M`, `PACK`, Python and build directory as above. Launch this **instead**
of the unassisted server:

```bash
A=/absolute/path/to/glimmer-dflash2-mlx4
hf download kaisers/Muse-Glimmer-1.5-30B-DFlash2-MLX-4bit \
  --revision 5cff2e6493d8983b9d8510efc8163f3bd4696238 --local-dir "$A" \
  --include model.safetensors config.json LICENSE USAGE_POLICY.md
"$SALT_SERVER_PYTHON" -B "$M/setup.py" authenticate "$A" --dflash2
"$SALT_SERVER_PYTHON" -B "$M/setup.py" check "$A" --dflash2
SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 bash server/serve-launch.sh \
  --backend glimmer --glimmer-package "$PACK" --glimmer-dflash2 "$A" \
  --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" --threads 8 --mem-limit-gb 4
```

## Limits and state

The default MLX text runner admits 4,096 positions, PREFILL batches up to 512,
up to 256 generated tokens and 1–8 workers. Check the actual native capacities
at `/v1/models`. The memory limit is in decimal GB and is not a whole-machine
budget. Each request starts its own history. Do not submit sensitive prompts
unless authorized: response metadata contains prompt and output IDs. The
[core state notice](../../docs/COGNITIVE-STATE-RISK.md) applies to saved state.
