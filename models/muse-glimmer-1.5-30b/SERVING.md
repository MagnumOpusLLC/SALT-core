# Glimmer live text serving

`SALT_GLIMMER_SESSION=append` selects **one private conversation per listener**.
Use one trusted client on loopback. Anyone able to call that listener can
advance, clear or export its session; this is not multi-tenant isolation.
No automatic history is shared by the default `independent` mode. Keep that
mode for images, MLX, unassisted generation and unrelated clients.

## Build and launch

From the repository root, follow [Meta INT4 setup](INT4.md) for the target
and separate DFlash2 assistant. Set the absolute `PACK`, `A`, `SALT_BUILD_PYTHON`
and `SALT_SERVER_PYTHON` paths as there. Use one build below in a clean shell;
check host headroom separately from the native limit. No offline proof or
long-context stage executable is needed.

**Mac Metal PL30** (8,192 positions, B512, 12 decimal GB native):

```bash
M=models/muse-glimmer-1.5-30b
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-session-metal"
GB=12
GLIMMER_QUANT=int4 GLIMMER_DEVICE=metal-graph GLIMMER_ATTENTION=bf16-split \
GLIMMER_METAL_DOT=register GLIMMER_METAL_READY=host GLIMMER_METAL_STREAM_SHARD=123 \
GLIMMER_METAL_ADVISE=claim-ahead GLIMMER_METAL_TARGET_READERS=8 GLIMMER_METAL_DRAFT_KEEP=4 \
GLIMMER_METAL_CONTEXT=8192 GLIMMER_METAL_BF_STRIPES=4 GLIMMER_METAL_PACKED_DECODE=1 \
GLIMMER_METAL_TARGET_KEEP=pl30 GLIMMER_METAL_ADVICE_FIRST_STREAM=16 GLIMMER_METAL_SPLIT_EXP=1 \
GLIMMER_METAL_LAST_ROW=1 GLIMMER_METAL_TOP16=1 GLIMMER_METAL_K_UNROLL=32 \
GLIMMER_METAL_GLOBAL_LINEAR=1 GLIMMER_METAL_LOCAL_DIRECT=1 GLIMMER_METAL_RING_PREFILL=1 \
  bash "$M/build.sh" test "$PACK"
```

**Linux GB10 CUDA-resident** (1,048,576 positions, B512, 32 decimal GB native):

```bash
M=models/muse-glimmer-1.5-30b
export GLIMMER_BIN_DIR="$HOME/.local/lib/salt/glimmer-session-cuda"
GB=32
GLIMMER_QUANT=int4 GLIMMER_DEVICE=cuda-resident bash "$M/build.sh" test "$PACK"
```

**Start only the chosen build.** Use the ordinary server; no live service
is replaced by this command. The optional store path defaults to
`$HOME/.salt/glimmer-kv`; it must be absolute and owner-private.

```bash
SALT_GLIMMER_SESSION=append SALT_GLIMMER_QUANT=int4 SALT_GLIMMER_VISION=0 \
SALT_GLIMMER_KV_DIR="$HOME/.salt/glimmer-kv" SALT_API_HOST=127.0.0.1 SALT_API_PORT=8090 \
  bash server/serve-launch.sh --backend glimmer --glimmer-package "$PACK" \
    --glimmer-dflash2 "$A" --glimmer-runner "$GLIMMER_BIN_DIR/glimmer-native" \
    --threads 8 --mem-limit-gb "$GB"
```

## Chat and explicit checkpoints

The following example is for a **new, empty test session**. Do not run
clear/reset against a conversation you want to keep. Verify `session_mode`
is `append`, `streaming` is true and `checkpoint_format` is `GLKV001` on
`/v1/models`. Each chat sends only the new user message. Do not replay the
transcript. The initial reasoning effort applies to the whole conversation.

```bash
url=http://127.0.0.1:8090/v1
post() { curl -fsSN -H 'Content-Type: application/json' --data-binary "$2" "$url/$1"; }
curl -fsS "$url/models"
curl -fsS "$url/session"
post chat/completions @models/muse-glimmer-1.5-30b/qualification.json
# Explicit export only. Save the returned ID outside the chat.
post session/export '{}'
curl -fsS "$url/kv-caches"
post chat/completions '{"messages":[{"role":"user","content":"Which city did you just name? Write a short sentence including that city name."}],"stream":true,"max_tokens":96}'
```

To resume the exported first turn, use an empty new process or explicitly
clear the test session. Set `ID` to the exact lowercase SHA-256 returned by
export. The same follow-up should reproduce the streamed content and the
same post-turn checkpoint ID.

```bash
post session/clear '{}'
post session/import "{\"id\":\"$ID\"}"
curl -fsS "$url/session"
post chat/completions '{"messages":[{"role":"user","content":"Which city did you just name? Write a short sentence including that city name."}],"max_tokens":96}'
post session/export '{}'
```

- `GET /v1/session` reads native position, turns, pending-token status and
  whether a close is needed. `POST /v1/session/reset` aliases `clear`.
  Clearing removes visibility, not files; it is not secure erasure.
- `GET /v1/kv-caches` lists up to 1,024 local IDs and file sizes, not a
  validity guarantee. Only a successful import verifies the bytes. Export
  uses an atomic no-replace rename. Refused inputs return 400, a conflicting
  existing file returns 409, and storage failures return 500. A failed
  directory sync returns 500 with the visible ID and durability unconfirmed;
  retrying the same export verifies the file and retries the sync. Requests
  cannot specify a filesystem path. Import is allowed only at position zero.
- Rebuild both ends for `append-live-v1`. The qualification binary announces
  `append-check-v1` instead and is not accepted by the append server. Its
  append state digest covers the exact GLKV001 bytes, not the independent
  request digest format. The checkpoint format and IDs have not changed.
- There is one in-flight operation. A concurrent command gets 429. Invalid
  input, insufficient context, or a bad import is refused before publishing a
  new position. Fatal execution retires the child. Do not blindly retry a
  disconnected request: native execution drains to completion or fails;
  read session status first. There is no result replay or automatic recovery.
- Streaming returns a role event, visible `to=user` deltas as the target
  resolves tokens, then the final usage/session event and `[DONE]` on success.
  Assistant proposals are never output. A cap inside a private channel can
  leave visible content empty. Nonstreaming metadata contains token IDs;
  treat them as sensitive, not just the visible text.

## Native state and resource boundaries

`position` counts target rows already computed. The final selected token
is pending, **not** an additional KV row. The next PREFILL consumes it once,
adds a turn close if the previous response was capped without one, then
computes the user suffix without another BOS or system prompt. HTTP usage
includes cached context. For timing use `x_salt.session.prefill_tokens`
(new rows, including pending/close), not `usage.prompt_tokens`.
`loaded_tokens` is reused KV, not a prediction-cache hit.

The little-endian GLKV001 envelope binds the pinned target, tokenizer,
template, assistant and split arithmetic profile. It contains turn metadata,
exact token history and pending token, chronological local BF16 K/V, compact
global fractional K/V, live draft K/V and unconsumed target features. The
reader restores those rows into existing startup-owned seats. No weight,
pointer, stale speculative suffix or host-specific build address is saved.
The destination must have sufficient context. Use only trusted, privately
transferred files with a known export ID. SHA-256 checks integrity; it does
not sign or encrypt the file. Offline ordered WAVE artifacts are incompatible.

Only export with informed permission. Checkpoints can expose conversation
content and model-generated history. A restored state confers no authorization
to act. Keep artifacts and their IDs private and outside version control.
