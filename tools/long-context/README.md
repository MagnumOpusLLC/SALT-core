# Glimmer: replay one saved prefix

This offline Linux GB10 tool is separate from HTTP serving. Use only authorized
local checkpoints and the original fixture. Saved state can retain sensitive
information; follow the [state notice](../../docs/COGNITIVE-STATE-RISK.md).
No weights, prompts, token lists or saved states are distributed here.

Use the [INT4 package instructions](../../models/muse-glimmer-1.5-30b/INT4.md)
to set `M`, `PACK`, `A`, `SALT_BUILD_PYTHON` and an absolute `GLIMMER_BIN_DIR`.
Provide `STATES` (private, owned by the current user), `REQUEST` (original
JSON request for 1,048,320 rendered prompt tokens and a 256-token output cap),
`IDS` (its exact JSON token array) and `RESULTS` (a new path with an existing
parent). The list command does not run inference. The example assumes an
existing compatible 524,288-row prefix.

```bash
T=tools/long-context/run.sh
bash "$T" --list --states "$STATES"
GLIMMER_QUANT=int4 GLIMMER_DEVICE=cuda-resident bash "$M/build.sh" prefill-stages
bash "$T" --replay 524288 --states "$STATES" --runner "$GLIMMER_BIN_DIR/glimmer-prefill-stages" \
  --target "$PACK" --draft "$A" --request "$REQUEST" --ids "$IDS" \
  --decode-probe bf16-split --output-cap 64 --results "$RESULTS"
```

Use an idle GPU, `nvidia-smi`, Linux `/proc` and a systemd user manager.
The launcher sets a 34 decimal GB cgroup limit, separate from the native
32 GB limit and process-tree monitor. Count only new suffix rows and
post-first output advances. Report restoration separately. For ordered
`.next` comparison, build with `GLIMMER_ATTENTION=ordered` and omit both
`--decode-probe` and `--output-cap`. A split run cannot produce or extend
an ordered reference. `--collect` explicitly writes new state and is not
part of a replay. Use `bash "$T" --help` for that separate mode.
