# Muse Glimmer 1.5 30B · Meta INT4 performance

[Build and serve](INT4.md) · [Short request](qualification.json) · [Offline replay](../../tools/long-context/README.md)

On the M4 Pro, reading the local BF16 ring directly saved **12.947 seconds**
per 7,936-input request versus expanding the same rows into FP32 scratch.
It helped all six long-request pairs but **did not help the short case on
average**. The ring setting remains opt-in.

These are text measurements on the [pinned Meta INT4 packages](int4.json),
not MLX Q4. Both platforms used eight workers, PREFILL tiles of up to 512
rows, greedy DFlash2 verification up to eight rows and the
`salt-fractional-bf16-split-v1` arithmetic track. The HTTP measurements
exclude startup, proof hashing and diagnostic recording. Requests were
nonstreaming, one at a time, without shared conversation history.

- **P/O** are actual input and generated token counts, including model framing.
  The 155-token prompt stopped naturally at 30 of 64 tokens with “Paris”.
  The longer incident-report prompts hit the 256-token cap. These measure
  runtime, not answer completeness or accuracy.
- **PREFILL** is native prompt time divided by P. **Decode** is native decode
  time divided by O − 1 because PREFILL supplies the first token.
- **Whole tk/s** is total input plus output tokens divided by total HTTP
  seconds, not generation speed. Elapsed times are means where repeated.
  Peak RSS is the maximum sampled server process-tree sum in decimal GB,
  not unique physical memory or total GPU memory.

## Apple M4 Pro · Metal graph · December 25, 2026

[PL30 build](INT4.md#apple-silicon-metal-graph-opt-in-pl30), 8,192 positions,
30 retained target layers, 22 streamed through three banks, four retained
draft layers, K32, top-16 shortlist, last-row output, linear global and direct
local attention. Native plan 11.312 GB, native limit 12 GB, tree cutoff 12.5 GB.
Three interleaved fresh processes per row; OS cache not flushed. **Expanded**
uses `GLIMMER_METAL_RING_PREFILL=0`; **Ring** uses `1`. All other selectors
match. These are reference-server measurements, not a new public HTTP sweep.

| P/O | Local KV read | PREFILL ms/input | Decode ms/advance | HTTP s | HTTP range s | Whole tk/s | Peak RSS GB |
|---|---|---:|---:|---:|---:|---:|---:|
| 155/30 | Expanded | 24.513 | 75.567 | 6.000 | 5.896–6.112 | 30.834 | 6.367 |
| 155/30 | Ring | 25.006 | 76.310 | 6.094 | 5.993–6.162 | 30.360 | 6.513 |
| 4,096/256 | Expanded | 24.565 | 107.211 | 127.979 | 127.607–128.549 | 34.006 | 6.514 |
| 4,096/256 | Ring | 23.103 | 105.669 | 121.594 | 121.316–121.828 | 35.791 | 6.708 |
| 7,936/256 | Expanded | 28.633 | 99.764 | 252.692 | 252.564–252.809 | 32.419 | 6.700 |
| 7,936/256 | Ring | 26.983 | 100.315 | 239.745 | 239.568–239.876 | 34.170 | 6.684 |

Ring reduced PREFILL by **5.95%** at P4096 and **5.76%** at P7936. At P155,
mean PREFILL rose 2.01% and HTTP time rose 1.56%. Decode was not changed.
Separate GPU runs measured local attention at 7.804 → 6.392 ms/input and
9.046 → 7.389 ms/input respectively for the two long prompts. Those runs
are not in the HTTP means.

Output IDs, text, position and draft decisions matched within each fixture.
Separate checks against the previous expanded implementation matched active
KV and state digests at all three lengths. This does not certify exported
state or cross-platform parity.

**SALT Core check.** The staged public build reproduced the Ring native
executable byte for byte. One fresh request through its own launcher
returned “Paris” with matching IDs, 390 local and 121 global panels:
25.049 ms/input, 76.417 ms/advance, 6.105 s HTTP, 30.305 whole tk/s and
3.737 GB peak tree RSS. This check is separate from the three-run means.

Native executable SHA-256:

- Expanded: `3e145e0897e09265a169496d57ad6d879bf467b152b34e85ea0a69850b312eb1`
- Ring: `b2ed6e8fb56f49ad3a7f961e69a10eb1185cd94573441f9ca15a74aca5deef8d`

## NVIDIA GB10 · full-resident CUDA · December 24, 2026

[INT4 CUDA resident](INT4.md#nvidia-gb10-full-resident-cuda), 1,048,576-position
capacity, W8, B512, DFlash2 X8, native limit 32 GB, tree cutoff 34 GB.
Each fresh process served P155 then P3840 as independent requests. **Default**
is one check using `GLIMMER_QUANT=int4 GLIMMER_DEVICE=cuda-resident`.
**Explicit** is a separate three-run reference with the same optimizations
selected explicitly, including split exponential reduction. The two builds
are not pooled. These numbers predate the public port; they are not a fresh
GPU run of SALT Core. P3840 is not the Mac P4096 workload.

| P/O | Build | n | PREFILL ms/input | Decode ms/advance | HTTP s | Whole tk/s |
|---|---|---:|---:|---:|---:|---:|
| 155/30 | Default | 1 | 2.948 | 29.383 | 1.313 | 140.874 |
| 155/30 | Explicit | 3 | 2.950 | 29.535 | 1.317 | 140.450 |
| 3,840/256 | Default | 1 | 1.095 | 36.014 | 13.400 | 305.675 |
| 3,840/256 | Explicit | 3 | 1.095 | 36.096 | 13.415 | 305.334 |

Peak tree RSS across both requests in a process was 24.185 GB for the default
check and at most 24.185 GB for the explicit runs. Separate split-reduction
on/off checks matched active KV and state digests for both requests.

## GB10 · saved-prefix replay · December 25, 2026

**Not a cold million-token PREFILL or HTTP benchmark.** One offline replay
per saved position in a fresh CUDA-resident process. W8, B512, DFlash2 X8,
1,048,576 positions, 32 GB native limit, 34 GB tree and cgroup cutoffs.
The runner restored an ordered reference prefix and used BF16-split for
the suffix. Each row generated 64 tokens (63 post-first advances).
**New tk/s** counts only new input and output divided by native suffix
PREFILL plus decode seconds. It excludes restore, startup and verification.

| Restored rows | New inputs | Decode start | Restore s | PREFILL ms/new input | Decode ms/advance | Target blocks | New tk/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,096 | 4,096 | 8,192 | 0.027 | 1.1575 | 61.699 | 21 | 482.15 |
| 8,192 | 4,096 | 12,288 | 0.135 | 1.1811 | 56.249 | 19 | 496.33 |
| 16,384 | 4,096 | 20,480 | 0.163 | 1.2525 | 37.863 | 12 | 553.52 |
| 32,768 | 4,096 | 36,864 | 0.214 | 1.3575 | 51.041 | 17 | 474.02 |
| 65,536 | 4,096 | 69,632 | 0.042 | 1.5655 | 35.871 | 11 | 479.70 |
| 131,072 | 4,096 | 135,168 | 0.529 | 2.0255 | 31.036 | 9 | 405.79 |
| 262,144 | 4,096 | 266,240 | 0.097 | 2.9408 | 34.663 | 9 | 292.35 |
| 524,288 | 4,096 | 528,384 | 0.167 | 4.7976 | 60.885 | 17 | 177.12 |
| 724,992 | 4,096 | 729,088 | 0.231 | 6.2311 | 34.083 | 8 | 150.34 |
| 1,044,480 | 3,840 | 1,048,320 | 0.295 | 8.6588 | 67.880 | 16 | 104.03 |

The last row processed 3,840 new inputs after restoring 1,044,480 rows.
Speculative acceptance varies with the suffix; decode cost is not a
function of position alone. Peak sampled tree RSS reached 24.317 GB.
These samples do not establish equivalence to an ordered continuation.

Stage executable SHA-256: `8412380bf6baab7b5bbc9b946cb5a60fccfc25162ea52b014ac6f600a68f792c`
