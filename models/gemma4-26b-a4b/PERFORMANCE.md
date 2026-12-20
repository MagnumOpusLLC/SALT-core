# Gemma 4 26B-A4B IT · HTTP performance

[Build and launch](../../README.md#gemma-quick-start) · [Concurrency measurements](benchmark.csv)

## P4096/O128 on Mac and Intel CPU · December 20, 2026

These are reference-build measurements, not timings of the SALT Core release
binary. Each host served one fresh, greedy, nonstreaming request with MLX
affine Q4, W8, B512, no assistant or proof hashing, and manifest recording
on. Both returned 128 tokens at the cap. Whole tk/s = (4,096 + 128) / HTTP
seconds, excluding startup. Peak RSS is the sampled sum for the server and
its descendants (80 ms polling interval, decimal GB); it may count shared
pages more than once.

| Host · recipe | NFQ N/F/Q | X ceiling | Expert cap / RSS limit GB | Prefill ms/input | Decode ms/completion | HTTP s | Whole tk/s | Peak RSS GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 Pro · `mac-metal` | 64/1/4 | 64 | 1 / 4.5 | 31.243 | 127.172 | 144.573 | 29.217 | 4.076 |
| Intel c6i.2xlarge · `ec2` | 32/1/4 | 32 | 6 / 14 | 233.850 | 381.117 | 1007.480 | 4.193 | 8.307 |

Both used CTX5120 with a 629,145,600-byte hybrid KV allocation, a 1 GB KV
budget, no cached prompt rows and DPR off. NFQ and X describe configuration,
not executed block widths. Both traces recorded 129 single-row decode-phase
executions including the synthetic close. Phase rates come from the original
server timing record, not the replay or the decode-only trace. Prompt IDs,
output IDs and text matched across hosts; final position was 4,225. This is
observable agreement, not a comparison of KV or full-state bytes.

The first Intel request hit the default 900 s server deadline (HTTP 500).
The same binary, recipe and request completed with `--gemma-timeout-s 3600`
and a 3,700 s client timeout. PREFILL alone took 957.848 s on the retry.
The table excludes the failed attempt and the separate keyed replay. Changing
the client timeout alone does not extend the server deadline.

## Long-request checks · December 20, 2026

DGX Spark GB10 full-resident `spark`, MLX affine Q4, W8, NFQ 48/1/4,
CTX5120, B256, P4096/O128. The two fresh processes each used 13 GB of
expert budget, 1 GB KV budget and a 60 GB RSS ceiling with a separate
40 GB process-tree cutoff. Greedy, proof and DPR off. Startup runs to
model discovery and is outside HTTP time. Whole tk/s = 4,224 / HTTP seconds.

| Target | Manifest | Startup s | Prefill ms/input | Decode ms/completion | HTTP s | Whole tk/s | Peak RSS GB |
|---|---|---:|---:|---:|---:|---:|---:|
| X1 | off | 4.279 | 14.227 | 82.674 | 69.057 | 61.167 | 16.259 |
| X2 · Google MTP | on | 4.284 | 14.233 | 66.937 | 66.976 | 63.068 | 17.099 |

The X1 launch produced no manifest. The X2 trace recorded 68 proposals;
60 were accepted, measured by the next execution's starting position.
Both matched the reference prompt and output IDs, text, usage and position,
including synthetic close. These are single observations with different
recording settings, not a controlled MTP speedup or a full-state proof.

Native build identity: `789e1665b0acb017443c2518efd0805f62621427bc4a528c7d08c22451af9cfa`.

## Shorter single-client checks · earlier build, December 20, 2026

DGX Spark GB10, `spark` registered CUDA, MLX affine Q4, W8, NFQ 48/1/4,
B256 (256 + 128 rows), CTX1024, KV budget 1 GB, 13 GB expert budget with
all 3,840 experts preloaded, 60 GB RSS ceiling. The `spark-hmm` control
uses 2 GB of demand-selected experts and a 16 GB RSS ceiling. One fresh
greedy HTTP call per configuration, P384/O128. No prompt hits, DPR or proof
hashing. All three runs used build `144a6e83a336f1d8d33a7022ef4fa1e3157e538066ad3ae510deb0a35a9f9472`.

| Target | Startup s | Prefill ms/input | Decode ms/completion | HTTP s | Whole tk/s | Peak RSS GB |
|---|---:|---:|---:|---:|---:|---:|
| X1 · partial, off | 3.527 | 17.021 | 50.673 | 13.141 | 38.963 | 5.525 |
| X1 · full, off | 4.026 | 12.477 | 34.881 | 9.347 | 54.777 | 16.085 |
| X2 · full, Google BF16 MTP | 4.290 | 12.614 | 30.074 | 8.774 | 58.353 | 16.924 |

On full CUDA, X2 reduced the server’s decode time per completion token by **13.8%** in
this pair. The assistant proposed 67 extra tokens; the target accepted 60.
All three replies identified the 14:37 UTC slot 41 lease violation, reached the
128-token limit and ended at position 513 including synthetic close. Prompt
and output IDs, text and usage matched. These are single observations, not
proof of complete state identity or a guarantee on other prompts.

Startup measures launch to model discovery. Whole tk/s = (P + O) / HTTP wall,
excluding startup. Peak RSS samples the wrapper and native child together.
On full CUDA, the mapped expert pool was 12.846 GB and the three source shards contributed
1.369 GB of resident pages. MTP added 0.839 GB. The device shares system
memory; do not add these figures to RSS. GB denotes decimal gigabytes.

## Long text with MTP · reference build, December 19, 2026

DGX Spark GB10 `spark` CUDA, MLX Q4, W8, NFQ 48/1/4, B256, X2 Google BF16
assistant, 13 GB full expert preload, 60 GB RSS ceiling, KV budget 1 GB.
One fresh greedy request per row with O128, no DPR or proof. These are
pre-concurrency-repair measurements from build `8b19340e5fe439cc8d3cef71b05ff8d9dba740a652e417ce9cab7c796dd3fe50`,
not a rerun on the public build.

| Prompt | CTX | Prefill ms/input | Decode ms/completion | HTTP s | Whole tk/s | Peak RSS GB |
|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 5120 | 14.178 | 67.406 | 66.811 | 63.223 | 17.098 |
| 12288 | 13312 | 15.723 | 126.011 | 209.546 | 59.252 | 17.448 |

Sliding layers retain a 1,024-row window; global layers retain absolute
history. When global scores exceed shared-memory capacity, MTP reuses the
existing exact score workspace. A separate CTX33792 startup and short request
is not an end-to-end 32K prompt benchmark.

## Concurrent clients · reference measurements, December 19–20, 2026

One pooled listener per row, one fresh engine and one independent session per
client. Heavy admission equals client count. MLX Q4, W8 per engine, X1,
CTX1024, KV budget 1 GB, P384/O128 per client, one synchronized greedy batch,
no MTP, DPR or proof. OS page cache uncontrolled. These were measured on
prior builds, not repeated for SALT Core. The CSV separates builds and gives
per-client latency bounds, launch intervals, memory and record counts.

- **P**: GB10 `spark-hmm`, NFQ 48/1/4, B256, 2 GB demand experts, 16 GB RSS
  ceiling. **F**: GB10 `spark`, same NFQ and B, 13 GB preload, 60 GB RSS ceiling.
  Both use repaired build `6ec5ede459ca`. **F0** uses the previous registered
  build `526d52b27170` for the complete full-resident sweep.
- **M**: M4 Pro `mac-metal`, NFQ 64/1/4, B512, mixed decode, 1 GB demand
  experts, 4.5 GB RSS ceiling. Build `1b6777be14fb`.
- Prefill and decode are per-client means. Wall spans first send through last
  response; aggregate tk/s = clients × 512 / wall. Steps/s counts the 127
  post-first advances per client over the common native decode envelope.
  RSS is the maximum per engine; PSS is peak sampled aggregate native
  proportional memory, not summed RSS. PSS was not sampled on macOS.

| Mode | Clients | Prefill ms/input | Decode ms/completion | HTTP s | Aggregate tk/s | Steps/s | RSS GB | PSS GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P | 1 | 17.30 | 49.80 | 13.15 | 38.93 | 19.88 | 5.47 | 4.37 |
| P | 2 | 37.26 | 77.55 | 24.42 | 41.93 | 25.53 | 5.48 | 6.67 |
| P | 3 | 54.77 | 119.07 | 36.55 | 42.03 | 24.88 | 5.49 | 8.87 |
| P | 4 | 75.73 | 156.36 | 49.45 | 41.42 | 25.33 | 5.49 | 10.76 |
| P | 5 | 91.39 | 195.97 | 60.62 | 42.23 | 25.20 | 5.49 | 12.85 |
| P | 6 | 113.43 | 235.27 | 74.20 | 41.40 | 25.15 | 5.49 | 14.72 |
| P | 7 | 131.78 | 274.71 | 86.38 | 41.49 | 25.15 | 5.49 | 16.70 |
| P | 8 | 153.02 | 315.27 | 99.82 | 41.04 | 25.04 | 5.49 | 18.59 |
| F | 1 | 12.53 | 35.28 | 9.42 | 54.34 | 28.04 | 16.04 | 14.31 |
| F | 8 | 119.94 | 307.54 | 86.11 | 47.57 | 25.69 | 16.04 | 28.98 |
| F0 | 1 | 12.39 | 34.90 | 9.32 | 54.95 | 28.35 | 16.04 | 14.31 |
| F0 | 2 | 29.15 | 74.76 | 20.94 | 48.90 | 26.34 | 16.04 | 16.69 |
| F0 | 3 | 43.83 | 112.89 | 31.54 | 48.70 | 25.99 | 16.04 | 19.39 |
| F0 | 4 | 58.68 | 151.39 | 42.26 | 48.47 | 26.06 | 16.04 | 21.06 |
| F0 | 5 | 73.26 | 190.02 | 52.88 | 48.41 | 25.90 | 16.04 | 22.68 |
| F0 | 6 | 88.23 | 229.10 | 63.71 | 48.22 | 25.78 | 16.04 | 24.57 |
| F0 | 7 | 103.70 | 268.00 | 74.72 | 47.97 | 25.78 | 16.04 | 26.80 |
| F0 | 8 | 119.84 | 307.26 | 86.03 | 47.61 | 25.54 | 16.04 | 28.98 |
| M | 1 | 26.04 | 113.84 | 24.83 | 20.62 | 8.69 | 2.84 | — |
| M | 2 | 37.54 | 185.95 | 38.72 | 26.44 | 10.65 | 2.22 | — |
| M | 3 | 50.94 | 220.93 | 48.35 | 31.77 | 13.45 | 2.58 | — |
| M | 4 | 64.86 | 222.96 | 53.92 | 37.98 | 17.77 | 3.10 | — |

Before the repair, partial CUDA returned one HTTP 500 at width 2 and a wrong
token despite HTTP 200 at width 4. Those attempts are not performance rows.
The repaired build used a page-shifted startup mapping for pageable CUDA
weights and an ordered shared K/V transform. All 36 partial and nine full
requests on that build matched the reference. The 45 native manifests had
1,455,390 detailed records and no drops. At eight clients, full residency
provided 15.9% more aggregate throughput than partial at 10.39 GB higher PSS.
Increasing concurrency did not multiply single-client GPU throughput.

A separate Mac full-preload trial stopped on host memory pressure before
one engine became ready (11.717 GB sampled RSS, 19 GB ceiling). No HTTP
measurement was collected, and higher widths were not launched.
