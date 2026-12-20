# Qwen4-35B-A3B serving performance

[Build and serve](../../README.md#qwen4-quick-start) · [48 reference measurements](benchmark.csv)

## P4096/O128 on Mac and Intel CPU · December 20, 2026

These are reference-build measurements, not timings of the SALT Core release
binary. Each host served one fresh, greedy, nonstreaming request with MLX
affine Q4, W8, B512, no assistant or proof hashing, and manifest recording
on. Both returned 128 tokens at the cap. Whole tk/s = (4,096 + 128) / HTTP
seconds, excluding startup. Peak RSS is the sampled sum for the server and
its descendants (80 ms polling interval, decimal GB); it may count shared
pages more than once.

| Host · whole-prompt X1 | CTX | RSS cutoff GB | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak RSS GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| M4 Pro · mixed Metal | 5120 | 4.5 | 23.397 | 177.745 | 118.534 | 35.635 | 3.954 |
| Intel c6i.2xlarge · CPU | 17408 | 6 | 209.507 | 690.283 | 946.276 | 4.464 | 3.438 |

Both used `QWEN4_BANK_POLICY=whole-prompt`, `QWEN4_PREFILL_B=512`,
`QWEN4_SPEC_WIDTH=1`, `--mem-limit-gb 6` and `lookahead` expert space.
Three banks held 1,358,954,496 bytes of expert weights. PREFILL loaded each
of 40 layers once, processing eight tiles per layer. The 19,166,764,288
logical bytes delivered across that pass are neither simultaneous residency
nor measured disk traffic. DECODE used 12 expert seats per layer and no
retained dense layers. Its denominator is 127 advances after the first token.

The same request produced identical prompt IDs, output IDs, text and final
position (4,223) on both hosts. CTX is the compiled capacity, not the prompt
length. Different capacities and a single run per host do not establish a
hardware speed ratio or full-state identity.

## Long-request checks · December 20, 2026

SALT Core, MLX affine Q4, W8, X1, greedy, independent fresh HTTP processes,
no assistants or proof hashing. Manifest output was explicitly enabled.
P/O are actual prompt and completion counts. Prefill supplies the first
choice; decode covers the next 127 advances. Startup is excluded from HTTP
wall. These are single observations, not sustained-rate guarantees.

| Profile | P/O | CTX | B | Startup s | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M4 Pro mixed Metal · whole-prompt | 4096/128 | 5120 | 512 | 6.875 | 23.714 | 177.357 | 119.775 | 35.266 | 2.573 |
| GB10 CUDA · full | 1024/128 | 2048 | 192 | 20.210 | 8.961 | 21.106 | 11.886 | 96.918 | 32.007 |
| GB10 CUDA · partial | 1024/128 | 2048 | 192 | 17.508 | 8.020 | 57.627 | 15.559 | 74.041 | 5.631 |

Mac used `QWEN4_BANK_POLICY=whole-prompt`, `QWEN4_METAL=1`, a 6 GB plan
and 4.5 GB external RSS cutoff. Three banks rotated once across 40 layers,
processing eight B512 tiles per layer. The readers delivered 19,166,764,288
logical bytes, not eight passes over the weights. All 10,240 experts were
loaded by lookahead with zero correction reads. This is why the short P83
case below is a smoke check, not the representative rotation rate.

The GB10 runners use CTX2048, so the same P4096 request is not supported.
Each CUDA trace recorded six prefill waits and 127 decode graph launches.
Full used 36 GB and partial 6 GB as ceilings. Mac peak is sampled process-group
RSS. GB10 peak includes host process-tree RSS plus the greater of the observed
NVML process bytes and declared CUDA allocation, not unique physical memory.
All three runs reproduced the reference prompt and output IDs at their own
P/O, with zero dropped events. State hashes were not measured.

Native binary SHA-256, in table order:

- `879e3e75790e0f986b93cea1a32f60ed3147c34081752ce25e6370164c1e4545`
- `bcb2d58fb2b43d6c1f109ac77725248a4d2c42162dd31a3d74f3e91ffd72efcd`
- `bd7420c8876504fc155d68e3955719a1b0ee279b04768b42e6b8f74439364820`

## Short smoke checks · earlier build, December 20, 2026

These P83/O16 checks test startup and response agreement. Do not use them
to characterize sustained decode or long-prompt layer rotation.

One fresh nonstreaming greedy request per build, MLX affine Q4, W8, CTX2048,
P83/O16, X1, assistant and proof off. M4 Pro used a 6 GB native limit and a
4.5 GB process-group RSS cutoff. DGX Spark GB10 used 36 GB full or 6 GB
partial. CUDA peak includes host RSS plus accounted device memory, not unique
physical RAM. Prefill supplies the first token; decode is per subsequent
advance. Whole tk/s counts 99 tokens divided by HTTP wall, excluding startup.

| Profile | B | Startup s | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mac CPU joined | 192 | 7.063 | 67.289 | 157.981 | 7.976 | 12.412 | 4.321 |
| Mac mixed Metal whole-prompt | 512 | 6.346 | 55.694 | 198.651 | 7.628 | 12.979 | 3.669 |
| Spark CUDA full | 192 | 20.007 | 8.548 | 15.981 | 0.958 | 103.379 | 32.007 |
| Spark CUDA partial | 192 | 17.493 | 10.615 | 64.843 | 1.862 | 53.172 | 5.631 |

All four produced the same 16 token IDs, including stop, and returned
`6,2,8,4,5,9` in a code fence. The two CUDA runs recorded 15 graph launches
each. The partial build required a locally authenticated DFlash descriptor
but issued zero proposals. All four manifests reported zero drops.

A separate short-prompt trial with the Mac Metal **CTX17408** whole-prompt
binary crossed the 4.5 GB external RSS cutoff at 4.614 GB and was stopped.
There is no HTTP timing for that attempt. Do not infer a universal residency
bound from the successful long-prompt samples below.

## Reference measurements · December 19, 2026

The following tables are the earlier serving benchmark, not reruns on the
public build. The public GB10 builds use checked-in sources and the common
HTTP adapter instead of replaying a historical tree. The partial profile uses
local receipt verification instead of a machine-specific file identity.

**Choose for the request, not just the fastest decode.** On Mac, adaptive mixed Metal X1 had the lowest HTTP time for P83/O16. Whole-prompt mixed Metal X1 finished sooner at P4096/O128 and P12288/O128. On DGX Spark, full CUDA made the largest difference when generating more than a few tokens: at P1024/O128 it saved 4.37 seconds over partial retention, while at O16 both finished in about 9.4 seconds.

## How to read these numbers

- **W8** means eight workers. **B** is the maximum prefill rows per tile (`QWEN4_PREFILL_B`), not the prompt length. **X** is the target decode width; an assistant can propose fewer rows than its maximum. **Metal** means mixed CPU/Metal. See [build and launch settings](../../README.md#qwen4-quick-start).
- December 19, 2026. MLX affine Q4, W8, normal greedy nonstreaming HTTP, one fresh server and empty request state per measurement. OS page cache not flushed. No proof mode. Single observations, not repeat statistics.
- **P/O** are actual prompt and output tokens, **CTX** is compiled capacity. Prefill produces the first choice. Decode includes assistant work where applicable and divides by **O−1** advances. **Whole tk/s** = (P+O) / HTTP seconds, not output-only speed. HTTP excludes startup. The CSV also includes startup and delivered output/s.
- **Peak GB** is sampled host process RSS in decimal GB, including the wrapper. CUDA uses peak sampled host RSS plus the larger of process NVML or declared CUDA allocation at each sample, not a unique physical footprint. The bounded plan was 6 GB, with an additional 4.5 GB Mac RSS cutoff. Full Spark profiles used a 36 GB ceiling.
- All 48 completed requests agreed on prompt IDs, output IDs, choices and usage within each P/O. The native manifests contain 3,729,233 detailed records and zero drops. This is output agreement, not a full-state or upstream equivalence proof. Length-capped samples are not task-quality scores.

## DGX Spark: full versus partial residency

**Configuration:** DGX Spark GB10 · MLX Q4 · W8 · B192 · X1, no proposals · one fresh greedy request per row, proof off. **Partial** used `--mem-limit-gb 6`; **full** used `--mem-limit-gb 36`. These are budgets, not measured peaks.

- **CUDA:** `build-gb10.sh` profiles `x1-partial-2048` (`QWEN4_RESIDENCY=seats64`, `QWEN4_LIMIT_GB=6` in the reference build) and `x1-full-2048` (`QWEN4_RESIDENCY=full`). These historical CUDA runs used profile-specific adapters. `seats64` is the selector name, not the measured seat count.
- **CPU:** archived CTX512 runners, not the current `whole-prompt` build. **Seats / dense** = decode expert slots per layer / dense layers retained across the model.

| Profile | P/O | CTX | Seats / dense | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak GB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Spark CUDA full | 83/16 | 2048 | 256 / 40 | 8.582 | 16.028 | 0.960 | 103.125 | 32.006 |
| Spark CUDA partial | 83/16 | 2048 | 25 / 40 | 10.609 | 53.374 | 1.698 | 58.292 | 5.631 |
| Spark CPU partial (archived) | 83/16 | 512 | 25 / 40 | 34.755 | 379.851 | 8.606 | 11.503 | 3.398 |
| Spark CPU full (archived) | 83/16 | 512 | 256 / 40 | 33.038 | 101.019 | 4.280 | 23.131 | 31.554 |
| Spark CUDA full | 512/16 | 2048 | 256 / 40 | 8.711 | 18.501 | 4.746 | 111.255 | 32.006 |
| Spark CUDA partial | 512/16 | 2048 | 25 / 40 | 8.195 | 53.241 | 5.003 | 105.535 | 5.631 |
| Spark CUDA full | 1024/16 | 2048 | 256 / 40 | 8.892 | 21.046 | 9.430 | 110.289 | 32.006 |
| Spark CUDA partial | 1024/16 | 2048 | 25 / 40 | 8.275 | 61.204 | 9.401 | 110.625 | 5.631 |
| Spark CUDA full | 1024/128 | 2048 | 256 / 40 | 8.859 | 20.958 | 11.763 | 97.934 | 32.006 |
| Spark CUDA partial | 1024/128 | 2048 | 25 / 40 | 8.218 | 60.537 | 16.133 | 71.405 | 5.631 |

Full residency held 31,261,491,440 bytes of text weights and had zero decode misses. At P1024/O128, CUDA full decoded **2.89×** as fast as partial, using 256 versus 25 expert seats per layer. Mean board utilization during decode was 96.00% versus 35.19%. Graphs and workspace differ, so this is a comparison of complete profiles.

The CPU full/partial pair is a **preserved CTX512/B192 build**. Only P83/O16 fits here; full decoded **3.76×** as fast. It is not the current CPU profile with a larger limit. The CUDA X1 replays use CTX2048/B192. Partial CUDA still authenticates a host-specific DFlash sidecar on startup but issues no draft. Neither CUDA replay implements the indexed attention needed for the long prompts below.

## Current CPU and mixed Metal: short prompts

**Configuration:** MLX Q4 · W8 · CTX2048 · `--mem-limit-gb 6` · one fresh greedy request per row, proof off. Mac also had a 4.5 GB RSS cutoff. **Seats / dense** = decode expert slots per layer / retained dense layers, as reported by that run.

- **Default:** Mac CPU, `joined`, B192, X1, no build overrides or assistant flag.
- **Whole:** `QWEN4_BANK_POLICY=whole-prompt`, B512, three banks, X1, assistants off. `QWEN4_METAL=0` for CPU or `1` for mixed Metal on M4 Pro.
- **Adaptive X1 / MTP / DFlash:** mixed Metal, `QWEN4_BANK_POLICY=adaptive`, B512, `QWEN4_BUILD_ASSISTANTS=1`. Select `--qwen4-assistant off` (X1), `mtp` (X2) or `dflash` (adaptive X2–X8).

| Profile | P/O | CTX | Seats / dense | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak GB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Mac CPU default | 83/16 | 2048 | 37 / 40 | 71.362 | 170.449 | 8.537 | 11.597 | 4.172 |
| Mac CPU whole | 83/16 | 2048 | 12 / 0 | 73.700 | 169.096 | 8.711 | 11.364 | 2.616 |
| Mac Metal whole | 83/16 | 2048 | 12 / 0 | 69.957 | 218.083 | 9.129 | 10.844 | 3.671 |
| Mac Metal adaptive X1 | 83/16 | 2048 | 25 / 40 | 62.753 | 114.675 | 6.993 | 14.158 | 2.701 |
| Mac Metal MTP | 83/16 | 2048 | 24 / 40 | 58.625 | 157.559 | 7.290 | 13.580 | 3.254 |
| Mac Metal DFlash | 83/16 | 2048 | 24 / 40 | 63.784 | 121.627 | 7.162 | 13.823 | 3.362 |
| Spark CPU whole | 83/16 | 2048 | 12 / 0 | 36.718 | 427.115 | 9.491 | 10.430 | 2.104 |
| Intel c6i CPU whole | 83/16 | 2048 | 12 / 0 | 424.139 | 583.385 | 44.033 | 2.248 | 2.103 |
| Mac CPU default | 512/16 | 2048 | 37 / 40 | 59.643 | 146.719 | 32.761 | 16.117 | 4.197 |
| Mac CPU whole | 512/16 | 2048 | 12 / 0 | 49.200 | 185.990 | 28.017 | 18.846 | 2.624 |
| Mac Metal whole | 512/16 | 2048 | 12 / 0 | 24.856 | 241.087 | 16.407 | 32.181 | 2.542 |
| Mac Metal adaptive X1 | 512/16 | 2048 | 25 / 40 | 25.449 | 154.164 | 15.405 | 34.275 | 2.798 |
| Mac Metal MTP | 512/16 | 2048 | 25 / 40 | 24.668 | 265.210 | 16.672 | 31.671 | 2.975 |
| Mac Metal DFlash | 512/16 | 2048 | 24 / 40 | 25.601 | 298.259 | 17.629 | 29.950 | 3.559 |
| Spark CPU whole | 512/16 | 2048 | 12 / 0 | 31.012 | 430.399 | 22.371 | 23.602 | 2.256 |
| Intel c6i CPU whole | 512/16 | 2048 | 12 / 0 | 206.712 | 623.094 | 115.255 | 4.581 | 2.255 |
| Mac CPU default | 1024/16 | 2048 | 37 / 40 | 59.850 | 145.981 | 63.510 | 16.375 | 4.124 |
| Mac CPU whole | 1024/16 | 2048 | 12 / 0 | 54.589 | 194.519 | 58.843 | 17.674 | 2.834 |
| Mac Metal whole | 1024/16 | 2048 | 12 / 0 | 22.899 | 218.035 | 26.772 | 38.847 | 2.899 |
| Mac Metal adaptive X1 | 1024/16 | 2048 | 25 / 40 | 25.177 | 150.292 | 28.088 | 37.027 | 2.788 |
| Mac Metal MTP | 1024/16 | 2048 | 24 / 40 | 25.054 | 244.531 | 29.376 | 35.403 | 3.289 |
| Mac Metal DFlash | 1024/16 | 2048 | 24 / 40 | 25.368 | 216.427 | 29.268 | 35.533 | 3.695 |
| Spark CPU whole | 1024/16 | 2048 | 12 / 0 | 31.434 | 343.799 | 37.383 | 27.820 | 2.289 |
| Intel c6i CPU whole | 1024/16 | 2048 | 12 / 0 | 199.838 | 585.241 | 213.488 | 4.871 | 2.289 |

Mac is an Apple M4 Pro, Intel is an EC2 c6i.2xlarge, and Spark CPU is the ARM CPU on DGX Spark. **Metal** means mixed CPU/Metal, not full GPU. The unconfigured CPU build is joined B192. Whole-prompt X1 and the adaptive Metal bundle use B512. MTP and DFlash are separate startup choices for the adaptive bundle. No assistant beat adaptive X1 on decode or HTTP time on these three short-output prompts.

## Long prompts: incident report, O128

**Configuration:** MLX Q4 · W8 · B512 · `--mem-limit-gb 6` · one fresh greedy request per row, proof off. Mac RSS cutoff: 4.5 GB. Set `QWEN4_CONTEXT` to the row’s **CTX**; both Intel rows used 17408. **Seats / dense** = decode expert slots per layer / retained dense layers, not fixed launch settings.

- **Whole:** `QWEN4_BANK_POLICY=whole-prompt`, three banks, X1 with assistants off. `QWEN4_METAL=0` for CPU or `1` for mixed Metal.
- **Adaptive X1 / MTP / DFlash:** M4 Pro mixed Metal, `QWEN4_BANK_POLICY=adaptive`, `QWEN4_BUILD_ASSISTANTS=1`. The respective `--qwen4-assistant` values are `off` (X1), `mtp` (X2) and `dflash` (adaptive X2–X8).

| Profile | P/O | CTX | Seats / dense | Prefill ms/input | Decode ms/advance | HTTP s | Whole tk/s | Peak GB |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|
| Mac CPU whole | 4096/128 | 5120 | 12 / 0 | 134.450 | 245.017 | 581.902 | 7.259 | 3.361 |
| Mac Metal whole | 4096/128 | 5120 | 12 / 0 | 24.582 | 192.100 | 125.216 | 33.734 | 3.722 |
| Mac Metal adaptive X1 | 4096/128 | 5120 | 25 / 40 | 29.863 | 135.734 | 139.681 | 30.240 | 2.897 |
| Mac Metal MTP | 4096/128 | 5120 | 22 / 40 | 40.165 | 168.958 | 186.101 | 22.697 | 3.255 |
| Mac Metal DFlash | 4096/128 | 5120 | 24 / 35 | 37.890 | 280.052 | 190.853 | 22.132 | 3.479 |
| Spark CPU whole | 4096/128 | 5120 | 12 / 0 | 34.830 | 450.572 | 199.983 | 21.122 | 2.872 |
| Intel c6i CPU whole | 4096/128 | 17408 | 12 / 0 | 205.421 | 536.474 | 909.927 | 4.642 | 3.437 |
| Mac CPU whole | 12288/128 | 17408 | 12 / 0 | 135.919 | 242.672 | 1701.203 | 7.298 | 3.171 |
| Mac Metal whole | 12288/128 | 17408 | 12 / 0 | 31.463 | 198.344 | 412.320 | 30.113 | 3.615 |
| Mac Metal adaptive X1 | 12288/128 | 17408 | 23 / 40 | 39.842 | 162.248 | 510.604 | 24.316 | 3.268 |
| Mac Metal MTP | 12288/128 | 17408 | 16 / 30 | 38.019 | 215.500 | 494.913 | 25.087 | 3.119 |
| Mac Metal DFlash | 12288/128 | 17408 | 24 / 12 | 41.729 | 564.421 | 584.780 | 21.232 | 3.855 |
| Spark CPU whole | 12288/128 | 17408 | 12 / 0 | 39.153 | 470.299 | 541.034 | 22.949 | 3.986 |
| Intel c6i CPU whole | 12288/128 | 17408 | 12 / 0 | 208.439 | 565.882 | 2633.565 | 4.715 | 3.985 |

Whole-prompt X1 made **40 layer loads** at both lengths, processing eight or 24 tiles per layer with three reusable banks. Logical layer traffic was 19,166,764,288 bytes per prompt, not physical disk bytes. Adaptive X1 made 320 or 960 layer visits. On Mac, whole-prompt reduced HTTP time by **10.36%** and **19.25%** versus adaptive X1, despite slower decode. The profiles have different decode residency. At P12288, MTP accepted 60/67 proposals and DFlash 67/200; neither beat whole-prompt X1.

The Intel P4096 request exceeded the 900-second deadline at CTX5120. The reported result uses the **same CTX17408 binary** as Intel P12288, the identical request body, and its standard 3,600-second deadline. No timeout was changed. The original failure is excluded from the 48 timings. P4096 identified premature reuse of slot 41; the P12288 response reached its cap before completing the requested report.
