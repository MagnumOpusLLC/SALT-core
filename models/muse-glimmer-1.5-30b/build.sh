#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model=models/muse-glimmer-1.5-30b
out=${GLIMMER_BIN_DIR:-../bin}
mkdir -p "$out"
case $(uname -s) in
  Darwin) cc=${CC:-/opt/homebrew/opt/llvm/bin/clang}; link=(-Wl,-dead_strip) ;;
  Linux) cc=${CC:-cc}; link=(-Wl,--gc-sections) ;;
  *) exit 2 ;;
esac
flags=(-std=c99 -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off
       -ffunction-sections -fdata-sections -pthread -Iinclude -Isrc -I"$model")
if [[ $(uname -s) == Linux ]]; then flags+=(-D_POSIX_C_SOURCE=200809L); fi
scratch=$(mktemp -d "${TMPDIR:-$out}/glimmer-build.XXXXXXXX")
trap 'rm -f "$scratch/native.o" "$scratch/test" "$scratch/projection_cuda.o" "$scratch/test_graph.o" "$scratch/glimmer_leaves.cuh" "$scratch/glimmer_metal.h"; rmdir "$scratch"' EXIT
device=${GLIMMER_DEVICE:-cpu}
quant=${GLIMMER_QUANT:-mlx4}
# Full-resident Meta INT4 on GB10. Do not change the package selection,
# the 4K control, or any other backend's arithmetic. Resolve dependencies
# before validating the switches and generating the pinned CUDA leaves.
if [[ $device == cuda-resident && $quant == int4 ]]; then
    : "${GLIMMER_LONG_CUDA:=1}"
    if [[ $GLIMMER_LONG_CUDA == 1 && -z ${GLIMMER_CUDA_ATTENTION+x} ]]; then
        : "${GLIMMER_ATTENTION:=bf16-split}"
    fi
    if [[ ${GLIMMER_ATTENTION:-ordered} == bf16-split ]]; then
        : "${GLIMMER_CUDA_I8_VECTOR:=1}"
        : "${GLIMMER_CUDA_FFN_STAGES:=1}"
        : "${GLIMMER_CUDA_FFN_TILE128:=$GLIMMER_CUDA_FFN_STAGES}"
        : "${GLIMMER_CUDA_PREFILL_PROJECTIONS:=1}"
        if [[ ${GLIMMER_CUDA_FFN_PAIR:-0} == 0 ]]; then
            : "${GLIMMER_CUDA_FFN_DP4A:=$GLIMMER_CUDA_I8_VECTOR}"
        fi
        : "${GLIMMER_CUDA_ATTENTION_RINT:=1}"
        : "${GLIMMER_CUDA_ATTENTION_SCALED:=$GLIMMER_CUDA_ATTENTION_RINT}"
        : "${GLIMMER_CUDA_ATTENTION_IDENTITY_RESCALE:=$GLIMMER_CUDA_ATTENTION_SCALED}"
        : "${GLIMMER_CUDA_ATTENTION_SPLIT_REDUCTION:=$GLIMMER_CUDA_ATTENTION_IDENTITY_RESCALE}"
        export GLIMMER_CUDA_ATTENTION_RINT GLIMMER_CUDA_ATTENTION_SCALED GLIMMER_CUDA_ATTENTION_SPLIT_REDUCTION
    fi
fi
case ${GLIMMER_LONG_CUDA:-0} in
    0) ;;
    1) [[ $device == cuda-resident && $quant == int4 ]] || exit 2 ;;
    *) exit 2 ;;
esac
# The C99 profile cannot be combined with the older CUDA-only experiment.
case ${GLIMMER_ATTENTION:-ordered} in
    ordered) ;;
    bf16-c99|bf16-split)
        if [[ $GLIMMER_ATTENTION == bf16-split ]]; then flags+=(-DGL_BF_SPLIT=1); fi
        [[ $quant == int4 && ${GLIMMER_CUDA_ATTENTION:-ordered} == ordered ]] || exit 2
        if [[ ${GLIMMER_METAL_TREE:-0} != 0 ]]; then
            # Only the direct split kernel resolves paths in compact KV.
            [[ $GLIMMER_ATTENTION == bf16-split && ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 ]] || exit 2
        fi
        case $device in
            cpu|cpu-resident|metal-graph) ;;
            cuda-resident) [[ ${GLIMMER_LONG_CUDA:-0} == 1 ]] || exit 2 ;;
            *) exit 2 ;;
        esac
        flags+=(-DGL_BF16_C99=1)
        if [[ $device == cuda-resident ]]; then flags+=(-DGL_BF16_ATTENTION=1); fi ;;
    *) printf 'GLIMMER_ATTENTION must be ordered, bf16-c99 or bf16-split\n' >&2; exit 2 ;;
esac
case ${GLIMMER_CUDA_ATTENTION:-ordered} in
    ordered) ;;
    bf16)
        [[ ${GLIMMER_LONG_CUDA:-0} == 1 ]] || {
            printf 'BF16 attention requires the long INT4 CUDA resident build\n' >&2; exit 2;
        }
        flags+=(-DGL_BF16_ATTENTION=1) ;;
    *) printf 'GLIMMER_CUDA_ATTENTION must be ordered or bf16\n' >&2; exit 2 ;;
esac
# Opt-in capacity for the linear compact split-history Metal profile.
case ${GLIMMER_METAL_CONTEXT:-4096} in
    4096) ;;
    8192) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
             ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 && ${GLIMMER_METAL_CAPTURE:-1} == 1 &&
             ${GLIMMER_METAL_TREE:-0} == 0 &&
             ( ${GLIMMER_METAL_TARGET_KEEP:-0} == 0 || ${GLIMMER_METAL_TARGET_KEEP:-0} == spread30 || ${GLIMMER_METAL_TARGET_KEEP:-0} == pl30 ) &&
             ${GLIMMER_METAL_READY:-host} == host ]] || exit 2
          flags+=(-DGL_METAL_CONTEXT=8192) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_SPLIT_EXP:-0} in
    0) ;;
    1) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
          ${GLIMMER_METAL_BF_STRIPES:-1} == 4 && ${GLIMMER_METAL_KV_TILE:-0} == 0 &&
          ${GLIMMER_METAL_PACKED_DECODE:-0} != shared ]] || exit 2
       flags+=(-DGL_METAL_SPLIT_EXP=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_LOCAL_REUSE:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_CONTEXT:-4096} == 8192 ]] || exit 2
       flags+=(-DGL_METAL_LOCAL_REUSE=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_ACTIVE_SPLITS:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_CONTEXT:-4096} == 8192 && ${GLIMMER_METAL_SPLIT_EXP:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_ACTIVE_SPLITS=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_BF_ROWS:-0} in
    0) ;;
    1) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
          ${GLIMMER_METAL_BF_STRIPES:-1} == 4 && ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_BF_ROWS=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_PACKED_DECODE:-0} in
    0) ;;
    1|shared) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split ]] || exit 2
       flags+=(-DGL_METAL_PACKED_DECODE=1)
       if [[ $GLIMMER_METAL_PACKED_DECODE == shared ]]; then flags+=(-DGL_METAL_PACKED_SHARED=1); fi ;;
    *) exit 2 ;;
esac
# Linear X8 only. Other captured widths and PREFILL keep the direct profile.
case ${GLIMMER_METAL_KV_TILE:-0} in
    0) ;;
    2|4|8|2r) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
              ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 && ${GLIMMER_METAL_CAPTURE:-1} == 1 &&
              ${GLIMMER_METAL_BF_STRIPES:-1} == 4 && ${GLIMMER_METAL_TREE:-0} == 0 &&
              ${GLIMMER_METAL_BF_ROWS:-0} == 0 ]] || exit 2
           flags+=("-DGL_METAL_KV_TILE=${GLIMMER_METAL_KV_TILE%r}")
           if [[ $GLIMMER_METAL_KV_TILE == 2r ]]; then flags+=(-DGL_METAL_KV_REG=1); fi ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_FILE_KEEP:-0} in
    0) ;;
    1|resident) [[ ${GLIMMER_METAL_TARGET_KEEP:-0} == pl30 && ${GLIMMER_METAL_DOT:-mpp} == register &&
          ${GLIMMER_METAL_STREAM_SHARD:-0} == 123 && ${GLIMMER_METAL_CAPTURE:-1} == 1 ]] || exit 2
       flags+=(-DGL_METAL_FILE_KEEP=1)
       if [[ $GLIMMER_METAL_FILE_KEEP == resident ]]; then flags+=(-DGL_METAL_FILE_RESIDENT=1); fi ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_TARGET_KEEP:-0} in
    0) ;;
    spread5)
        [[ $device == metal-graph && $quant == int4 && ${GLIMMER_BANKS:-3} == 7 &&
           ${GLIMMER_METAL_ADVISE:-0} == claim && ${GLIMMER_METAL_BLOCK_IO:-0} == 0 &&
           ${GLIMMER_METAL_RUNWAY:-0} == shared && ${GLIMMER_METAL_DRAFT_KEEP:-0} == 5 ]] || exit 2
        flags+=(-DGL_METAL_TARGET_KEEP=1 -DGL_METAL_SPREAD5=1) ;;
    spread30|pl30)
        [[ $device == metal-graph && $quant == int4 && ${GLIMMER_BANKS:-3} == 3 &&
           ${GLIMMER_METAL_CONTEXT:-4096} == 8192 && ${GLIMMER_METAL_READY:-} == host &&
           ${GLIMMER_METAL_ADVISE:-0} == claim-ahead && ${GLIMMER_METAL_RUNWAY:-0} == 0 &&
           ${GLIMMER_METAL_BLOCK_IO:-0} == 0 && ${GLIMMER_METAL_DRAFT_KEEP:-0} == 4 ]] || exit 2
        flags+=(-DGL_METAL_TARGET_KEEP=1 -DGL_METAL_SPREAD30=1)
        if [[ $GLIMMER_METAL_TARGET_KEEP == pl30 ]]; then flags+=(-DGL_METAL_PL30=1); fi ;;
    3-11|spread9)
        [[ $device == metal-graph && $quant == int4 && ${GLIMMER_BANKS:-3} == 3 &&
           ${GLIMMER_METAL_ADVISE:-0} == claim && ${GLIMMER_METAL_BLOCK_IO:-0} == 0 ]] || exit 2
        flags+=(-DGL_METAL_TARGET_KEEP=1)
        if [[ $GLIMMER_METAL_TARGET_KEEP == spread9 ]]; then
            [[ ${GLIMMER_METAL_RUNWAY:-0} == shared && ${GLIMMER_METAL_DRAFT_KEEP:-0} == 5 ]] || exit 2
            flags+=(-DGL_METAL_SPREAD9=1)
        fi ;;
    *) exit 2 ;;
esac
# Limit advisory cache population by compact target stream ordinal only.
case ${GLIMMER_METAL_ADVICE_FIRST_STREAM:-1} in
    1) ;;
    8|16) [[ ${GLIMMER_METAL_TARGET_KEEP:-0} == pl30 && ${GLIMMER_METAL_FILE_KEEP:-0} == 0 &&
             ${GLIMMER_METAL_STREAM_SHARD:-0} == 123 && ${GLIMMER_METAL_TARGET_READERS:-4} == 8 ]] || exit 2
          flags+=("-DGL_METAL_ADVICE_FIRST_STREAM=$GLIMMER_METAL_ADVICE_FIRST_STREAM") ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_LAST_ROW:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_ADVICE_FIRST_STREAM:-1} == 16 && ${GLIMMER_METAL_SPLIT_EXP:-0} == 1 &&
          ${GLIMMER_METAL_DOT:-mpp} == register && ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_LAST_ROW=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_MERGE_SCALARS:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_LAST_ROW:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_MERGE_SCALARS=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_TOP16:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_LAST_ROW:-0} == 1 && ${GLIMMER_METAL_MERGE_SCALARS:-0} == 0 &&
          ${GLIMMER_METAL_TREE:-0} == 0 ]] || exit 2
       flags+=(-DGL_METAL_TOP16=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_FFN_SG2:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_TOP16:-0} == 1 && ${GLIMMER_METAL_CAPTURE:-1} == 1 &&
          ${GLIMMER_METAL_KV_TILE:-0} == 0 ]] || exit 2
       flags+=(-DGL_METAL_FFN_SG2=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_K_UNROLL:-4} in
    4) ;;
    32) [[ ${GLIMMER_METAL_TOP16:-0} == 1 && ${GLIMMER_METAL_FFN_SG2:-0} == 0 &&
           ${GLIMMER_METAL_CAPTURE:-1} == 1 ]] || exit 2
        flags+=(-DGL_METAL_K32=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_GLOBAL_LINEAR:-0} in
    0) ;;
    1) [[ $device == metal-graph && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
          ${GLIMMER_METAL_BF_STRIPES:-1} == 4 && ${GLIMMER_METAL_K_UNROLL:-4} == 32 &&
          ${GLIMMER_METAL_BF_ROWS:-0} == 0 && ${GLIMMER_METAL_KV_TILE:-0} == 0 ]] || exit 2
       flags+=(-DGL_METAL_GLOBAL_LINEAR=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_LOCAL_DIRECT:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_GLOBAL_LINEAR:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_LOCAL_DIRECT=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_RING_PREFILL:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_LOCAL_DIRECT:-0} == 1 && ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 &&
          ${GLIMMER_METAL_LOCAL_REUSE:-0} == 0 ]] || exit 2
       flags+=(-DGL_METAL_RING_PREFILL=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_PROJECTION_READY:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_TARGET_KEEP:-0} == spread9 && ${GLIMMER_METAL_READY:-host} == reuse ]] || exit 2
       flags+=(-DGL_METAL_PROJECTION_READY=1) ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_RUNWAY:-0} in
    0) ;;
    1|shared)
        [[ ${GLIMMER_METAL_TARGET_KEEP:-0} != 0 && ${GLIMMER_METAL_TARGET_READERS:-4} == 8 ]] || exit 2
        flags+=(-DGL_METAL_RUNWAY=1)
        if [[ $GLIMMER_METAL_RUNWAY == shared ]]; then flags+=(-DGL_METAL_SHARED_HINTS=1); fi ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_EMBED_KEEP:-0} in
    0) ;;
    metadata|full)
        [[ ${GLIMMER_METAL_RUNWAY:-0} == shared ]] || exit 2
        flags+=(-DGL_METAL_EMBED_KEEP=1)
        if [[ $GLIMMER_METAL_EMBED_KEEP == full ]]; then flags+=(-DGL_METAL_EMBED_VALUES=1); fi ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_TREE:-0} in
    0) ;;
    11|12|13|14|15|16)
        [[ $device == metal-graph && $quant == int4 && ${GLIMMER_METAL_CAPTURE:-1} == 1 ]] || exit 2
        flags+=("-DGL_METAL_TREE=$GLIMMER_METAL_TREE") ;;
    *) exit 2 ;;
esac
case ${GLIMMER_METAL_TREE_WIDE:-0} in
    0) ;;
    1) [[ ${GLIMMER_METAL_TREE:-0} == 11 && ${GLIMMER_METAL_DOT:-mpp} == register &&
          ${GLIMMER_METAL_PACKED_DECODE:-0} == 1 ]] || exit 2
       flags+=(-DGL_METAL_TREE_WIDE=1) ;;
    *) exit 2 ;;
esac
case $quant in
    mlx4) ;;
    int4)
        flags+=(-DGL_INT4=1)
        if [[ $(uname -m) == arm64 || $(uname -m) == aarch64 ]]; then
            flags+=(-march=native)
        fi
        case $device in
            cpu|metal|cuda) ;;
            metal-graph|metal-graph-resident)
                [[ $(uname -sm) == 'Darwin arm64' && -z ${GLIMMER_METAL_PANEL+x} ]] || exit 2
                flags+=(-DGL_METAL_GRAPH=1 -DGL_METAL_PANEL=1 -I"$scratch")
                case ${GLIMMER_METAL_DOT:-mpp} in
                    mpp) ;;
                    register) flags+=(-DGL_METAL_REGISTER=1) ;;
                    *) exit 2 ;;
                esac
                case ${GLIMMER_METAL_CAPTURE:-1} in
                    1) flags+=(-DGL_METAL_CAPTURE=1) ;;
                    0) ;;
                    *) exit 2 ;;
                esac
                if [[ $device == metal-graph-resident ]]; then
                    [[ -z ${GLIMMER_BANKS+x} ]] || exit 2
                    flags+=(-DGL_RESIDENT=1)
                else
                    flags+=(-DGL_METAL_WALK=1)
                    case ${GLIMMER_METAL_DRAFT_KEEP:-0} in
                        0) ;;
                        5) [[ ${GLIMMER_METAL_EMBED_KEEP:-0} == full && ${GLIMMER_METAL_CAPTURE:-1} == 1 ]] || exit 2
                           flags+=(-DGL_METAL_DRAFT_KEEP=5) ;;
                        1|2|3|4) [[ ${GLIMMER_BANKS:-3} == 3 ]] || exit 2
                                 flags+=("-DGL_METAL_DRAFT_KEEP=$GLIMMER_METAL_DRAFT_KEEP") ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_READY:-host} in
                        host) ;;
                        reader) flags+=(-DGL_METAL_READER_READY=1) ;;
                        reuse) flags+=(-DGL_METAL_READER_READY=1 -DGL_METAL_WAIT_REUSE=1) ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_TARGET_READERS:-4} in
                        4) ;;
                        2|6|8) flags+=("-DGL_METAL_TARGET_READERS=$GLIMMER_METAL_TARGET_READERS") ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_ADVISE:-0} in
                        0) ;;
                        1) flags+=(-DGL_METAL_ADVISE=1) ;;
                        claim|claim-ahead)
                            if [[ $GLIMMER_METAL_ADVISE == claim-ahead ]]; then
                                [[ ${GLIMMER_METAL_READY:-} == host ]] || exit 2
                                flags+=(-DGL_METAL_CLAIM_AHEAD=1)
                            fi
                            # Explicit host READY isolates the reader work queue from
                            # reader-side Metal signaling and refill policy.
                            if [[ ${GLIMMER_METAL_READY:-} == host ]]; then
                                [[ ${GLIMMER_BANKS:-3} == 3 &&
                                   ( ${GLIMMER_METAL_TARGET_KEEP:-0} == 0 || ${GLIMMER_METAL_TARGET_KEEP:-0} == spread30 || ${GLIMMER_METAL_TARGET_KEEP:-0} == pl30 ) &&
                                   ${GLIMMER_METAL_RUNWAY:-0} == 0 ]] || exit 2
                            else
                                [[ ${GLIMMER_METAL_READY:-host} == reuse &&
                                   ( ${GLIMMER_BANKS:-3} == 3 || ${GLIMMER_METAL_TARGET_KEEP:-0} == spread5 ) ]] || exit 2
                            fi
                            flags+=(-DGL_METAL_ADVISE=1 -DGL_METAL_CLAIM=1) ;;
                        after-slice)
                            [[ ${GLIMMER_METAL_READY:-host} != host ]] || exit 2
                            flags+=(-DGL_METAL_ADVISE=1 -DGL_METAL_ADVISE_AFTER_SLICE=1) ;;
                        suffix|stripe)
                            [[ ${GLIMMER_METAL_STREAM_SHARD:-0} == 123 ]] || exit 2
                            flags+=(-DGL_METAL_ADVISE=1)
                            if [[ $GLIMMER_METAL_ADVISE == suffix ]]; then
                                flags+=(-DGL_METAL_ADVISE_FROM=16)
                            else
                                flags+=(-DGL_METAL_ADVISE_STRIPE=1)
                            fi ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_READAHEAD:-auto} in
                        auto) ;;
                        off) flags+=(-DGL_METAL_NO_RA=1) ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_BLOCK_IO:-0} in
                        0) ;;
                        1) [[ ${GLIMMER_BANKS:-3} == 3 && ${GLIMMER_METAL_STREAM_SHARD:-0} != 0 ]] || exit 2
                           flags+=(-DGL_METAL_BLOCK_IO=1) ;;
                        *) exit 2 ;;
                    esac
                    case ${GLIMMER_METAL_STREAM_SHARD:-0} in
                        0) ;;
                        1|2|3) flags+=("-DGL_METAL_STREAM_SHARD=$GLIMMER_METAL_STREAM_SHARD") ;;
                        12|13|23|123) [[ ${GLIMMER_METAL_BLOCK_IO:-0} == 0 ]] || exit 2
                                      flags+=("-DGL_METAL_STREAM_SHARD=$GLIMMER_METAL_STREAM_SHARD") ;;
                        decode) [[ ${GLIMMER_METAL_BLOCK_IO:-0} == 0 ]] || exit 2
                                flags+=(-DGL_METAL_DECODE_IO=1) ;;
                        *) exit 2 ;;
                    esac
                fi
                "${SALT_BUILD_PYTHON:-python3}" -IB "$model/metal_leaves.py" "$scratch/glimmer_metal.h" "${GLIMMER_ATTENTION:-ordered}"
                device=metal ;;
            cuda-graph|cuda-resident) [[ -z ${GLIMMER_GRAPH_Q4+x} ]] || exit 2 ;;
            cpu-resident|metal-resident|cuda-mixed-resident)
                [[ -z ${GLIMMER_BANKS+x} ]] || exit 2
                flags+=(-DGL_RESIDENT=1)
                device=${device%%-*} ;;
            *) printf 'unsupported INT4 execution profile\n' >&2; exit 2 ;;
        esac ;;
    *) printf 'GLIMMER_QUANT must be mlx4 or int4\n' >&2; exit 2 ;;
esac
banks=${GLIMMER_BANKS:-3}
case $banks in
    3|6) flags+=("-DGL_TARGET_BANKS=$banks") ;;
    7) [[ ${GLIMMER_METAL_TARGET_KEEP:-0} == spread5 ]] || exit 2
       flags+=(-DGL_TARGET_BANKS=7) ;;
    *) printf 'GLIMMER_BANKS must be 3, 6 or 7 (spread5 only)\n' >&2; exit 2 ;;
esac
case $device in
    cpu) ;;
    metal)
        [[ $(uname -sm) == 'Darwin arm64' ]] || exit 2
        flags+=(-DGL_METAL=1)
        case ${GLIMMER_METAL_PANEL:-0} in
            0) ;;
            1) [[ $quant == int4 ]] || exit 2; flags+=(-DGL_METAL_PANEL=1) ;;
            walk) [[ $quant == int4 && ${GLIMMER_DEVICE} == metal ]] || exit 2
                  flags+=(-DGL_METAL_PANEL=1 -DGL_METAL_WALK=1) ;;
            *) exit 2 ;;
        esac
        link+=("$model/projection_metal.m" -framework Metal -framework Foundation) ;;
    cuda|cuda-graph|cuda-resident)
        [[ $(uname -sm) == 'Linux aarch64' ]] || exit 2
        cuda=${CUDA_HOME:-/usr/local/cuda}
        flags+=(-DGL_CUDA=1)
        extra=(-DGL_CUDA=1 -Iinclude -Isrc)
        if [[ $quant == int4 ]]; then extra+=(-DGL_INT4=1); fi
        if [[ $device != cuda ]]; then
            flags+=(-DGL_CUDA_GRAPH=1)
            extra+=(-DGL_CUDA_GRAPH=1 "-DGL_TARGET_BANKS=$banks" -I"$scratch")
            if [[ $device == cuda-resident ]]; then
                [[ -z ${GLIMMER_BANKS+x} ]] || { printf 'Resident weights do not use banks\n' >&2; exit 2; }
                flags+=(-DGL_RESIDENT=1)
                extra+=(-DGL_RESIDENT=1)
                if [[ ${GLIMMER_LONG_CUDA:-0} == 1 ]]; then
                    flags+=(-DGL_LONG_CUDA=1)
                    extra+=(-DGL_LONG_CUDA=1)
                    if [[ ${GLIMMER_ATTENTION:-ordered} == bf16-* ]]; then
                        extra+=(-DGL_BF16_ATTENTION=1 -DGL_BF16_C99=1)
                        if [[ $GLIMMER_ATTENTION == bf16-split ]]; then extra+=(-DGL_BF_SPLIT=1); fi
                    elif [[ ${GLIMMER_CUDA_ATTENTION:-ordered} == bf16 ]]; then
                        extra+=(-DGL_BF16_ATTENTION=1)
                    fi
                fi
            fi
            case ${GLIMMER_GRAPH_Q4:-native} in
                native) ;;
                panel2|down|panel2-down|panel2-down-band4)
                    [[ $device == cuda-resident ]] || exit 2
                    if [[ $GLIMMER_GRAPH_Q4 == panel2* ]]; then extra+=(-DGL_FFN_PANEL2=1); fi
                    if [[ $GLIMMER_GRAPH_Q4 == *down* ]]; then extra+=(-DGL_FFN_DOWN=1); fi
                    if [[ $GLIMMER_GRAPH_Q4 == *-band4 ]]; then extra+=(-DGL_Q4_BANDS=4); fi ;;
                packed) extra+=(-DGL_PACKED=1) ;;
                batch64) extra+=(-DGL_BATCH64=1) ;;
                *) exit 2 ;;
            esac
            case ${GLIMMER_CUDA_FFN_DP4A:-0} in
                0) ;;
                1) [[ $device == cuda-resident && $quant == int4 && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
                      ${GLIMMER_CUDA_I8_VECTOR:-0} == 1 && ${GLIMMER_CUDA_FFN_PAIR:-0} == 0 ]] || exit 2
                   extra+=(-DGL_CUDA_FFN_DP4A=1) ;;
                *) printf 'GLIMMER_CUDA_FFN_DP4A must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_FFN_PAIR:-0} in
                0) ;;
                1) [[ $device == cuda-resident && $quant == int4 && ${GLIMMER_ATTENTION:-ordered} == bf16-split &&
                      ${GLIMMER_CUDA_I8_VECTOR:-0} == 1 ]] || exit 2
                   extra+=(-DGL_CUDA_FFN_PAIR=1) ;;
                *) printf 'GLIMMER_CUDA_FFN_PAIR must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_PREFILL_PROJECTIONS:-0} in
                0) ;;
                1) [[ $device == cuda-resident && $quant == int4 && ${GLIMMER_ATTENTION:-ordered} == bf16-split ]] || exit 2
                   extra+=(-DGL_CUDA_PREFILL_PROJECTIONS=1) ;;
                *) printf 'GLIMMER_CUDA_PREFILL_PROJECTIONS must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_FFN_TILE128:-0} in
                0) ;;
                1) [[ ${GLIMMER_CUDA_FFN_STAGES:-0} == 1 ]] || exit 2
                   extra+=(-DGL_CUDA_FFN_TILE128=1) ;;
                *) printf 'GLIMMER_CUDA_FFN_TILE128 must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_FFN_STAGES:-0} in
                0) ;;
                1) [[ $device == cuda-resident && $quant == int4 && ${GLIMMER_ATTENTION:-ordered} == bf16-split ]] || exit 2
                   extra+=(-DGL_CUDA_FFN_STAGES=1) ;;
                *) printf 'GLIMMER_CUDA_FFN_STAGES must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_I8_VECTOR:-0} in
                0) ;;
                1) [[ $device == cuda-resident && $quant == int4 && ${GLIMMER_ATTENTION:-ordered} == bf16-split ]] || exit 2
                   extra+=(-DGL_CUDA_I8_VECTOR=1) ;;
                *) printf 'GLIMMER_CUDA_I8_VECTOR must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_ATTENTION_SPLIT_REDUCTION:-0} in
                0) ;;
                1) [[ ${GLIMMER_CUDA_ATTENTION_IDENTITY_RESCALE:-0} == 1 ]] || exit 2
                   extra+=(-DGL_ATTENTION_SPLIT_REDUCTION=1) ;;
                *) printf 'GLIMMER_CUDA_ATTENTION_SPLIT_REDUCTION must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_ATTENTION_IDENTITY_RESCALE:-0} in
                0) ;;
                1) [[ ${GLIMMER_CUDA_ATTENTION_SCALED:-0} == 1 ]] || exit 2
                   extra+=(-DGL_ATTENTION_IDENTITY_RESCALE=1) ;;
                *) printf 'GLIMMER_CUDA_ATTENTION_IDENTITY_RESCALE must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_ATTENTION_SCALED:-0} in
                0) ;;
                1) [[ $quant == int4 && ${GLIMMER_CUDA_ATTENTION_RINT:-0} == 1 ]] || exit 2
                   extra+=(-DGL_ATTENTION_SCALED=1) ;;
                *) printf 'GLIMMER_CUDA_ATTENTION_SCALED must be 0 or 1\n' >&2; exit 2 ;;
            esac
            case ${GLIMMER_CUDA_ATTENTION_RINT:-0} in
                0) ;;
                1) [[ $device == cuda-resident && ${GLIMMER_ATTENTION:-ordered} == bf16-split ]] || exit 2
                   extra+=(-DGL_ATTENTION_RINT=1) ;;
                *) printf 'GLIMMER_CUDA_ATTENTION_RINT must be 0 or 1\n' >&2; exit 2 ;;
            esac
            "${SALT_BUILD_PYTHON:-python3}" -IB "$model/cuda_leaves.py" "$scratch/glimmer_leaves.cuh" "$quant"
        fi
        "$cuda/bin/nvcc" -std=c++17 -O2 -arch=sm_121 --fmad=false --ftz=false \
            ${extra[@]+"${extra[@]}"} -c "$model/projection_cuda.cu" -o "$scratch/projection_cuda.o"
        link+=("$scratch/projection_cuda.o" -L"$cuda/lib64" -Wl,-rpath,"$cuda/lib64" -lcudart -lstdc++) ;;
    *) printf 'GLIMMER_DEVICE must be cpu, metal, cuda, cuda-graph or cuda-resident\n' >&2; exit 2 ;;
esac
sources=("$model"/{program,layers,rotation,vision}.c
         src/{attn,area_scan,bitmath,sampling,sha256,text_token,text_exec,text_verify,manifest}.c
         src/{mem,kernels,tensorops,simd,gpu_stub}.c)
if [[ $quant == int4 ]]; then sources+=(src/fractional.c); fi
if [[ ${GLIMMER_ATTENTION:-ordered} == bf16-* ]]; then
    sources+=("$model/attention_c99.c")
fi
if [[ ${1:-} == check-state ]]; then
    [[ ${GLIMMER_ATTENTION:-ordered} == bf16-* ]] || exit 2
    "$cc" "${flags[@]}" -DGL_CHECK_STATE=1 "$model/native.c" "${sources[@]}" \
        "${link[@]}" -lm -o "$out/glimmer-state-check"
    exit 0
fi
if [[ ${1:-} == prefill-stages ]]; then
    [[ ${GLIMMER_LONG_CUDA:-0} == 1 ]] || exit 2
    "$cc" "${flags[@]}" -DGL_PREFILL_STAGES=1 "$model/native.c" "${sources[@]}" \
        "${link[@]}" -lm -o "$out/glimmer-prefill-stages"
    exit 0
fi
"$cc" "${flags[@]}" "$model/native.c" "${sources[@]}" "${link[@]}" -lm -o "$out/glimmer-native"
if [[ ${1:-} == test ]]; then
    if [[ ${GLIMMER_DEVICE:-} == metal-graph* ]]; then
        [[ ${link[1]} == "$model/projection_metal.m" ]]
        link[1]="$model/test_graph.m"
    elif [[ $device == cuda-graph || $device == cuda-resident ]]; then
        "$cuda/bin/nvcc" -std=c++17 -O2 -arch=sm_121 --fmad=false --ftz=false \
            "${extra[@]}" -c "$model/test_graph.cu" -o "$scratch/test_graph.o"
        # Linux link[0] is --gc-sections; replace only the CUDA object.
        [[ ${link[1]} == "$scratch/projection_cuda.o" ]]
        link[1]="$scratch/test_graph.o"
    fi
    "$cc" "${flags[@]}" -D_POSIX_C_SOURCE=200809L -Dmain=glimmer_native_main \
        -c "$model/native.c" -o "$scratch/native.o"
    if [[ ${GLIMMER_LONG_CUDA:-0} == 1 ]]; then flags+=(-DGL_IMAGE_TEST=1); fi
    "$cc" "${flags[@]}" "$model/test_layers.c" "$scratch/native.o" "${sources[@]}" \
        "${link[@]}" -lm -o "$scratch/test"
    "$scratch/test"
    GLIMMER_QUANT="$quant" "${SALT_BUILD_PYTHON:-python3}" -B "$model/test_glimmer.py" "${@:2}"
fi
