#!/usr/bin/env bash
# CPU by default. Optional Metal uses the runtime compiler on Apple Silicon.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model=models/qwen4-35b-a3b
out=${QWEN4_BIN_DIR:-../bin}
mkdir -p "$out"
# Width includes the known target input. Keep the ordinary build as oracle.
width=${QWEN4_SPEC_WIDTH:-1}
policy=${QWEN4_BANK_POLICY:-joined}
case $policy in
    whole-prompt)
        [[ $width == 1 && ${QWEN4_BUILD_ASSISTANTS:-0} == 0 &&
           ${QWEN4_PREFILL_B:-512} == 512 ]] || {
            printf 'whole-prompt requires X1, B512 and assistants off\n' >&2; exit 2
        }
        QWEN4_PREFILL_B=512
        flags=(-DQ4_WHOLE_PROMPT=1 -DQ4_OVERLAP_SHARED=1 -DQ4_SELECTED_SHARED=1
               -DQ4_DECODE_LAYER_SEATS=12u) ;;
    joined) flags=() ;;
    adaptive-joined) flags=(-DQ4_ADAPTIVE_FIRST=1) ;;
    adaptive) flags=(-DQ4_ADAPTIVE_FIRST=1 -DQ4_SELECTED_SHARED=1 -DQ4_OVERLAP_SHARED=1) ;;
    inputs) flags=(-DQ4_SPLIT_INPUTS=1) ;;
    overlap) flags=(-DQ4_OVERLAP_SHARED=1) ;;
    selected) flags=(-DQ4_SELECTED_FIRST=1) ;;
    selected-overlap) flags=(-DQ4_SELECTED_FIRST=1 -DQ4_SELECTED_SHARED=1) ;;
    *) printf 'Unknown QWEN4_BANK_POLICY: %s\n' "$policy" >&2; exit 2 ;;
esac
case $width in 1|2|4) ;; *) printf 'QWEN4_SPEC_WIDTH must be 1, 2 or 4\n' >&2; exit 2 ;; esac
case ${QWEN4_CONTEXT-2048} in
    2048|2176|2560|4608|5120|9216|12132|12146|17408) flags+=(-DQ4_CONTEXT_LIMIT="${QWEN4_CONTEXT-2048}") ;;
    *) printf 'Unsupported QWEN4_CONTEXT geometry\n' >&2; exit 2 ;;
esac
# Keep the same startup-charged book for all long-context siblings.
if (( ${QWEN4_CONTEXT-2048} > 2048 )); then
    flags+=(-DSALT_MANIFEST_RECORD_CAPACITY=4194304u)
fi
case ${QWEN4_PREFILL_B-192} in
    192) ;;
    512) [[ $policy == whole-prompt || ( ${QWEN4_METAL:-0} == 1 && $policy == adaptive &&
            ${QWEN4_BUILD_ASSISTANTS:-0} == 1 && $width == 1 ) ]] || {
            printf 'B512 requires whole-prompt or the adaptive Metal X1 bundle\n' >&2; exit 2
         }
         flags+=(-DQ4_WIDE_PREFILL=1) ;;
    *) printf 'QWEN4_PREFILL_B must be 192 or 512\n' >&2; exit 2 ;;
esac
case $(uname -s) in
    Darwin) cc=${CC:-/opt/homebrew/opt/llvm/bin/clang}; link=(-Wl,-dead_strip) ;;
    Linux) cc=${CC:-cc}; link=(-Wl,--gc-sections)
       # Select POSIX.1-2008 before the first libc header in every translation unit.
       flags+=(-D_POSIX_C_SOURCE=200809L) ;;
    *) exit 2 ;;
esac
case ${QWEN4_METAL:-0} in
    0) ;;
    1|prefill) [[ $(uname -sm) == 'Darwin arm64' ]] || exit 2
       flags+=(-DQ4_METAL=1)
       if [[ $QWEN4_METAL == prefill ]]; then flags+=(-DQ4_CPU_DECODE=1); fi
       link+=("$model/projection_metal.m" -framework Metal -framework Foundation) ;;
    *) printf 'QWEN4_METAL must be 0, prefill or 1\n' >&2; exit 2 ;;
esac
# The normal runner never needs assistant weights. Optional siblings share
# this target build, each with just one trained proposal implementation.
build_runner() {
    local name=$1 width=$2
    shift 2
"$cc" -std=c99 -O2 -Wall -Wextra -Werror -pedantic -ffp-contract=off \
    -ffunction-sections -fdata-sections -pthread -Iinclude -Isrc -I"$model" \
    -DSALT_MANIFEST_EXPERT_CAPACITY=10240u -DQ4_SPEC_WIDTH="$width" "$@" ${flags[@]+"${flags[@]}"} \
    "$model"/{native,program,projection,attention,attention_norm,delta,moe}.c \
    "$model"/{bin,trunk,embedding,ple,hyper,router_topk,state_plan,resource_plan}.c \
    "$model"/{memory_plan,rotation_plan,prefill_rotation,decode_residency,manifest_binding}.c \
    src/{attn,area_scan,bitmath,sampling,sha256,text_token,text_exec,text_verify,manifest}.c \
    src/{mem,tokenizer,kernels,tensorops,simd,gpu_stub}.c \
    "${link[@]}" -lm -o "$out/$name"
}
case ${QWEN4_BUILD_ASSISTANTS:-0} in
    0) build_runner qwen4-native "$width" ;;
    1) [[ ${QWEN4_METAL:-0} != prefill && $width == 1 ]] || {
           printf 'Assistants require CPU or mixed Metal and default width\n' >&2
           exit 2
       }
       build_runner qwen4-native 1 -DQ4_ASSISTANT_BUILD=1 -DQ4_DECODE_LAYER_SEATS=25u
       build_runner qwen4-native-mtp 2 -DQ4_ASSISTANT_BUILD=1 -DQ4_MTP=1 -DQ4_DECODE_LAYER_SEATS=25u
       build_runner qwen4-native-dflash 8 -DQ4_ASSISTANT_BUILD=1 -DQ4_DFLASH=1 ;;
    *) printf 'QWEN4_BUILD_ASSISTANTS must be 0 or 1\n' >&2; exit 2 ;;
esac
