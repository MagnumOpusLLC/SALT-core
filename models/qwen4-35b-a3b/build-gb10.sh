#!/usr/bin/env bash
# GB10 B192, CTX2048, serial decode. Build against this checkout, not a Git replay.
set -euo pipefail
if [[ $# != 3 || ( $2 != source && $2 != live ) ]]; then
    printf 'usage: bash %s {x1-full-2048|x1-partial-2048} {source|live} NEW_DIR\n' "$0" >&2
    exit 2
fi
case $1 in
    x1-full-2048) profile=full; width=1; flags=() ;;
    # The original selected-seat layout reserves eight rows but drafts none.
    x1-partial-2048) profile=partial; width=8; flags=(-DQ4_DECODE_LAYER_SEATS=256) ;;
    *) printf 'Unsupported GB10 profile: %s\n' "$1" >&2; exit 2 ;;
esac
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
if [[ $2 == live && ( $(uname -sm) != 'Linux aarch64' || ! -x $nvcc ) ]]; then
    printf 'GB10 builds require Linux aarch64 and NVCC\n' >&2; exit 2
fi
mkdir -- "$3"
out=$(cd "$3" && pwd -P)
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
model=models/qwen4-35b-a3b
# Co-locate the selected headers and sources. Quoted includes in shared
# model code must resolve to this profile's descriptor layout, not CPU's.
work=$out/model
mkdir "$work"
cp "$model"/*.h "$model"/{trunk,embedding,ple,hyper,router_topk,state_plan,manifest_binding}.c "$work/"
cp "$model"/gb10/common/*.c "$work/"
cp "$model"/gb10/"$profile"/*.{c,h,cu} "$work/"
if [[ $2 == source ]]; then exit 0; fi
"$nvcc" -DQ4_SPEC_WIDTH="$width" -Iinclude -Isrc -I"$work" -O3 -arch=sm_121 \
    --fmad=false --ftz=false -c "$work/device.cu" -o "$out/kernel.o"
"${CC:-cc}" -std=c99 -D_POSIX_C_SOURCE=200809L -O2 -Wall -Wextra -Werror -pedantic \
    -ffp-contract=off -ffunction-sections -fdata-sections -pthread -Iinclude -Isrc -I"$work" \
    -DSALT_MANIFEST_EXPERT_CAPACITY=10240u -DQ4_SPEC_WIDTH="$width" -DQ4_WITNESS=0 \
    -DQ4_SELECTED_FIRST=1 -DQ4_SELECTED_SHARED=1 ${flags[@]+"${flags[@]}"} \
    "$work"/{native,program,bin,trunk,embedding,ple,hyper,router_topk,state_plan,resource_plan}.c \
    "$work"/{memory_plan,rotation_plan,prefill_rotation,decode_residency,manifest_binding}.c \
    src/{attn,area_scan,bitmath,sampling,sha256,text_token,text_exec,text_verify,manifest}.c \
    src/{mem,tokenizer,kernels,tensorops,simd,gpu_stub}.c -Wl,--gc-sections \
    "$out/kernel.o" -L/usr/local/cuda/lib64 -Wl,-rpath,/usr/local/cuda/lib64 -lcudart -lstdc++ \
    -lm -o "$out/qwen4-native"
