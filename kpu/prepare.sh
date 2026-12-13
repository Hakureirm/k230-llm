#!/bin/sh
# Host-side packaging. Use a clean, pinned llama.cpp source directory.
set -eu
if [ "$#" != 4 ]; then
    echo "usage: $0 LLAMA_SOURCE NNCASE_SOURCE MODEL.gguf OUTPUT_DIR" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
llama=$1
native=$2/src/Native
model=$3
out=$4
mkdir "$out"
out=$(cd "$out" && pwd)
patch -d "$llama" -p1 <"$here/ggml.patch"
patch -d "$llama" -p1 <"$here/simd.patch"
cp "$here/attention.inc" "$here/kpu_hook.inc" "$llama/ggml/src/ggml-cpu/"
asm=$native/src/k230_asm
"${CXX:-c++}" -std=c++20 -O2 "$asm/assembler.cpp" "$asm/k230_as.cpp" -o "$out/k230-as"
PATH="$out:$PATH" python3 "$here/programs.py" "$out/programs"
rm "$out/k230-as"
python3 "$here/pack.py" "$model" "$out/weights.bin"
mkdir -p "$out/nncase/runtime/k230"
cp "$native/include/nncase/runtime/k230/gnne.h" "$out/nncase/runtime/k230/"
cp "$native/src/runtime/k230/gnne.c" "$out/"
cp "$2/LICENSE" "$out/LICENSE.nncase"
cp "$here/runtime.c" "$here/build-runtime.sh" "$here/k230-gnne.service" "$out/"
