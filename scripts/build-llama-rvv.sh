#!/bin/sh
# Build llama.cpp for K230 (01Studio, riscv64 RV64GCV + RVV 1.0) and deploy.
# VERIFIED WORKING 2026-05-26 on Apple-Silicon Mac + OrbStack (Docker).
#
# Why each choice (learned the hard way — see docs/agent/deployment-plan.md):
#  * GCC 14 REQUIRED. GCC 13 lacks newer RVV intrinsics used by ggml's
#    ggml-cpu/arch/riscv/repack.cpp (__riscv_vfncvt_*_rm, vint64m2x4_t,
#    __riscv_vsseg4e64_*). debian:trixie ships gcc-riscv64-linux-gnu 14.2 → works.
#  * BUILD_SHARED_LIBS=OFF + -static → one self-contained static binary, immune to
#    the board's older glibc (Xuantie GCC 10.4). Without OFF, -static fails
#    ("attempted static link of dynamic object libllama.so").
#  * march = rv64gcv ONLY. K230 C908 isa = rv64imafdcv_..._zba_zbb_zbs, i.e. NO
#    zfh / zvfh / zicbop → disable them or the binary SIGILLs. zihintpause is a safe hint.
#  * Build llama-bench + llama-simple, NOT llama-cli: in this llama.cpp, tools/cli is
#    only added when LLAMA_BUILD_SERVER=ON, which also pulls tools/ui that needs a host
#    C++ compiler under cross-compile. Not worth it just for a CLI.
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/out"
[ -d "$ROOT/llama.cpp" ] || git clone --depth=1 https://github.com/ggml-org/llama.cpp "$ROOT/llama.cpp"

docker run --rm --platform linux/arm64 \
  -v "$ROOT/llama.cpp:/src" -v "$ROOT/out:/out" debian:trixie bash -c '
set -e; export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq gcc-riscv64-linux-gnu g++-riscv64-linux-gnu cmake ninja-build file >/dev/null
riscv64-linux-gnu-gcc --version | head -1
cd /src; rm -rf build-rv
cmake -B build-rv -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=OFF \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=riscv64 \
  -DCMAKE_C_COMPILER=riscv64-linux-gnu-gcc -DCMAKE_CXX_COMPILER=riscv64-linux-gnu-g++ \
  -DGGML_NATIVE=OFF -DGGML_RVV=ON \
  -DGGML_RV_ZFH=OFF -DGGML_RV_ZVFH=OFF -DGGML_RV_ZICBOP=OFF -DGGML_XTHEADVECTOR=OFF \
  -DGGML_OPENMP=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DCMAKE_EXE_LINKER_FLAGS="-static"
cmake --build build-rv -j"$(nproc)" --target llama-bench llama-simple
cp build-rv/bin/llama-bench build-rv/bin/llama-simple /out/
file /out/llama-bench
'
echo
echo "Built: $ROOT/out/{llama-bench,llama-simple} (riscv64, static)."
echo "Deploy over LAN (board + Mac on same network):"
echo "  (Mac)   python3 -m http.server 8000 --directory $ROOT --bind 0.0.0.0"
echo "  (board) cd /root && wget -qO llama-bench  http://<mac-ip>:8000/out/llama-bench  && chmod +x llama-bench"
echo "          cd /root && wget -qO llama-simple http://<mac-ip>:8000/out/llama-simple && chmod +x llama-simple"
echo "          wget -qO bitcpm4-0.5b-tq2_0.gguf http://<mac-ip>:8000/models/bitcpm4-0.5b-tq2_0.gguf"
echo "Run:"
echo "  (board) ./llama-bench  -m bitcpm4-0.5b-tq2_0.gguf -p 32 -n 16 -r 1 -t 1"
echo "  (board) ./llama-simple -m bitcpm4-0.5b-tq2_0.gguf -n 64 \"The RISC-V instruction set is\""
echo
echo "RECOMMENDED: Q4_0 is ~6.6x faster generation on K230 (tg 0.22 -> 1.46 t/s)."
echo "  (Both TQ2_0 and Q4_0 use RVV on K230; Q4_0's kernels are far more optimized:"
echo "   repack 8x8 GEMM/GEMV + light q8_0 activations vs tq2_0's basic dot + heavy q8_K.) Make it via:"
echo "  (native arm64 in a debian:trixie container, build llama-quantize, then:)"
echo "  llama-quantize --allow-requantize bitcpm4-0.5b-tq2_0.gguf bitcpm4-0.5b-q4_0.gguf Q4_0"
