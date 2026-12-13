# Experimental BitCPM4 KPU backend

This optional build targets **K230 Linux, Ubuntu 24.04, C908 RVV, 1 GiB RAM**. It needs
the vendor GNNE and MMZ drivers, 512 MiB CMA on the tested image, systemd, GCC 13,
Python 3.12 development libraries and the K230 nncaseruntime extension. The CPU
build and the repository's SysV init script remain independent.

Use the supplied service on a trusted, single-user board. It opens
`/dev/k230-gnne` and `/dev/mmz`, maps the hardware, then drops to the unprivileged
`k230llm` account before serving. The mappings remain live. Stop other KPU
clients first. Keep the program directory, model, WebUI and all libraries
root-owned and read-only to the service user. Keep the unauthenticated API
on loopback. Use one model, one thread, one slot and the supplied context
size. Do not load adapters or change models with this build.

## How it works

* `pack.py` checks the exact GGUF digest before using model-specific offsets.
  It writes INT4 K/V and FFN, INT6 Q/O and an INT6 vocabulary head in DMA
  order. This is lossy. The original GGUF stays intact for llama.cpp.
* `programs.py` assembles twelve prefill kernels and five single-token kernels.
  Decode shares inputs across Q/K/V and Up/Gate. Down submits four input groups
  together and accumulates their independently scaled results on the CPU.
* `runtime.c` keeps weights and programs in MMZ. At startup it compares
  the decode and prefill paths for 169 projections with a deterministic
  activation and tests one tile per prefill format at 9, 17, 33 and 65 rows.
  A mismatch stops startup. These checks measure kernel consistency only.
* `attention.inc` uses 32-position blocks, online softmax and grouped KV
  reuse for the supported FP16 cache layout. Other shapes use GGML attention.

## Build on the host

Use fresh source directories. The patch targets the two revisions below.
`prepare.sh` modifies the llama.cpp checkout and creates a new output directory.
It needs C++20, patch, Python 3 and NumPy (tested with 2.5.5). Use a native
host build of llama-quantize for the conversion. The input TQ2_0 file from
`scripts/fetch-model.sh` has SHA-256
`44cb4e0db8374d4247bba391b3d3b7c0b3ee815c36cf2e20d0d1a3570677bd95`.

```sh
git clone https://github.com/ggml-org/llama.cpp llama-kpu
git -C llama-kpu checkout 6790357d4f99d81e3ead72b4e7f64e33467d6066
git clone https://github.com/el3tty/nncase nncase-kpu
git -C nncase-kpu checkout 8a587d666bea6616dbcaa234f6c0a2ba622abaa0
sh scripts/fetch-model.sh
cmake -S llama-kpu -B host-tools -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build host-tools --target llama-quantize -j4
host-tools/bin/llama-quantize --allow-requantize models/bitcpm4-0.5b-tq2_0.gguf models/bitcpm4-0.5b-q4_0.gguf Q4_0
mkdir -p out
sh kpu/prepare.sh llama-kpu nncase-kpu models/bitcpm4-0.5b-q4_0.gguf out/gnne
```

Use a Linux riscv64 cross toolchain with a glibc sysroot matching the board.
Set `TOOLCHAIN` to its CMake toolchain file. Tested with Clang, LLD, RV64GCV
and LP64D. The server must be able to load the board's shared libraries.
The volatile table lookup in `simd.patch` keeps the FP16 conversion on
the tested C908 path.

```sh
cmake -S llama-kpu -B out/rv -DCMAKE_TOOLCHAIN_FILE="$TOOLCHAIN" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS_RELEASE="-O2 -DNDEBUG" \
  -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF -DGGML_RVV=ON \
  -DGGML_RV_ZFH=OFF -DGGML_RV_ZVFH=OFF -DGGML_RV_ZICBOP=OFF \
  -DGGML_XTHEADVECTOR=OFF -DGGML_OPENMP=OFF -DGGML_METAL=OFF \
  -DGGML_ACCELERATE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_WEBUI=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON
cmake --build out/rv --target llama-server -j4
cp out/rv/bin/llama-server out/gnne/
```

## Board setup

Copy `out/gnne`, the Q4_0 model and this repository's `webui` directory
to `/opt/k230-llm/` on the board. Use a clean directory. As root, check
the hashes and compile the runtime against the board's installed extension.
Adjust the extension path for your installation. Its exported MMZ symbols
are required even though the inference loop runs in C.

```sh
set -eu
cd /opt/k230-llm/gnne
id k230llm >/dev/null 2>&1 || useradd --system --no-create-home --shell /usr/sbin/nologin k230llm
printf '%s\n' \
 '0efdb51e6259f773b4570555ce5b590afcd2f1a91c8f192093646cc57750a887  ../bitcpm4-0.5b-q4_0.gguf' \
 'a65d386110c7eb2a57f165b99f18117b5e68b0c5d7afea4b1799970a98bc56f4  weights.bin' | sha256sum -c -
export NNCASE_SO=/usr/local/lib/python3.12/dist-packages/nncaseruntime/_nncaseruntime_k230.cpython-312-riscv64-linux-gnu.so
sh build-runtime.sh
chmod 755 llama-server
sha256sum ../bitcpm4-0.5b-q4_0.gguf weights.bin programs/*.bin native.so llama-server >manifest.sha256
chmod -R go-w .
install -m644 k230-gnne.service /etc/systemd/system/
systemctl daemon-reload
systemctl start k230-gnne
journalctl -u k230-gnne -n 30
```

Check for `GNNE verified all 169 projections` and wait for `/health` to return
OK. The first startup includes file verification and MMZ allocation. The
service conflicts with `k230-llm.service`. Stop it with
`systemctl stop k230-gnne` before resuming CPU inference.

GNNE can clamp an overflowing dot product to ±65504. A projection error
(including a possible clamp) makes GGML recompute the operation on CPU
and skip GNNE until restart. Earlier tokens and KV state are retained.
The service retries failed starts and crashes up to three starts per
120 seconds. Account, library-load and privilege-drop errors (91, 92, 94)
require manual intervention.

## Smoke test

Forward port 18080 on the host to port 8080 on the board, e.g.
`adb forward tcp:18080 tcp:8080`. Run `python3 kpu/bench.py` on the host.
The script runs four greedy 24-token requests and two 64-token requests
with prompt reuse disabled. It reports prompt and generation times separately.
Aggregate decode rate is the sum of generated token counts minus one per
request, divided by total generation seconds. Forced lengths ignore EOS
and can produce repetitions. These timings do not measure language quality.
