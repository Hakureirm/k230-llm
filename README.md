# k230-llm

Run a ~0.5B ternary (1.58-bit) LLM entirely on the CPU of a **$10-class RISC-V edge board** — no NPU, no cloud, no 2GB RAM requirement.

**[中文说明 →](README.zh.md)**

For an experimental hybrid CPU/KPU build on K230 Ubuntu with GNNE and MMZ, see the [BitCPM4 KPU backend](kpu/README.md). The CPU instructions below are unchanged.

## What this is

This project runs [**BitCPM4-0.5B**](https://huggingface.co/openbmb/BitCPM-CANN-0.5B-gguf) — a ternary-quantized (weights restricted to `{-1, 0, +1}`, ~1.58 bits/weight) 0.5B language model from OpenBMB/面壁智能 — on a **01Studio CanMV-K230** development board with only **1GB of RAM**, using [**llama.cpp**](https://github.com/ggml-org/llama.cpp) cross-compiled with RISC-V Vector (RVV) extensions.

The K230 (Kendryte/Canaan) SoC ships with a 6 TOPS NPU, but that NPU only runs Canaan's proprietary `nncase` `.kmodel` format and can't run a GGUF ternary model — and LLM inference's dynamic shapes are a poor fit for it anyway. So this project deliberately **avoids the NPU entirely** and runs the whole thing on the SoC's CPU "big core," relying on RVV for matrix-op acceleration instead.

End result: it works. Coherent text generation, served over an OpenAI-compatible HTTP API, reachable from a browser chat UI, on a board that costs less than a nice dinner. It's demo/teaching-grade (single-digit tokens/sec), not a production chatbot.

## Hardware

| | |
|---|---|
| Board | 01Studio CanMV-K230, **1GB LPDDR4** variant (not the 2GB one) |
| SoC | Kendryte/Canaan K230 — dual T-Head **C908** RISC-V cores |
| "Big core" | 1.6GHz, RV64GC + **RVV 1.0** vector extension, FPU/VPU |
| "Little core" | 0.8GHz, RV64GCB, no vector unit |
| NPU/KPU | 6 TOPS INT8 — **not used** by this project |

## Why these choices

- **Why a ternary model, not a normal fp16/int4 0.5B?** A normal 0.5B running Canaan's own `qwen_chat` voice-assistant demo needs a 2GB board. This board has 1GB. Ternary (~1.58-bit) cuts memory roughly 6×, so the ~245MB `TQ2_0` GGUF fits comfortably.
- **Why not the NPU?** The KPU only executes Canaan's own `nncase`-compiled `.kmodel` format — it can't run an arbitrary GGUF model, and an LLM's dynamic sequence-length shapes don't map well onto a fixed-shape NPU pipeline anyway. So this is a **CPU-only** path.
- **Why RVV?** The big core's RISC-V Vector extension (RVV 1.0) accelerates the matrix/vector ops that dominate LLM inference. The little core has no vector unit at all, so inference specifically targets the big core.

## ⚠️ Things that will trip you up

1. **"CANN" in the model name is Huawei Ascend, not Canaan.** `BitCPM-CANN-0.5B-gguf` was trained on Huawei's Ascend platform — the name collision with Canaan (the K230's vendor) is coincidental. GGUF inference is hardware-agnostic, so it still runs fine on the K230; there just isn't a turnkey K230 build published anywhere.
2. **The stock dual-system image runs Linux on the *little* core**, which has no RVV. You need to verify (`/proc/cpuinfo`, look for `v` in the ISA string) which core Linux is actually on after boot, before assuming RVV is available.
3. **The flashed rootfs is ~402MB and minimal** — don't assume `gcc`/`git`/`cmake`/`apt` exist on the board. Plan for cross-compilation as the default path.
4. **RVV doesn't automatically speed up every quantization type.** llama.cpp's RVV kernels are much more mature for `Q4_0`/`Q8_0` than for ternary `TQ2_0`. In practice both use RVV on this SoC, but `Q4_0`'s kernel (repacked 8×8 GEMM/GEMV) is far more optimized than `TQ2_0`'s basic per-row dot product — **`Q4_0` generates ~6.6× faster** than `TQ2_0` here, not because ternary "has no RVV," but because its RVV kernel is simply less optimized.
5. **Realistic performance is low single-digit tokens/sec.** This is a working demo, not a smooth chat experience.

## Results

Benchmarked on this board, single core, big core + RVV:

| Quant | Prompt processing | Generation |
|---|---|---|
| `TQ2_0` (ternary, ~245MB) | 1.92 tok/s | 0.22 tok/s |
| `Q4_0` (requantized from ternary, ~251MB) | 1.75 tok/s | **1.46 tok/s** (~6.6× faster generation) |

**`Q4_0` is the recommended model to actually run** — produced from the ternary weights via `llama-quantize --allow-requantize ... Q4_0`. Both quantization types run through RVV kernels; `Q4_0`'s kernel is simply better optimized on RISC-V today.

## Quick start

Full step-by-step guide (flashing, first boot, cross-compiling, deploying): **[docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)** (Chinese: [docs/DEPLOYMENT.zh.md](docs/DEPLOYMENT.zh.md)).

The short version, once the board is flashed and reachable on your network:

```bash
# 1. Fetch the model
./scripts/fetch-model.sh

# 2. Cross-build llama.cpp for riscv64 + RVV (needs Docker)
./scripts/build-llama-rvv.sh

# 3. Probe the board (RVV present? which core? toolchain?)
scp scripts/verify-board.sh root@<board-ip>:/tmp/
ssh root@<board-ip> 'sh /tmp/verify-board.sh'

# 4. Deploy the binaries + model, then chat
python3 scripts/chat_tui.py http://<board-ip>:8080
# or open http://<board-ip>:8080 in a browser (webui/index.html is served by llama-server)
```

To make the board boot straight into a working chat server (WiFi + `llama-server` autostart), install `board/etc/init.d/S99k230llm` — see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for the WiFi config it expects.

## Repo layout

```
scripts/
  fetch-model.sh       host: download the GGUF from Hugging Face
  flash-sdcard.sh      host: flash the K230 Linux image to an SD/TF card (macOS)
  verify-board.sh      board: probe RVV / core / RAM / toolchain after first boot
  build-llama-rvv.sh   host: cross-build llama.cpp for riscv64+RVV via Docker
  chat_tui.py          host: streaming terminal chat client
  k230_serial.py       host: drive the board's serial console non-interactively
board/etc/init.d/
  S99k230llm           board: boot-time WiFi connect + llama-server autostart
webui/
  index.html           browser chat UI, served by llama-server
docs/
  DEPLOYMENT.md / .zh.md   full step-by-step deployment guide
```

Not included in this repo (fetch/build them yourself — see Quick start): the K230 Linux image, the GGUF model weights, and the `llama.cpp` source tree (a plain upstream clone, not modified).

## Background reading

The model is introduced in this article (Chinese): [把大模型，压缩到 200MB 内存：面壁智能的新模型，手表也够跑](https://mp.weixin.qq.com/s/A6QwO_9d2LpMD_si9KlNQg) — a good primer on what ternary/1.58-bit quantization actually is and how BitCPM4 compares to full-precision MiniCPM4 across model sizes.

## License

[MIT](LICENSE). `llama.cpp` (MIT) and the BitCPM4 model weights (check the [model card](https://huggingface.co/openbmb/BitCPM-CANN-0.5B-gguf) for its license) are separate upstream projects, not vendored here.
