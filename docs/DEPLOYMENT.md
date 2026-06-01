# Deployment guide

Step-by-step, with concrete commands. `$` = on your host machine (Mac), `#` = on the K230 board.

## 0. Flash the Linux image

Grab the 01Studio K230 Linux image (`CanMV-K230_01studio_linux_v0.6.4_nncase_v2.9.0.img.gz` or newer — generic Canaan images reportedly have a partition-table mismatch on 01Studio boards, so stick to the 01Studio-specific one).

```bash
$ diskutil list external            # find your card, e.g. /dev/disk4
$ sudo ./scripts/flash-sdcard.sh /dev/disk4
```

Or manually:
```bash
$ diskutil unmountDisk /dev/disk4
$ gzip -dc CanMV-K230_01studio_linux_v0.6.4_nncase_v2.9.0.img.gz | sudo dd of=/dev/rdisk4 bs=1m
$ sync && diskutil eject /dev/disk4
```

Expect a ~400MB write to take 1–3 minutes; don't remove the card mid-write. Afterwards `diskutil list external` should show a new partition table (boot + rootfs) instead of a single FAT32.

## 1. First boot — get a shell, characterize the board

Insert the card, power on. Connect via USB-serial console (typically 115200 8N1) or SSH if the image already has network access.

Copy over and run the probe script:
```bash
$ scp scripts/verify-board.sh root@<board-ip>:/tmp/
# sh /tmp/verify-board.sh 2>&1 | tee /tmp/board-info.txt
```

From the output, check:
- `/proc/cpuinfo` ISA string — is there a `v` (RVV present)? Which core(s)?
- Core count / frequency — is Linux actually on the 1.6GHz big core?
- `free -m` — need roughly 300MB+ free for a 245MB model plus runtime overhead.
- Native toolchain (`gcc`, `make`, `cmake`, `git`) and package manager (`apt`/`opkg`) present?
- `uname -m` and libc flavor (glibc vs musl) — determines whether a cross-built binary will run.

**Decision:**

| Finding | Path |
|---|---|
| RVV on the ~1.6GHz core **and** a toolchain on the board | Native build (§2A) |
| RVV present, **no** toolchain | Cross-build on host, `scp` the binary (§2B) |
| No RVV / Linux stuck on the little core | See "If RVV isn't available" below |

## 2A. Native build on the board

```bash
# git clone --depth=1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_RVV=ON \
        -DCMAKE_C_FLAGS="-march=rv64gcv -O3" -DCMAKE_CXX_FLAGS="-march=rv64gcv -O3" -DLLAMA_CURL=OFF
# cmake --build build -j$(nproc) --target llama-cli llama-bench
```

If RAM is too tight to compile, use `-j1`, add zram/swap, or fall back to 2B.

## 2B. Cross-compile (host → riscv64)

`scripts/build-llama-rvv.sh` does this end-to-end via Docker (needs Docker/OrbStack on the host, works on Apple Silicon). Key details it encodes, learned the hard way:

- **GCC 14 is required.** GCC 13 lacks RVV intrinsics that ggml's `ggml-cpu/arch/riscv/repack.cpp` needs (`__riscv_vfncvt_*_rm`, `vint64m2x4_t`, `__riscv_vsseg4e64_*`). `debian:trixie` ships `gcc-riscv64-linux-gnu` 14.2, which works.
- **`-DBUILD_SHARED_LIBS=OFF` + `-static`** produces one self-contained static binary, immune to the board's older glibc. Without `OFF`, `-static` fails with "attempted static link of dynamic object libllama.so".
- **`-march=rv64gcv` only.** The K230 C908's actual ISA is `rv64imafdcv_..._zba_zbb_zbs` — it has **no** `zfh`/`zvfh`/`zicbop`. Enabling those extensions makes the resulting binary `SIGILL` on the board.
- **Build `llama-bench` + `llama-simple`, not `llama-cli`.** In upstream llama.cpp, `tools/cli` is only pulled in when `LLAMA_BUILD_SERVER=ON`, which also drags in `tools/ui` (needs a host C++ compiler under cross-compile). Not worth it just for a CLI binary.

```bash
$ ./scripts/build-llama-rvv.sh
```

Match the board's libc (glibc vs musl) so the cross-built binary actually runs, then:
```bash
$ scp out/llama-bench out/llama-simple root@<board-ip>:/root/
```

## 3. Deploy the model, run, benchmark

```bash
$ scp models/bitcpm4-0.5b-tq2_0.gguf root@<board-ip>:/root/
# taskset -c <big-core-id> ./llama-simple -m bitcpm4-0.5b-tq2_0.gguf -t 1 -c 1024 -n 128 -no-cnv \
       -p "Explain RISC-V in one sentence."
# taskset -c <big-core-id> ./llama-bench -m bitcpm4-0.5b-tq2_0.gguf -t 1   # tok/s
```

Compare an RVV build against a scalar build if you want to measure the actual ternary speedup (it may be smaller than you'd expect — see the caveats in the main README).

Tuning knobs: `-t` (threads — try 1 vs 2), `-c` (context — smaller uses less RAM), `-n` (output length).

**Recommended:** requantize to `Q4_0` for ~6.6× faster generation (see main README for why):
```bash
llama-quantize --allow-requantize bitcpm4-0.5b-tq2_0.gguf bitcpm4-0.5b-q4_0.gguf Q4_0
```

## 4. Auto-start on boot (WiFi + server)

Install `board/etc/init.d/S99k230llm` on the board (Buildroot runs `/etc/init.d/S*` with `start` at boot). It expects:

- `/etc/wpa_supplicant.conf` already configured for your WiFi network. Generate one with:
  ```bash
  wpa_passphrase "your-wifi-ssid" "your-wifi-password" > /etc/wpa_supplicant.conf
  ```
- The model at `/root/bitcpm4-0.5b-q4_0.gguf` and `llama-server` at `/root/llama-server`.

On boot it brings up `wlan0`, waits for a WiFi association, obtains a DHCP lease, then starts `llama-server` on port 8080 serving `webui/index.html`. Find the board's IP afterwards via your router's client list, `ip -4 addr show wlan0` over serial, or the `[k230llm] IP: ...` line printed on the serial console at boot.

Manual control on the board:
```bash
/etc/init.d/S99k230llm restart   # restart WiFi + service
/etc/init.d/S99k230llm stop
tail -f /root/server.log
```

## 5. Chat

- **Browser**: `http://<board-ip>:8080`
- **Terminal**: `python3 scripts/chat_tui.py http://<board-ip>:8080`

## If RVV isn't available

If Linux ends up on the little core (no RVV) on your particular image/board revision:
- Build the K230 Linux SDK from source with the `k230_canmv_01studio_defconfig` to get Linux running on the big core, or
- Run a scalar build on whichever core Linux has (much slower) just to confirm the model works end-to-end, then revisit, or
- Reassess — a 2GB board opens up larger non-ternary models, at the cost of losing the "runs on the cheapest board" property.

## Quality / scaling notes

BitCPM4-0.5B ternary retains ~90.1% of full-precision MiniCPM4-0.5B's quality (the largest drop across the BitCPM4 family — larger sizes retain more). If you have more RAM to spare, the 1B ternary variant (`openbmb/BitCPM-CANN-1B-gguf`, `TQ2_0` ≈ 0.5GB) is meaningfully better quality; it's tight but plausible on a 1GB board with a small context window.
