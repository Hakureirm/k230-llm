# 部署指南

分步操作,附具体命令。`$` = 在主机(Mac)上执行,`#` = 在 K230 板子上执行。

## 0. 烧录 Linux 镜像

获取 01Studio 的 K230 Linux 镜像(`CanMV-K230_01studio_linux_v0.6.4_nncase_v2.9.0.img.gz` 或更新版本——据反馈,通用嘉楠镜像在 01Studio 板子上分区表对不上,所以务必用 01Studio 专用的这个)。

```bash
$ diskutil list external            # 找到你的卡,比如 /dev/disk4
$ sudo ./scripts/flash-sdcard.sh /dev/disk4
```

或者手动烧录:
```bash
$ diskutil unmountDisk /dev/disk4
$ gzip -dc CanMV-K230_01studio_linux_v0.6.4_nncase_v2.9.0.img.gz | sudo dd of=/dev/rdisk4 bs=1m
$ sync && diskutil eject /dev/disk4
```

约 400MB 的写入一般需要 1-3 分钟,中途不要拔卡。完成后 `diskutil list external` 应该会看到新的分区表(boot + rootfs),而不是原来单一的 FAT32。

## 1. 首次开机 —— 拿到命令行、摸清板子情况

插回卡,上电。通过 USB 串口(一般 115200 8N1)或 SSH(如果镜像已能联网)连接。

把探测脚本拷过去跑:
```bash
$ scp scripts/verify-board.sh root@<板子IP>:/tmp/
# sh /tmp/verify-board.sh 2>&1 | tee /tmp/board-info.txt
```

重点检查输出里的:
- `/proc/cpuinfo` 的 ISA 字符串里有没有 `v`(即 RVV)?在哪个/哪些核上?
- 核心数量/频率——Linux 是不是真的跑在 1.6GHz 的大核上?
- `free -m`——模型 245MB 加运行时开销,大致需要留 300MB 以上的空闲内存。
- 板子上有没有原生工具链(`gcc`、`make`、`cmake`、`git`)、有没有包管理器(`apt`/`opkg`)?
- `uname -m` 和 libc 类型(glibc 还是 musl)——决定交叉编译出的二进制能不能跑起来。

**决策:**

| 探测结果 | 走向 |
|---|---|
| 约 1.6GHz 的核上有 RVV **且** 板子自带工具链 | 板上原生编译(§2A) |
| 有 RVV,但**没有**工具链 | 主机交叉编译,再 `scp` 过去(§2B) |
| 没有 RVV / Linux 卡在小核上 | 见下方"如果没有 RVV" |

## 2A. 在板子上原生编译

```bash
# git clone --depth=1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
# cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_RVV=ON \
        -DCMAKE_C_FLAGS="-march=rv64gcv -O3" -DCMAKE_CXX_FLAGS="-march=rv64gcv -O3" -DLLAMA_CURL=OFF
# cmake --build build -j$(nproc) --target llama-cli llama-bench
```

内存不够编译的话,用 `-j1`,或者加 zram/swap,或者改走 2B。

## 2B. 交叉编译(主机 → riscv64)

`scripts/build-llama-rvv.sh` 通过 Docker 端到端完成这一步(主机需要 Docker/OrbStack,苹果芯片 Mac 上可用)。里面编码了几个踩坑得出的关键细节:

- **必须用 GCC 14。** GCC 13 缺少 ggml 的 `ggml-cpu/arch/riscv/repack.cpp` 需要的一些 RVV intrinsics(`__riscv_vfncvt_*_rm`、`vint64m2x4_t`、`__riscv_vsseg4e64_*`)。`debian:trixie` 自带的 `gcc-riscv64-linux-gnu` 是 14.2,可以用。
- **`-DBUILD_SHARED_LIBS=OFF` + `-static`** 生成一个自包含的静态二进制,不受板子上老版本 glibc 影响。不加 `OFF` 的话,`-static` 会报错"attempted static link of dynamic object libllama.so"。
- **只用 `-march=rv64gcv`。** K230 的 C908 实际 ISA 是 `rv64imafdcv_..._zba_zbb_zbs`——**没有** `zfh`/`zvfh`/`zicbop`。开了这些扩展编出来的二进制在板子上会直接 `SIGILL`。
- **编 `llama-bench` + `llama-simple`,不编 `llama-cli`。** 在上游 llama.cpp 里,`tools/cli` 只有在 `LLAMA_BUILD_SERVER=ON` 时才会被拉进来,而这又会带上需要主机 C++ 编译器的 `tools/ui`(交叉编译下很麻烦)。就为了一个 CLI 二进制不值得。

```bash
$ ./scripts/build-llama-rvv.sh
```

注意匹配板子的 libc(glibc/musl),不然交叉编译出的二进制跑不起来,然后:
```bash
$ scp out/llama-bench out/llama-simple root@<板子IP>:/root/
```

## 3. 部署模型、运行、测速

```bash
$ scp models/bitcpm4-0.5b-tq2_0.gguf root@<板子IP>:/root/
# taskset -c <大核编号> ./llama-simple -m bitcpm4-0.5b-tq2_0.gguf -t 1 -c 1024 -n 128 -no-cnv \
       -p "用一句话介绍 RISC-V。"
# taskset -c <大核编号> ./llama-bench -m bitcpm4-0.5b-tq2_0.gguf -t 1   # 测 tok/s
```

如果想实测三值到底加速多少(可能比预期的小,详见主 README 的说明),可以对比一下带 RVV 编译和标量编译的版本。

可调参数:`-t`(线程数——试试 1 和 2)、`-c`(上下文长度——越小越省内存)、`-n`(输出长度)。

**推荐**:重量化成 `Q4_0` 能获得约 6.6 倍的生成速度(原因见主 README):
```bash
llama-quantize --allow-requantize bitcpm4-0.5b-tq2_0.gguf bitcpm4-0.5b-q4_0.gguf Q4_0
```

## 4. 开机自启(WiFi + 服务)

把 `board/etc/init.d/S99k230llm` 装到板子上(Buildroot 开机时会对 `/etc/init.d/S*` 执行 `start`)。它需要:

- 提前配置好 `/etc/wpa_supplicant.conf`。可以这样生成:
  ```bash
  wpa_passphrase "你的WiFi名" "你的WiFi密码" > /etc/wpa_supplicant.conf
  ```
- 模型放在 `/root/bitcpm4-0.5b-q4_0.gguf`,`llama-server` 放在 `/root/llama-server`。

开机后它会拉起 `wlan0`、等待 WiFi 关联、走 DHCP 拿 IP,然后在 8080 端口启动 `llama-server`,顺带提供 `webui/index.html`。找板子 IP 的方式:路由器后台的客户端列表、串口执行 `ip -4 addr show wlan0`,或者开机时串口会打印一行 `[k230llm] IP: ...`。

板子上手动控制:
```bash
/etc/init.d/S99k230llm restart   # 重启 WiFi + 服务
/etc/init.d/S99k230llm stop
tail -f /root/server.log
```

## 5. 开始聊天

- **浏览器**:`http://<板子IP>:8080`
- **终端**:`python3 scripts/chat_tui.py http://<板子IP>:8080`

## 如果没有 RVV

如果你手上这块板子/这个镜像版本 Linux 最终跑在了没有 RVV 的小核上:
- 用 `k230_canmv_01studio_defconfig` 从源码编译 K230 Linux SDK,把 Linux 配置到大核上;或者
- 先在现有核心上跑标量版(会慢很多)确认模型能端到端跑通,再回头优化;或者
- 重新评估——2GB 内存的板子能跑更大的非三值模型,代价是失去"能在最便宜的板子上跑"这个特性。

## 质量与扩展

BitCPM4-0.5B 三值版保留了全精度 MiniCPM4-0.5B 约 90.1% 的能力(是整个 BitCPM4 系列里掉点最多的档位——尺寸越大保留率越高)。如果内存更宽裕,1B 三值版(`openbmb/BitCPM-CANN-1B-gguf`,`TQ2_0` 约 0.5GB)质量明显更好;在 1GB 板子上比较紧张,配合较小的上下文窗口是可行的。
