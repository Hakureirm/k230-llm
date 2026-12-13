# k230-llm

在一块**十几块钱级别的 RISC-V 边缘板**上,纯 CPU 跑起一个约 0.5B 的三值(1.58-bit)量化大模型——不用 NPU,不用联网,也不需要 2GB 内存。

**[English →](README.md)**

如果你的 K230 运行 Ubuntu 并提供 GNNE 和 MMZ 设备，可试用 [BitCPM4 CPU/KPU 混合推理后端](kpu/README.md)。下面的纯 CPU 部署流程保持不变。

## 这是什么

本项目在 **01Studio CanMV-K230**(仅 **1GB 内存**)开发板上,用 [**llama.cpp**](https://github.com/ggml-org/llama.cpp)(交叉编译、开启 RISC-V 向量扩展 RVV)跑起了 [**BitCPM4-0.5B**](https://huggingface.co/openbmb/BitCPM-CANN-0.5B-gguf)——一个由面壁智能/OpenBMB 发布的三值量化(权重只取 `{-1, 0, +1}` 三个值,约 1.58 比特/权重)0.5B 大模型。

K230(嘉楠/Kendryte)芯片自带一颗 6 TOPS 的 NPU,但那颗 NPU 只能跑嘉楠自家 `nncase` 编译出的 `.kmodel` 格式,跑不了 GGUF 格式的三值权重——而且大模型推理这种动态长度的场景,本来也不太适合固定形状的 NPU 流水线。所以本项目**完全不用 NPU**,把整个推理压在 SoC 的 CPU"大核"上,靠 RVV 给矩阵运算加速。

结果:跑通了。生成的文本连贯,通过一个兼容 OpenAI 接口的 HTTP 服务对外提供,浏览器打开聊天页就能用,而板子的价格比一顿像样的晚饭还便宜。这是**演示/教学级别**(个位数 token/秒),不是能流畅聊天的产品体验。

## 硬件

| | |
|---|---|
| 板子 | 01Studio CanMV-K230,**1GB LPDDR4** 版本(不是 2GB 版) |
| SoC | 嘉楠/Kendryte K230 —— 双核 T-Head **C908** RISC-V |
| "大核" | 1.6GHz,RV64GC + **RVV 1.0** 向量扩展,带 FPU/VPU |
| "小核" | 0.8GHz,RV64GCB,无向量单元 |
| NPU/KPU | 6 TOPS INT8 —— 本项目**不使用** |

## 为什么这么选(决策由来)

- **为什么用三值模型,不用常规的 fp16/int4 0.5B?** 常规 0.5B 配上嘉楠官方 `qwen_chat` 语音助手 demo,需要 2GB 内存的板子,而这块板子只有 1GB。三值(约 1.58-bit)能把内存砍到约 1/6,约 245MB 的 `TQ2_0` GGUF 权重能轻松装进 1GB 板子。
- **为什么不用 NPU?** KPU 只认嘉楠自己 `nncase` 编译出来的 `.kmodel`,没法跑任意的 GGUF 模型;而且大模型推理那种动态序列长度,本来也不太适合固定形状的 NPU 流水线。所以这条路线是**纯 CPU**。
- **为什么靠 RVV?** 大核的 RISC-V 向量扩展(RVV 1.0)能给大模型推理里占主导的矩阵/向量运算加速。小核完全没有向量单元,所以推理特意锁定在大核上跑。

## ⚠️ 几个容易踩的坑

1. **模型名字里的"CANN"是华为昇腾,不是嘉楠(Canaan)。** `BitCPM-CANN-0.5B-gguf` 是在华为昇腾平台上训练的,跟嘉楠(K230 的芯片厂商)撞名纯属巧合。GGUF 推理本身跟硬件无关,所以照样能在 K230 上跑,只是网上没有现成的"一键 K230 方案"。
2. **官方双系统镜像默认把 Linux 跑在"小核"上**,而小核没有 RVV。开机后必须自己验证(看 `/proc/cpuinfo` 里 ISA 字符串有没有 `v`)Linux 到底跑在哪个核上,不能想当然认为 RVV 可用。
3. **烧录后的根文件系统只有约 402MB,非常精简**——不要假设板子上有 `gcc`/`git`/`cmake`/`apt`。默认应该按交叉编译的路线规划。
4. **RVV 不会自动给所有量化类型都加速。** llama.cpp 的 RVV 内核对 `Q4_0`/`Q8_0` 的优化程度远高于三值的 `TQ2_0`。实测这颗芯片上两者其实都走了 RVV,但 `Q4_0` 的内核(8×8 分块 GEMM/GEMV)比 `TQ2_0` 那种基础逐行点积优化得多得多——**`Q4_0` 的生成速度比 `TQ2_0` 快约 6.6 倍**,原因不是"三值没有 RVV",而是它的 RVV 内核本身优化程度更低。
5. **实际性能是个位数 token/秒。** 这是一个跑得通的演示,不是流畅的聊天体验。

## 实测结果

在该板子上单核、大核 + RVV 下的实测数据:

| 量化方式 | Prompt 处理速度 | 生成速度 |
|---|---|---|
| `TQ2_0`(三值,约245MB) | 1.92 tok/s | 0.22 tok/s |
| `Q4_0`(由三值重量化而来,约251MB) | 1.75 tok/s | **1.46 tok/s**(生成快约 6.6 倍) |

**推荐实际使用 `Q4_0`**——由三值权重通过 `llama-quantize --allow-requantize ... Q4_0` 重量化得到。两种量化方式都走了 RVV 内核,只是 `Q4_0` 目前在 RISC-V 上的内核优化更成熟。

## 快速上手

完整分步指南(烧录、首次开机、交叉编译、部署):**[docs/DEPLOYMENT.zh.md](docs/DEPLOYMENT.zh.md)**(English: [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md))。

板子烧好、能连上网络之后的简要流程:

```bash
# 1. 下载模型
./scripts/fetch-model.sh

# 2. 交叉编译 llama.cpp(riscv64 + RVV,需要 Docker)
./scripts/build-llama-rvv.sh

# 3. 探测板子(有没有 RVV、在哪个核、有没有工具链)
scp scripts/verify-board.sh root@<板子IP>:/tmp/
ssh root@<板子IP> 'sh /tmp/verify-board.sh'

# 4. 部署二进制+模型,开始聊天
python3 scripts/chat_tui.py http://<板子IP>:8080
# 或者浏览器直接打开 http://<板子IP>:8080(webui/index.html 由 llama-server 提供)
```

想让板子一上电就自动连 WiFi + 启动聊天服务,安装 `board/etc/init.d/S99k230llm` 即可——它期望的 WiFi 配置写在 [docs/DEPLOYMENT.zh.md](docs/DEPLOYMENT.zh.md) 里。

## 仓库结构

```
scripts/
  fetch-model.sh       主机:从 Hugging Face 下载 GGUF 模型
  flash-sdcard.sh      主机:把 K230 Linux 镜像烧录到 SD/TF 卡(macOS)
  verify-board.sh      板子:首次开机后探测 RVV/核心/内存/工具链
  build-llama-rvv.sh   主机:通过 Docker 交叉编译 riscv64+RVV 版 llama.cpp
  chat_tui.py          主机:流式输出的终端聊天客户端
  k230_serial.py       主机:非交互式驱动板子的串口控制台
board/etc/init.d/
  S99k230llm           板子:开机自动连 WiFi + 启动 llama-server
webui/
  index.html           浏览器聊天界面,由 llama-server 提供
docs/
  DEPLOYMENT.md / .zh.md   完整分步部署指南
```

本仓库不包含(需要自己获取/编译,见上面的快速上手):K230 Linux 系统镜像、GGUF 模型权重,以及 `llama.cpp` 源码树(未修改的上游克隆)。

## 背景阅读

模型介绍见这篇文章:[把大模型，压缩到 200MB 内存：面壁智能的新模型，手表也够跑](https://mp.weixin.qq.com/s/A6QwO_9d2LpMD_si9KlNQg)——很好地讲清楚了三值/1.58-bit 量化到底是什么,以及 BitCPM4 在各个尺寸上跟全精度 MiniCPM4 的对比。

## 许可证

[MIT](LICENSE)。`llama.cpp`(MIT)和 BitCPM4 模型权重(许可证见其 [model card](https://huggingface.co/openbmb/BitCPM-CANN-0.5B-gguf))是独立的上游项目,本仓库未收录其代码/权重本身。
