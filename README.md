<p align="center">
  <img src="https://img.shields.io/badge/CPU-only-brightgreen" alt="CPU only">
  <img src="https://img.shields.io/badge/C11%20%2B%20Rust-zero%20Python-blue" alt="C11 + Rust, zero Python">
  <img src="https://img.shields.io/badge/platform-Linux-informational" alt="Linux">
  <img src="https://img.shields.io/badge/license-Apache--2.0%20OR%20MIT-yellow" alt="License">
</p>

# BNNMiaofrs · 纯 CPU 二值神经网络推理框架

> 在普通 x86 / ARM CPU 上，用 C11 内核 + Rust 调用层跑通 **BitNet b1.58-2B-4T** 三值 LLM。
> 纯 CPU · 纯内存 · 零 Python · 零 GPU。

> **🌐 语言 / Language** — 点击下方按钮块展开 / 收起：**中文版**（默认展开） · **English**（默认收起）。
> Click the button block below to expand / collapse: **中文版** (open by default) · **English** (collapsed by default).

<details open>
<summary><b>🇨🇳 中文版</b></summary>

<br>

## ⚠️ 使用前必读

- **⚠️ 温馨提示：本框架不支持任何 Windows 用户，仅支持 Linux。**
- **本版本仅提供 CPU 与内存版本**（纯 CPU 推理 + 内存驻留优化），**不提供任何 GPU / CUDA / TPU / NPU 版本**；请使用 Linux（`x86_64` 推荐，`i686` / `aarch64` / `armv7` 走对应内核与交叉编译路径）。
- **仅支持 BNN 架构模型**：只可加载 1-bit 二值模型（自研 BNN1 / BNN2 容器）与 1.58-bit 三值模型（BitNet b1.58，safetensors 或 `.bnnllm` 离线格式）。**不支持通用模型**——不加载 FP16/BF16 通用 Transformer、CNN 模型，不兼容 GGUF / ONNX / TFLite / PyTorch 等其他框架的权重格式。
- 之所以不支持 Windows：低内存路径依赖 Linux 的 `mmap` / `madvise` / 透明大页（THP）与物理核亲和，Windows 下没有等价实现。

## 这是什么

BNNMiaofrs 是一个面向 1-bit / 1.58-bit 神经网络的**纯 CPU 推理框架**：加载并运行二值 BNN 与 BitNet b1.58 模型。**不提供 BitNet / Transformer 训练能力**；仓库内 `TrainingFramework/` 只是早期小型全连接二值网络（MNIST 等）的实验代码，不属于通用训练框架。

- **`InferenceFramework/`** — C11 推理内核：二值内核 5 条路径（AVX2 > SSSE3 > POPCNT / i686 SSE2 / ARM NEON / 标量），外加三值（1.58-bit）内核与 BitNet 2B-4T 端到端 LLM 推理
- **`TrainingFramework/`** — C11 早期实验代码：STE、BatchNorm、Adam / SGD，仅全连接二值小网络（合成集 / MNIST 实验，95.32%，导出模型 73 KB）；不属于通用训练能力，不支持 Transformer / 1.58-bit LLM 或卷积训练
- **`crates/`** — Rust 调用层与 CLI（`bnn`）：分词、采样、编排、命令行
- 硬约束：纯 CPU、仅 C/C++/Rust/汇编、x86_64 + ARM、第三方库放 `Deps/` 一个环境一个文件夹、调用层零 Python

**核心实测**（BitNet b1.58-2B-4T · 30 层 · d=2560 · ffn=6912 · 20 头 / 5 KV 头 · head_dim=128 · vocab=128256）：

- 6 线程 decode **≈ 26.7 tok/s**（质量优先 int4 lm_head；速度模式 `BNN_LM_MODE=2` 可达 **30.5–31.6 tok/s**）
- 32 token 生成峰值内存 **≈ 662 MiB**，300 token 高水位 **≈ 679 MiB**
- 离线权重 `.bnnllm` 1.19 GB，加载 ≈ 0.14–0.18 s

---

## 滑块 vs 不滑块：滑动窗口上下文开关

这是引擎级 KV 上下文开关：**不滑块** = 完整因果上下文（默认，与旧行为逐位一致）；**滑块** = 滑动窗口注意力，只读最近 `W` 个 token。

### 语义对照

| 项目 | 不滑块（`win=0`，默认） | 滑块（`win=W>0`） |
|---|---|---|
| 注意力读取范围 | 全部历史 `t ∈ [0, pos]` | 最近 `W` 个：`t ∈ [max(0, pos−W+1), pos]` |
| `pos` 上限 | `ctx`（到边界停止） | `max_pos`（可越过 `ctx` 持续生成） |
| KV 使用 | `ctx` 个槽，线性写入 | `ctx` 个槽，`pos % ctx` 环形复用 |
| 开关 | `--window 0` / `BNN_CTX_WINDOW=0` | `--window W` / `BNN_CTX_WINDOW=W`（自动钳到 `ctx`） |
| 短上下文速度 | ≈ 26.7 tok/s | ≈ 26.7 tok/s（无差异） |
| 长上下文速度（902 tok prompt） | 22.37 tok/s | **26.39 tok/s**（W=128，**+18.0%**） |

### 实现机制（怎么做的）

- **注意力起点**：`t_start = max(0, pos − W + 1)`，所有注意力内核（f32 / f16 × AVX2 / scalar）统一多传一个 `t_start`
- **环形 KV**：KV 槽位按 `pos % ctx` 写入/读取；`win=0` 时 `pos < ctx`，`pos % ctx == pos`，与旧路径逐字节等价——**关掉开关零回归**
- **RoPE 不重排**：RoPE 表扩展到 `max_pos`，位置编码仍用绝对位置（相对偏移不变），旋转后直接按绝对位置索引环形槽
- **滑窗下仍批量 prefill**：未进入窗口时整批并行；窗口生效后每批 token 数受安全上界 `B ≤ ctx − W + 1` 限制，防止同批中后写 token 覆盖先写 token 的环形槽；结果与逐 token `step` **逐位一致**（已做回归测试）
- **C API**：`bnn_llm_set_window(m, W)` / `bnn_llm_get_window(m)`；加载时读 `BNN_CTX_WINDOW`；`bnn_llm_stats` 暴露 `max_pos`

### 实测对比（Ryzen 5 PRO 5650U · 6 线程 · ctx 1024 · AVX2 · 无 AVX512）

**短上下文：46 token prompt + 64 步 decode（5 轮中位）**

| 模式 | decode tok/s | 注意力 ms/token | prefill ms/token |
|---|---:|---:|---:|
| 不滑块（默认） | 26.73 | 0.64 | 7.03 |
| 滑块 W=64 | 26.74 | 0.51 | 7.03 |
| 滑块 W=1024（=ctx，等价对照） | 26.75 | 0.63 | 7.09 |

短上下文里注意力只占 ~37 ms/token 的 1.7%，所以滑不滑几乎无差别——这不是开关没生效：注意力确实从 0.64 降到 0.51 ms，只是总量本就很小。

**长上下文：902 token prompt + 64 步 decode（3 轮中位）**

| 模式 | decode tok/s | 注意力 ms/token | 相对不滑块 |
|---|---:|---:|---:|
| 不滑块（默认） | 22.37 | 7.58 | — |
| **滑块 W=128** | **26.39** | 1.05 | **+18.0%** |
| 滑块 W=256 | 25.80 | 1.95 | +15.3% |
| 滑块 W=512 | 24.57 | 4.00 | +9.8% |
| 滑块 W=1024（=ctx） | 22.30 | 7.65 | ≈ 0 |

注意力耗时随窗口线性下降（7.58 → 1.05 ms/token），decode 速度阶梯上升；`W=1024=ctx` 与不滑块相同，验证了开关的等价性。

**越过 ctx 边界（ctx=128，请求 256 步）**

| 模式 | 实际生成 token | decode tok/s | 注意力 ms/token |
|---|---:|---:|---:|
| 不滑块 | 121（到 ctx 边界停） | 26.69 | — |
| **滑块 W=128** | **256（越过边界持续生成）** | **26.47** | 0.84（封顶） |

### 怎么选

| 场景 | 建议 |
|---|---|
| 对话 / prompt 远短于 ctx | 不滑块（默认），无速度差异 |
| 长文档 / 长流 / 超 ctx 连续生成 | 滑块，W=128 起；速度 +18%，窗口内存恒定（环形复用） |
| 需要严格对齐冷块 PPL 协议 | 不滑块（`--context cold`） |
| 模拟连续流评测 | 滑块（`--context sliding`） |

注意：滑块会改变可见上下文，输出与 PPL 都会与不滑块不同。两种 PPL 口径的计分 token 集合也不同（示例：`cold` **7.1211** / 126 scored，`sliding` **7.8171** / 206 scored），不要直接比较大小。

---

## 高速 + 低内存：我们是怎么做到的

### 一、速度优化（12.3 → 30+ tok/s）

1. **三值 W1A8 内核（base-3 打包）**
   - 每字节 5 trit：权重 521 MB → **418.8 MB（−19.6%）**
   - 逐 digit `mulhi(21846)` 解码；列重排 `col = k*M + m` 使 `vpackuswb` lane 对齐连续激活流
   - `maddubs` int16 块累加（32 chunk = 16384，不溢出），指令数 −30%
   - 单 token 内联逐 digit；批量内核解码到 L1 缓冲 + 4-token 共享；转换与 2-bit 内核逐位一致
2. **lm_head 量化**
   - 默认 **int4**：174.5 MB，10.0 ms，PPL 保留 **99.11%**（top-128 重排跳过无效列）
   - 可选 **int2**（87.2 MB，6.0 ms，96.27%）、**int3**（123 MB，7.8–8.0 ms，96.77%）、int8、精确 BF16
3. **f16 KV + F16C / FMA**
   - KV 以 f16 存储（注意力 1.8 → 0.6 ms），按 head 并行；f16 KV 单独 PPL 保留 99.4–99.5%
4. **prefill 按 token 跨步并行**
   - norm / RoPE / attention / relu2 / residual 按 token 切分并行，每 token 独立 scores
   - KV 页加载期预触，避免首 prefill 并行写触发 THP 零页锁竞争
5. **自旋线程池 + Linux 物理核亲和**
   - 主线程 + worker 各绑一物理核（`BNN_NO_AFFINITY=1` 关闭）；预取 / NTA / MAP_POPULATE 实测均变慢，已回退
6. **离线 `.bnnllm` 格式**
   - 64B 对齐：header + embed BF16 mmap + norm f32 + base-3 权重 + lm 量化表
   - `bnn llm-convert` 2–4 s 生成，加载 ≈ 0.14–0.18 s；离线文件 1.19 GB

### 二、内存优化（峰值 1325 → 662 MiB）

| 指标 | 优化前 | 优化后 |
|---|---:|---:|
| 加载常驻 | 1241 MiB | **595 MiB** |
| 32 token 生成峰值 | 1325 MiB | **662 MiB** |
| 300 token 高水位 | 1481 MiB | **679 MiB** |
| 分词器 | 56.8 MiB | **22.6 MiB** |

1. **热权重分块复制到 THP 堆**：≤ 16 MiB 分块从 mmap 复制到透明大页堆（`BNN_COPY_CHUNK_MB`），逐块 `madvise(DONTNEED)` 释放源 mmap 页（`BNN_NO_MMAP_RELEASE=1` 关闭）——文件页 TLB 慢，复制后既快又省
2. **KV cache 省页**：`MADV_NOHUGEPAGE` + 预触前 128 位置（`BNN_KV_LAZY=0` / `BNN_KV_PRETOUCH_TOKENS`），避免首 prefill 并行写触发 THP 零页锁竞争
3. **embed 映射页回收**：每 16 次 lm_head 调用后回收 embed mmap 页（`BNN_EMBED_TRIM_EVERY`）
4. **分词器瘦身**：直转 ID 对 + 单份字符串 + `OnceLock` 反查表
5. **紧凑存储**：base-3 5 trit/字节 + f16 KV + 离线格式 mmap 直读
6. **无泄漏验证**：3 轮 cycle 稳定，FD 4→5→4，`bnn llm-mem --trim` 回到 4.3 MiB

### 三、与另外三个推理框架的对比测试

对比对象为**另外三个推理框架**：llama.cpp、bitnet.cpp（评测时本地构建，不随本仓库分发）与 dabnn（位于 `Deps/x86_64/dabnn`）。测试机：AMD Ryzen 5 PRO 5650U（6C/12T，AVX2/FMA/F16C，无 AVX512，14 GiB，Linux x86_64），6 线程，同模型 BitNet b1.58-2B-4T（各框架使用对应的量化权重表示）。

**① 同模型 LLM 对比：llama.cpp / bitnet.cpp（与自研）**

速度（2026-12-19 五轮交替公平复测，质量对齐：自研默认 int4；46-token prompt / 64 步 decode）：

| 框架 | 权重格式 | decode tok/s（中位） | 相对自研 | 峰值内存 (MiB) | 问答 Q1–Q3 | PPL (ctx 128) |
|---|---|---:|---:|---:|---|---:|
| **BNNMiaofrs（自研）** | base-3 + int4 lm_head + f16 KV | **26.92** | 1.00× | **661.8** | **3/3** | **7.1211**（冷块） |
| llama.cpp | TQ2_0 GGUF（846.78 MiB） | 18.58 | 0.69× | 1246.8 | 3/3 | 7.2406（连续） |
| bitnet.cpp | i2_s GGUF（1.10 GiB） | 13.25 | 0.49× | 1523.8 | 3/3 | 11.3971（连续） |

- **decode**：自研比 llama.cpp 快 **45%**，比 bitnet.cpp 快 **103%**；速度模式 `BNN_LM_MODE=2`（int2 lm_head，质量交换）可达 **30.5–31.6 tok/s**。
- **prefill**（46 token，同日 `loadavg ≈ 3.1` 测量）：自研 **118.6**、llama.cpp 116.1、bitnet.cpp 106.1 tok/s。
- **峰值内存**（同 48-token 贪心生成，`rssmon` 采样 `VmHWM`）：自研仅为 llama.cpp 的 **53%**、bitnet.cpp 的 **43%**。
- **生成质量**：三者 Q1–Q3 贪心问答均 **3/3**；PPL 行需注意口径——自研为冷块重置（无跨块上下文），llama.cpp / bitnet.cpp 为 `llama-perplexity --chunks 1` 连续上下文，数值不可直接等同。
- 模型文件大小：自研 `.bnnllm` 1188.8 MiB 大于 llama.cpp TQ2_0 的 846.78 MiB，但运行峰值内存反而最低。

**② 二值卷积框架对比：dabnn**

dabnn 是二值卷积网络（Bi-Real Net / ImageNet 分类）推理框架，无分词器、无 LLM 图结构、无生成式入口，**无法运行 BitNet 2B-4T**，因此仅对比构建与内核单测：

| 测试项 | 结果 |
|---|---|
| x86_64 Release 构建（补 glog 0.4.0 / flatbuffers 1.11.0 / googletest / Eigen 3.4.0） | ✅ 成功 |
| 内核 / 层单测 | **20/24 通过**：bconv 7/7、bitpack 1/1、im2col 1/1、fconv 5/5、bgemm 6/6 |
| 端到端网络测试 `net_test` | 0/4 —— 测试硬编码读取 `/data/local/tmp/model_imagenet*.dab`，仓库未提供这两份预训练模型 |
| 问答 / 速度 / 内存 | N/A（无 LLM 入口，不编造） |

**③ 未计入对比的两个框架**

T-MAC（低比特 LUT GEMM 库）与 larq-compute-engine（TFLite 二值算子库）在本机**构建失败**：前者需要 TVM 旧版 `autotvm` / `relay`（0.27 wheel 已无）与 clang，且无 BitNet 2B-4T 预调 kernel；后者需要完整 TensorFlow/TFLite 源码或 Bazel。两者均构建受阻、无法运行，测试结果 **N/A**，不计入上述三框架对比。

> 测试环境为共享机器（宿主 loadavg 波动 3–8），绝对速度有小幅浮动；decode 数据来自同一时间窗口内五轮交替测量，三者同步受影响，排名稳定。

---

## 快速开始

### 1. 构建

需要：Linux、GCC（C11）、Rust 工具链。

```bash
cd BNNmiaoFrs
cargo build --release          # build.rs 自动 make C 内核；产物 target/release/bnn
```

仅 C 内核与测试：

```bash
cd BNNmiaoFrs/InferenceFramework
make && make test              # 全套 C 测试
make ARCH32=1 BUILD=build32    # i686 编译检查（需 gcc -m32）
```

### 2. 准备模型

模型权重与数据集不随源码提交，放到 `Deps/x86_64/models/bitnet-b1.58-2B-4T/`（含 safetensors + tokenizer + config），或用 `--model-dir DIR` / `BNN_DEPS_DIR` 指定。首次可生成离线格式（可选，加载更快）：

```bash
bnn llm-inspect                # 检查权重 / 分词器 / 模型目录
bnn llm-convert --lm-mode 4    # 生成 .bnnllm（默认 int4 lm_head）
```

### 3. 运行

```bash
# 生成（不滑块，默认）
bnn llm-gen --prompt "The capital of France is" --max-new 64 --temp 0 --threads 6

# 生成（滑块）：只读最近 128 token，可越过 ctx 持续生成
bnn llm-gen --prompt "..." --max-new 256 --ctx 128 --window 128 --temp 0 --threads 6

# 吞吐基准（输出前向分解：三值线性 / 注意力 / lm_head / 其他）
bnn llm-bench --threads 6 --steps 64 --prompt "..." --window 128

# 内存 / 无泄漏验证
bnn llm-mem --steps 64 --cycles 3 --trim

# 早期实验：小型全连接 BNN 训练 + MNIST（非 LLM 训练）
bnn mnist --limit 2000
```

PPL / 上下文协议对比：

```bash
cargo run --release -p bnn-cli --example ppl -- \
  --file text.txt --ctx 128 --threads 6 --context cold      # 无跨上下文（冷块）
# 或 --context sliding                                      # 连续滑动上下文
```

### 4. 环境变量开关

| 变量 | 作用 |
|---|---|
| `BNN_CTX_WINDOW=N` | 滑动窗口大小（0=不滑块，默认） |
| `BNN_LM_MODE=2\|3\|0\|8` | lm_head 模式：int2 速度 / int3 / 精确 BF16 / int8；默认 int4（4） |
| `BNN_KV_F32=1` | KV cache 强制 f32（默认 f16） |
| `BNN_NO_AFFINITY=1` | 关闭物理核绑定 |
| `BNN_NO_OFFLINE=1` | 忽略 `.bnnllm`，回退 safetensors |
| `BNN_NO_MMAP_RELEASE=1` | 关闭热权重复制后释放源 mmap 页 |
| `BNN_COPY_CHUNK_MB=N` | 热权重分块复制块大小（默认 ≤ 16 MiB） |
| `BNN_KV_LAZY=0` | 关闭 KV 延迟预处理（全量预触） |
| `BNN_KV_PRETOUCH_TOKENS=N` | KV 预触位置数（默认 128） |
| `BNN_EMBED_TRIM_EVERY=N` | 每 N 次 lm_head 回收 embed 映射页（默认 16） |
| `BNN_DEPS_DIR=PATH` | 覆盖 `Deps` 根目录 |

---

## 项目结构

```
BNNMiaofrs/                   本仓库
├── README.md                 本文件（中 / 英）
├── BNNmiaoFrs/               自研框架代码
│   ├── InferenceFramework/   C11 推理内核（二值 + 三值 + BitNet LLM）
│   ├── TrainingFramework/    C11 早期实验训练代码（仅全连接小网络；非 LLM 训练）
│   ├── crates/               Rust：bnn-core / bnn-native / bnn-llm / bnn-train / bnn-cli
│   └── Cargo.toml
└── Deps/                     第三方依赖库源码（x86_64/、arm/ 一环境一文件夹；模型与数据集需自备）
```

## 测试与验证

- **C 测试**：`make test` 全过；`test_llm` **265 项**（含滑窗等价性：`win=0` 逐位同旧行为、滑窗 prefill ≡ 逐 token step、环形环绕 vs 不环绕 0 误差）
- **UBSan**：`make CFLAGS="-O1 -g -std=c11 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all" test` 无告警
- **i686**：`make ARCH32=1 BUILD=build32` 编译通过
- **Rust**：`cargo test --release` 9 组全过

## 许可证

Apache-2.0 OR MIT（见 `BNNmiaoFrs/Cargo.toml`）。

</details>

<details>
<summary><b>🇬🇧 English</b></summary>

<br>

## ⚠️ Read This First

- **⚠️ Friendly reminder: this framework does not support any Windows users — Linux only.**
- **This release is CPU-and-memory only** — pure-CPU inference with memory-resident optimisations. There are **no GPU / CUDA / TPU / NPU builds**. Use Linux (`x86_64` recommended; `i686` / `aarch64` / `armv7` use their dedicated kernels and cross-compile paths).
- **BNN-architecture models only**: the framework only loads 1-bit binary models (its own BNN1 / BNN2 containers) and 1.58-bit ternary models (BitNet b1.58, in safetensors or the `.bnnllm` offline format). **General-purpose models are not supported** — no FP16/BF16 Transformer or CNN weights, and no GGUF / ONNX / TFLite / PyTorch weight formats from other frameworks.
- Why not Windows: the low-memory path depends on Linux `mmap` / `madvise` / transparent huge pages (THP) and physical-core affinity, which have no equivalent on Windows.

## What Is This

BNNMiaofrs is a **pure-CPU inference framework** for 1-bit / 1.58-bit neural networks: it loads and runs binary BNN and BitNet b1.58 models. **It does not provide BitNet / Transformer training**; the bundled `TrainingFramework/` is only early experimental code for small fully-connected binary networks (MNIST etc.), not a general training framework.

- **`InferenceFramework/`** — C11 inference kernel: 5 binary kernel paths (AVX2 > SSSE3 > POPCNT / i686 SSE2 / ARM NEON / scalar), plus a ternary (1.58-bit) kernel and end-to-end BitNet 2B-4T LLM inference
- **`TrainingFramework/`** — C11 early experimental code: STE, BatchNorm, Adam / SGD; small fully-connected binary networks only (synthetic sets / MNIST experiment, 95.32%, 73 KB exported model); not a general training capability; no Transformer / 1.58-bit LLM or conv training
- **`crates/`** — Rust calling layer and CLI (`bnn`): tokenization, sampling, orchestration, command line
- Hard rules: CPU only, C/C++/Rust/assembly only, x86_64 + ARM, third-party libraries in `Deps/` (one folder per architecture), zero Python in the calling layer

**Key measurements** (BitNet b1.58-2B-4T · 30 layers · d=2560 · ffn=6912 · 20 heads / 5 KV heads · head_dim=128 · vocab=128256):

- 6-thread decode **≈ 26.7 tok/s** (quality-first int4 lm_head; speed mode `BNN_LM_MODE=2` reaches **30.5–31.6 tok/s**)
- Peak memory at 32 generated tokens **≈ 662 MiB**; high-water mark at 300 tokens **≈ 679 MiB**
- Offline weights `.bnnllm` 1.19 GB, load time ≈ 0.14–0.18 s

---

## Sliding Window vs Full Context (the "slider" switch)

This is an engine-level KV context switch: **full context** (default, bit-identical to the old behaviour) versus **sliding window** (attention reads only the most recent `W` tokens).

### Semantics

| | Full context (`win=0`, default) | Sliding window (`win=W>0`) |
|---|---|---|
| Attention range | whole history `t ∈ [0, pos]` | last `W` tokens: `t ∈ [max(0, pos−W+1), pos]` |
| `pos` limit | `ctx` (stops at the boundary) | `max_pos` (keeps generating beyond `ctx`) |
| KV usage | `ctx` slots, linear writes | `ctx` slots, ring reuse via `pos % ctx` |
| Switch | `--window 0` / `BNN_CTX_WINDOW=0` | `--window W` / `BNN_CTX_WINDOW=W` (clamped to `ctx`) |
| Short-context speed | ≈ 26.7 tok/s | ≈ 26.7 tok/s (no difference) |
| Long-context speed (902-token prompt) | 22.37 tok/s | **26.39 tok/s** (W=128, **+18.0%**) |

### How It Works

- **Attention start**: `t_start = max(0, pos − W + 1)`, plumbed into every attention kernel (f32 / f16 × AVX2 / scalar)
- **Ring KV**: KV slots are written/read at `pos % ctx`; with `win=0` and `pos < ctx`, `pos % ctx == pos`, so it is byte-identical to the old path — **zero regression when the switch is off**
- **No RoPE reshuffle**: the RoPE table is extended to `max_pos`; absolute positions are kept (relative offsets are unchanged), and rotary-encoded K is stored using the absolute index in the ring
- **Batched prefill still works in sliding mode**: the whole batch runs in parallel before the window is reached; once the window is active each batch is capped at `B ≤ ctx − W + 1` so a later token in the batch cannot overwrite the ring slots of an earlier token's window. Results are **bit-identical** to token-by-token `step` (covered by regression tests)
- **C API**: `bnn_llm_set_window(m, W)` / `bnn_llm_get_window(m)`; `BNN_CTX_WINDOW` sets the initial value at load time; `bnn_llm_stats` exposes `max_pos`

### Measured Results (Ryzen 5 PRO 5650U · 6 threads · ctx 1024 · AVX2 · no AVX512)

**Short context: 46-token prompt + 64 decode steps (median of 5 runs)**

| Mode | decode tok/s | attention ms/token | prefill ms/token |
|---|---:|---:|---:|
| Full context (default) | 26.73 | 0.64 | 7.03 |
| Sliding W=64 | 26.74 | 0.51 | 7.03 |
| Sliding W=1024 (=ctx, equivalence check) | 26.75 | 0.63 | 7.09 |

On short contexts attention is only ~1.7% of the ~37 ms/token, so the switch barely moves the total — the switch *is* working: attention does drop from 0.64 to 0.51 ms, the rest simply dominates.

**Long context: 902-token prompt + 64 decode steps (median of 3 runs)**

| Mode | decode tok/s | attention ms/token | vs full context |
|---|---:|---:|---:|
| Full context (default) | 22.37 | 7.58 | — |
| **Sliding W=128** | **26.39** | 1.05 | **+18.0%** |
| Sliding W=256 | 25.80 | 1.95 | +15.3% |
| Sliding W=512 | 24.57 | 4.00 | +9.8% |
| Sliding W=1024 (=ctx) | 22.30 | 7.65 | ≈ 0 |

Attention time falls linearly with the window (7.58 → 1.05 ms/token) and decode speed climbs in steps; `W=1024=ctx` matches full context, confirming switch equivalence.

**Beyond the ctx boundary (ctx=128, 256 steps requested)**

| Mode | Tokens actually generated | decode tok/s | attention ms/token |
|---|---:|---:|---:|
| Full context | 121 (stops at the ctx boundary) | 26.69 | — |
| **Sliding W=128** | **256 (keeps generating past the boundary)** | **26.47** | 0.84 (capped) |

### When to Use Which

| Scenario | Recommendation |
|---|---|
| Chat / prompt far shorter than ctx | Full context (default); no speed difference |
| Long documents / long streams / generation beyond ctx | Sliding window, W=128 or so; +18% speed, constant window memory (ring reuse) |
| Strict cold-block PPL protocol | Full context (`--context cold`) |
| Continuous-stream evaluation | Sliding window (`--context sliding`) |

Note: the sliding window changes the visible context, so outputs and PPL differ from full context. The two PPL protocols also score different token sets (example: `cold` **7.1211** / 126 scored vs `sliding` **7.8171** / 206 scored) — do not compare the raw numbers directly.

---

## Fast + Low-Memory: How We Did It

### 1. Speed (12.3 → 30+ tok/s)

1. **Ternary W1A8 kernel (base-3 packing)**
   - 5 trits per byte: weights 521 MB → **418.8 MB (−19.6%)**
   - Per-digit decode via `mulhi(21846)`; column reorder `col = k*M + m` aligns `vpackuswb` lanes with the contiguous activation stream
   - `maddubs` int16 block accumulation (32 chunks = 16384, no overflow), −30% instructions
   - Single-token path inlines per-digit MACs; batched kernel decodes into an L1 buffer shared by 4 tokens; conversion verified bit-identical to the 2-bit kernel
2. **lm_head quantisation**
   - Default **int4**: 174.5 MB, 10.0 ms, **99.11%** PPL retention (top-128 reorder skips dead columns)
   - Optional **int2** (87.2 MB, 6.0 ms, 96.27%), **int3** (123 MB, 7.8–8.0 ms, 96.77%), int8, or exact BF16
3. **f16 KV + F16C / FMA**
   - KV stored as f16 (attention 1.8 → 0.6 ms), parallel across heads; f16 KV alone retains 99.4–99.5% PPL
4. **Token-strided parallel prefill**
   - norm / RoPE / attention / relu2 / residual are split across tokens, each token with its own scores
   - KV pages are pre-touched at load time to avoid THP zero-page lock contention during the first parallel prefill
5. **Spin thread pool + Linux physical-core affinity**
   - Main thread + each worker pinned to a physical core (`BNN_NO_AFFINITY=1` disables it). Prefetch / NTA / MAP_POPULATE were all measured slower and reverted
6. **Offline `.bnnllm` format**
   - 64-byte aligned: header + embed BF16 mmap + norm f32 + base-3 weights + lm quant tables
   - Built by `bnn llm-convert` in 2–4 s, loads in ≈ 0.14–0.18 s; 1.19 GB on disk

### 2. Memory (peak 1325 → 662 MiB)

| Metric | Before | After |
|---|---:|---:|
| Resident after load | 1241 MiB | **595 MiB** |
| Peak at 32 tokens | 1325 MiB | **662 MiB** |
| High-water mark at 300 tokens | 1481 MiB | **679 MiB** |
| Tokenizer | 56.8 MiB | **22.6 MiB** |

1. **Chunked copy of hot weights into THP heap**: copy from mmap to the transparent-hugepage heap in ≤ 16 MiB chunks (`BNN_COPY_CHUNK_MB`), then `madvise(DONTNEED)` each source mmap chunk (`BNN_NO_MMAP_RELEASE=1` disables) — file pages are TLB-expensive; copying makes it both faster and smaller
2. **KV cache page thrift**: `MADV_NOHUGEPAGE` + pre-touch the first 128 positions (`BNN_KV_LAZY=0` / `BNN_KV_PRETOUCH_TOKENS`), avoiding THP zero-page lock contention on the first parallel prefill
3. **Embed page reclaim**: drop the embed mmap pages every 16 lm_head calls (`BNN_EMBED_TRIM_EVERY`)
4. **Slim tokenizer**: direct id-pair lookups + a single string pool + `OnceLock` reverse table
5. **Compact storage**: base-3 5 trits/byte + f16 KV + offline format read straight from mmap
6. **Leak check**: stable across 3 cycles, FD 4→5→4, `bnn llm-mem --trim` returns to 4.3 MiB

### 3. Comparison Against Three Other Inference Frameworks

The comparison covers **three other inference frameworks**: llama.cpp and bitnet.cpp (built locally for evaluation; not distributed in this repository) and dabnn (under `Deps/x86_64/dabnn`). Test machine: AMD Ryzen 5 PRO 5650U (6C/12T, AVX2/FMA/F16C, no AVX512, 14 GiB, Linux x86_64), 6 threads, same model BitNet b1.58-2B-4T (each framework uses its own quantised weight format).

**① Same-model LLM comparison: llama.cpp / bitnet.cpp (vs BNNMiaofrs)**

Speed (fair 5-round interleaved run on 2026-12-19, quality-aligned: default int4 for BNNMiaofrs; 46-token prompt / 64 decode steps):

| Framework | Weight format | decode tok/s (median) | vs BNNMiaofrs | Peak memory (MiB) | Q&A Q1–Q3 | PPL (ctx 128) |
|---|---|---:|---:|---:|---|---:|
| **BNNMiaofrs (ours)** | base-3 + int4 lm_head + f16 KV | **26.92** | 1.00× | **661.8** | **3/3** | **7.1211** (cold blocks) |
| llama.cpp | TQ2_0 GGUF (846.78 MiB) | 18.58 | 0.69× | 1246.8 | 3/3 | 7.2406 (continuous) |
| bitnet.cpp | i2_s GGUF (1.10 GiB) | 13.25 | 0.49× | 1523.8 | 3/3 | 11.3971 (continuous) |

- **decode**: BNNMiaofrs is **45% faster** than llama.cpp and **103% faster** than bitnet.cpp; speed mode `BNN_LM_MODE=2` (int2 lm_head, a quality trade-off) reaches **30.5–31.6 tok/s**.
- **prefill** (46 tokens, measured the same day at `loadavg ≈ 3.1`): BNNMiaofrs **118.6**, llama.cpp 116.1, bitnet.cpp 106.1 tok/s.
- **peak memory** (same 48-token greedy generation, `rssmon` sampling `VmHWM`): BNNMiaofrs uses only **53%** of llama.cpp's and **43%** of bitnet.cpp's.
- **generation quality**: all three score **3/3** on greedy Q1–Q3; note the PPL protocols differ — BNNMiaofrs resets per cold block (no cross-block context), while llama.cpp / bitnet.cpp run `llama-perplexity --chunks 1` with continuous context, so the values are not directly comparable.
- Model file size: BNNMiaofrs `.bnnllm` 1188.8 MiB is larger than llama.cpp's TQ2_0 (846.78 MiB), yet its runtime peak memory is the lowest.

**② Binary CNN framework comparison: dabnn**

dabnn is a binary convolutional network (Bi-Real Net / ImageNet classification) inference framework with no tokenizer, no LLM graph and no generative entry point — **it cannot run BitNet 2B-4T**, so only the build and kernel unit tests can be compared:

| Test item | Result |
|---|---|
| x86_64 Release build (with glog 0.4.0 / flatbuffers 1.11.0 / googletest / Eigen 3.4.0) | ✅ passed |
| Kernel / layer unit tests | **20/24 passed**: bconv 7/7, bitpack 1/1, im2col 1/1, fconv 5/5, bgemm 6/6 |
| End-to-end `net_test` | 0/4 — the test hardcodes `/data/local/tmp/model_imagenet*.dab`, and those two pretrained models are not shipped in the repo |
| Q&A / speed / memory | N/A (no LLM entry point; nothing fabricated) |

**③ Two frameworks excluded from the comparison**

T-MAC (a low-bit LUT GEMM library) and larq-compute-engine (a TFLite binary operator library) **fail to build** on this machine: T-MAC needs legacy TVM `autotvm` / `relay` (absent from the 0.27 wheel) and clang, and has no pre-tuned kernels for BitNet 2B-4T; larq needs the full TensorFlow/TFLite source or Bazel. Both are build-blocked and cannot run, so their results are **N/A** and they are not counted among the three frameworks above.

> The machine is shared (host loadavg fluctuates 3–8), so absolute speeds drift a little; the decode data comes from five interleaved rounds in the same time window, so all three are affected together and the ranking is stable.

---

## Quick Start

### 1. Build

Requires: Linux, GCC (C11), Rust toolchain.

```bash
cd BNNmiaoFrs
cargo build --release          # build.rs builds the C kernel automatically; binary at target/release/bnn
```

C kernel and tests only:

```bash
cd BNNmiaoFrs/InferenceFramework
make && make test              # full C test suite
make ARCH32=1 BUILD=build32    # i686 compile check (requires gcc -m32)
```

### 2. Prepare the Model

Model weights and datasets are not shipped in the repository. Place them under `Deps/x86_64/models/bitnet-b1.58-2B-4T/` (safetensors + tokenizer + config), or point to them with `--model-dir DIR` / `BNN_DEPS_DIR`. Optionally build the offline format first (faster load):

```bash
bnn llm-inspect                # inspect weights / tokenizer / model directory
bnn llm-convert --lm-mode 4    # write .bnnllm (default int4 lm_head)
```

### 3. Run

```bash
# Generate (full context, default)
bnn llm-gen --prompt "The capital of France is" --max-new 64 --temp 0 --threads 6

# Generate (sliding window): read only the last 128 tokens, keep going past ctx
bnn llm-gen --prompt "..." --max-new 256 --ctx 128 --window 128 --temp 0 --threads 6

# Throughput benchmark (prints the forward breakdown: ternary linear / attention / lm_head / other)
bnn llm-bench --threads 6 --steps 64 --prompt "..." --window 128

# Memory / leak verification
bnn llm-mem --steps 64 --cycles 3 --trim

# Early experiment: small fully-connected BNN on real MNIST (not LLM training)
bnn mnist --limit 2000
```

PPL / context-protocol comparison:

```bash
cargo run --release -p bnn-cli --example ppl -- \
  --file text.txt --ctx 128 --threads 6 --context cold      # no cross-context (cold blocks)
# or --context sliding                                      # continuous sliding context
```

### 4. Environment Variables

| Variable | Effect |
|---|---|
| `BNN_CTX_WINDOW=N` | Sliding window size (0 = full context, default) |
| `BNN_LM_MODE=2\|3\|0\|8` | lm_head mode: int2 speed / int3 / exact BF16 / int8; default is int4 (4) |
| `BNN_KV_F32=1` | Force f32 KV cache (default f16) |
| `BNN_NO_AFFINITY=1` | Disable physical-core pinning |
| `BNN_NO_OFFLINE=1` | Ignore `.bnnllm`, fall back to safetensors |
| `BNN_NO_MMAP_RELEASE=1` | Keep source mmap pages after copying hot weights |
| `BNN_COPY_CHUNK_MB=N` | Hot-weight copy chunk size (default ≤ 16 MiB) |
| `BNN_KV_LAZY=0` | Disable lazy KV pre-touch (touch everything) |
| `BNN_KV_PRETOUCH_TOKENS=N` | Number of KV positions to pre-touch (default 128) |
| `BNN_EMBED_TRIM_EVERY=N` | Reclaim embed pages every N lm_head calls (default 16) |
| `BNN_DEPS_DIR=PATH` | Override the `Deps` root |

---

## Repository Layout

```
BNNMiaofrs/                   this repository
├── README.md                 this file (CN / EN)
├── BNNmiaoFrs/               first-party framework code
│   ├── InferenceFramework/   C11 inference kernel (binary + ternary + BitNet LLM)
│   ├── TrainingFramework/    C11 early experimental training code (small fully-connected networks only; not LLM training)
│   ├── crates/               Rust: bnn-core / bnn-native / bnn-llm / bnn-train / bnn-cli
│   └── Cargo.toml
└── Deps/                     third-party dependency sources (x86_64/, arm/: one folder per architecture; models and datasets are not shipped)
```

## Tests & Verification

- **C tests**: `make test` all green; `test_llm` has **265 checks** (including sliding-window equivalence: `win=0` bit-identical to the old path, sliding prefill ≡ token-by-token step, ring wrap vs no-wrap 0 error)
- **UBSan**: `make CFLAGS="-O1 -g -std=c11 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all" test` clean
- **i686**: `make ARCH32=1 BUILD=build32` compiles
- **Rust**: `cargo test --release` 9 suites all green

## License

Apache-2.0 OR MIT (see `BNNmiaoFrs/Cargo.toml`).

</details>
