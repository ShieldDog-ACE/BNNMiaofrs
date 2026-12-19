# InferenceFramework — 纯 CPU BNN 推理框架

> 本目录是 AI-BNN 项目的**推理内核层**：用 C11（+ 可由汇编替换的 SIMD 内核）
> 实现二值神经网络的前向计算，经 `bnn_kernel.h` 的 C ABI 交给 Rust 调用层
> （`../crates/bnn-core` + `../crates/bnn-native`）驱动。
>
> 硬约束（见 `../../AI-BNN任务书/准则.md`）：**纯 CPU、无 GPU/CUDA/TPU/NPU**；
> **仅 C/C++/Rust/汇编**；**兼容 x64 / arm / x86**；调用层一律 Rust，零 Python。

---

## 1. 目录结构

```
InferenceFramework/
├── include/
│   ├── bnn_kernel.h      底层 4 个 ABI 函数（与 ../crates/bnn-core/include 逐字节一致）
│   ├── bnn_types.h       状态码、架构、ISA、形状、位布局
│   ├── bnn_infer.h       高层 API：层 → 图 → 模型
│   └── bnn_ternary.h     三值（1.58-bit）双位平面内核 API
├── src/
│   ├── internal.h        内部接口（实现函数表、图结构体、层算子原型）
│   ├── cpu.c             CPUID/XCR0 特性探测、ISA 选择、状态码与形状工具
│   ├── bits_portable.c   标量 SWAR 内核（三架构兜底）
│   ├── bits_x86_64.c     POPCNT / SSSE3 / AVX2 三条路径（target 属性逐函数开启）
│   ├── bits_aarch64.c    NEON（aarch64 与 armv7 通用写法）
│   ├── bits_x86_32.c     i686：SSE2 SWAR（4×32 位 lane 并行 popcount）
│   ├── kernel_api.c      bnn_kernel.h 的 4 个 C ABI 函数实现
│   ├── layers.c          binarize / dense / conv2d / maxpool / flatten 算子
│   ├── ternary.c         三值点积/GEMM/BitNet 量化（AVX2 查表 + 标量 SWAR）
│   ├── graph.c           图构建、形状与布局校验、顺序执行、输出物化
│   └── model_io.c        BNN1（兼容 Rust）/ BNN2（框架自有）模型容器
├── llm/                  BitNet b1.58 Transformer 推理（独立静态库 libbnn_llm.a）
│   ├── include/bnn_llm.h  load / prefill / step / reset / inspect / convert C API
│   ├── src/
│   │   ├── safetensors.c mmap + 头 JSON 解析 + 张量定位
│   │   ├── qlinear.c     W1A8 三值线性（base-3 5-trit 打包 AVX2/标量）+ int2/int4/int8 lm_head + 自旋线程池
│   │   ├── ops.c         RMSNorm / RoPE / GQA 注意力（f16 KV+F16C+FMA）/ relu2
│   │   └── transformer.c 配置解析、权重装载（safetensors 或 .bnnllm 离线 mmap）、30 层前向、统计
│   └── tests/test_llm.c  qlinear/lm_head 核对 + 模型端到端烟测
├── tests/                test_kernel / test_layers / test_model / test_ternary
├── bench/bench.c         点积与卷积吞吐基准
├── Makefile
└── README.md
```

---

## 2. 数据表示

### 2.1 位约定（与 Rust 侧一致）

| 项目 | 约定 |
| --- | --- |
| 单值 | `bit = 1` → **+1**，`bit = 0` → **-1** |
| 打包 | 每 64 位一个 `uint64_t`，小端位序（第 `i` 位在 `word[i/64]` 的 `i%64` 位） |
| 点积 | `dot = 2 × popcount(XNOR(a,b)) − bits`，取值 `[−bits, +bits]` |
| 尾部位 | `bits` 非 64 倍数时，尾部多余位必须为 0，并按掩码排除 |

### 2.2 两种位布局（框架显式区分，混用会直接报 `BNN_ERR_LAYOUT`）

| 布局 | 词下标 | 使用场景 |
| --- | --- | --- |
| `BNN_LAYOUT_LINEAR` | 第 `i` 位对应线性下标 `i` | DENSE 层输入/输出 |
| `BNN_LAYOUT_CHANNEL_GROUPED` | `(h*W + w)*CG + cg`，组内第 `j` 位 = 通道 `cg*64+j` | CONV2D / MAXPOOL / BINARIZE / FLATTEN |

通道分组采用「空间主序、通道组最内」，使同一空间位置的全部通道组词**连续**，
卷积因此可对整段 `CG×64` 位做一次 XNOR 点积，无需 gather。

### 2.3 层语义

| 层 | 输入状态 | 输出状态 | 说明 |
| --- | --- | --- | --- |
| `BNN_LAYER_DENSE` | 线性位 | int32（`sign_out=1` 则线性位） | `acc = dot(row) + bias` |
| `BNN_LAYER_CONV2D` | 通道分组位 | int32（`sign_out=1` 则通道分组位） | 零填充 = **-1**（全 0 位） |
| `BNN_LAYER_MAXPOOL` | 通道分组位 | 通道分组位 | ±1 域取大**等价于位 OR** |
| `BNN_LAYER_BINARIZE` | int32 | 通道分组位 | `acc >= 0 → +1` |
| `BNN_LAYER_FLATTEN` | 通道分组位 | 线性位 | 位重排，供 DENSE 消费 |

末层 `sign_out = 0` 时输出实数 `logits = acc × scale`（`scale` 为 BN 折叠后的系数）；
末层 `sign_out = 1` 时输出 `±1 × scale`。

#### 卷积的「幻影位」校正

当 `in_c` 不是 64 的倍数时，尾部位的输入与权重恒为 0（即 -1），
每次 `(ky,kx)` 点积会多计 `64×CG − in_c` 个 +1。实现中一次性扣除
`phantom × kh × kw`，无需在热循环里做掩码运算——`tests/test_layers.c`
用 `in_c = 70` 的用例专门覆盖了这条路径。

### 2.4 三值（1.58-bit）表示

BitNet b1.58 的权重是 `{-1, 0, +1}`（log2 3 ≈ 1.58 bit），用**双位平面**存储：

| 值 | pos 平面 | neg 平面 |
| --- | --- | --- |
| +1 | 1 | 0 |
| -1 | 0 | 1 |
| 0 | 0 | 0 |

点积恒等式（同一位置的两类乘积互斥，可先 OR 再各做一次 popcount）：

```
dot = popcount((ap & bp) | (an & bn)) − popcount((ap & bn) | (an & bp))
```

即**三值点积 = 2 次 popcount**（二值是 1 次），因此吞吐约为二值的一半——
实测 AVX2 上 4096 位 143 Gop/s、65536 位 158 Gop/s，二值为 277 / 344 Gbit/s。

量化（BitNet 规则，`bnn_ternary_quantize`）：`scale = mean(|W|)`，
`q = clamp(round(W/scale), -1, 1)`；重构误差在未裁剪区间（|W| ≤ 1.5·scale）内不超过 `0.5·scale`。

```c
void    bnn_ternary_pack(const int8_t *v, size_t n, uint64_t *pos, uint64_t *neg);
float   bnn_ternary_quantize(const float *w, size_t n, int8_t *q);
int32_t bnn_ternary_dot(const uint64_t *ap, const uint64_t *an,
                        const uint64_t *bp, const uint64_t *bn, size_t nbits);
void    bnn_ternary_gemm(const uint64_t *xp, const uint64_t *xn,
                         const uint64_t *wp, const uint64_t *wn,
                         int32_t *out, size_t nbits, size_t out_dim);
```

> 这是「用自己的框架跑 BitNet b1.58」的第一步：算子有了，Transformer 结构还没有（见 §8 路线）。

---

## 3. C ABI 契约（对接 Rust 调用层）

`include/bnn_kernel.h`（与 `../crates/bnn-core/include/bnn_kernel.h` 完全一致）：

```c
int  bnn_popcount(const uint64_t *words, size_t nbits);
int  bnn_binary_dot(const uint64_t *a, const uint64_t *b, size_t nbits);
void bnn_pack_signs(const int8_t *signs, uint64_t *out, size_t n);
void bnn_binary_gemm(const uint64_t *input, const uint64_t *weights,
                     int32_t *out, size_t in_bits, size_t out_dim);
```

Rust 侧 `bnn_core::ffi::register_kernel(KernelAbi{...})` 注入这 4 个函数指针，
之后 `InferenceSession` 自动走原生内核；未注册时回退纯 Rust 参考内核。
`bnn_binary_gemm` 是 `dot` 的行主序循环包装，语义与 `../crates/bnn-core/src/bits.rs` 一致。

---

## 4. 三架构与运行时分发

| 架构 | 编译条件 | 内核路径 | 探测方式 |
| --- | --- | --- | --- |
| x64 | `__x86_64__` | `avx2` > `ssse3` > `popcnt` > `scalar` | CPUID leaf 1/7 + XGETBV |
| x86 | `__i386__` | `sse2-32`（SWAR 向量化）> `scalar` | 编译期 `__SSE2__` |
| arm | `__aarch64__` / `__ARM_NEON` | `neon` > `scalar` | aarch64 强制 NEON |

实现要点：

- **逐函数 target 属性**：`__attribute__((target("avx2")))` 让同一份二进制在
  未加 `-mavx2` 的情况下也能编译，只有 CPUID/XCR0 校验通过的机器才会执行这些指令，
  不会出现「在旧 CPU 上踩非法指令」的问题。
- **XCR0 校验**：AVX2 前先确认操作系统保存了 XMM/YMM 状态（`XCR0 & 0x6 == 0x6`）。
- **初始化**：`bnn_kernel_init_cpu()` 幂等；同时挂了 GCC/Clang 的
  `__attribute__((constructor))`，Rust 侧仍会显式调用一次以保证顺序。
- **汇编替换点**：`bits_*.c` 中的 SIMD 内联函数即为可选的手写汇编落点
  （NASM/SSE、AVX2、ARM NEON `.S`），函数表接口不变。

---

## 5. 构建、测试、基准

```bash
cd BNNmiaofrs/InferenceFramework

make            # libbnn_infer.a + 三个测试 + 基准
make test       # test_kernel / test_layers / test_model
make bench      # 点积 Gbit/s、卷积 GMAC/s
make ARCH32=1   # i686 交叉构建（-m32）
make ARM=1 CC=aarch64-linux-gnu-gcc   # ARM 构建（需交叉工具链）

# 消毒器（本机 ASan 因地址空间受限不可用，UBSan 可跑）
make clean && make CFLAGS="-O1 -g -std=c11 -Wall -Wextra -fsanitize=undefined -fno-sanitize-recover=all" test
```

### 实测（AMD Ryzen 5 PRO 5650U，x64 / AVX2，gcc 16）

| 场景 | 数值 |
| --- | --- |
| `binary_dot` 4096 bit | **272 Gbit/s**（15.0 ns/次） |
| `binary_dot` 65536 bit | **341 Gbit/s** |
| `conv2d` 64×32×32 → 64，3×3 pad1 | **19.2 GMAC/s** |
| `conv2d` 128×16×16 → 64，3×3 pad1 | **35.9 GMAC/s** |
| `ternary_dot` 4096 位（AVX2） | **143 Gop/s** |
| `ternary_dot` 65536 位（AVX2） | **158 Gop/s** |
| 经 Rust FFI（`bnn bench`） | 200.8 Gbit/s（Rust 参考内核为 103 Gbit/s） |
| **BitNet 2B-4T 端到端**（6 线程，P0+P1+P2 优化后） | 质量优先默认 **int4 lm_head：27.9–28.0 tok/s**（35.7 ms/token：base-3 三值线性 25.1 + int4 lm_head 10.0 + f16 注意力 0.6 + 其他 0.4；质量保留 PPL 99.1%）；速度优先 `BNN_LM_MODE=2`：**30.7–31.0 tok/s**（32.2–32.6 ms；质量保留 PPL 96.3%，单段最差 93.7%，见 §8.1.4）；prefill 46 token 338–405 ms；模型加载 0.13–0.19 s |

### 验证覆盖

- `test_kernel`（253 项）：打包往返、已知点积、跨字（130 位）、1 位边界、
  popcount 部分字、GEMM 行主序、**当前 ISA 与标量参考在 11 组位宽上逐值一致**。
- `test_layers`（357 项）：dense / conv2d（含 `in_c=70` 幻影位、`pad=0/1`、stride 1）
  与三重循环朴素实现逐值对照；maxpool、flatten、图串联（conv→flatten→dense）。
- `test_model`（52 项）：BNN1 往返与推理一致、BNN1 拒绝非 DENSE 图、
  BNN2 往返（层类型/形状/权重/输出）、截断与错误魔数被拒绝。
- `test_ternary`（58 项）：双位平面打包、已知/随机三值点积（含跨字与尾位）、
  BitNet 量化规则与重构误差、三值 GEMM 行主序。
- `test_llm`（145 项）：三值 qlinear 与非 32 倍数输入维参考实现逐值一致；1 MiB 权重
  触发 4 线程与单线程结果逐位一致；BF16/int8/int4/int2/int3 lm_head 点积对照（argmax 一致）；
  **int4/int2/int3 分组量化 + top-K BF16 重排**（argmax 精确一致）；
  **base-3 5-trit 打包内核**（小矩阵含 padding、单/多/批量与 2-bit 内核逐位一致）；
  `qlinear_multi` / `qlinear_batch_multi` 与逐矩阵调用逐位一致（多线程同）；
  本地模型存在时校验 inspect 的 542 张量统计、单 token 前向确定性（reset 后逐值一致）、
  **prefill(7 token) 与逐个 step 的 logits 逐位一致**、20 组提示的 lm_head 保真
  （argmax 逐位精确一致 20/20）。离线 `.bnnllm` 与 safetensors 两路径均通过（`BNN_NO_OFFLINE=1` 强制后者）。
- 全部用例在 **UBSan** 下无告警（含 llm 模块）；i686 32 位仅验证编译通过（环境限制见 §8）。

---

## 6. 测试模型库（`models/`）

> 注：`models/` 目录已按要求清理；需要时 `bnn model zoo models` 可一键重建（确定性，逐字节一致）。

`bnn model zoo` 生成 5 个模型，权重为**确定性伪随机**（固定种子，
两次生成哈希一致），仅用于结构校验、端到端回归与性能基准，**不代表真实精度**。
真实预训练权重需 TrainingFramework 的 STE 训练后导出。

| 文件 | 格式 | 大小 | 结构 |
| --- | --- | --- | --- |
| `dense_tiny.bnn` | BNN1 | 63 B | 4→2，全 +1 权重，logits 已知（[1,1,1,1] → 2.0） |
| `mlp_mnist.bnn` | BNN1 | 54.7 KiB | 784→512→10，784 非 64 倍数（覆盖尾位掩码） |
| `mlp_deep.bnn` | BNN1 | 35.5 KiB | 1024→256→64→10，连续两层 `sign_out` |
| `lenet_bnn.bnn2` | BNN2 | 1.58 MiB | 1×28×28 → conv128 → pool → conv256 → pool → flatten → 1024 → 10 |
| `conv_stack.bnn2` | BNN2 | 272 KiB | conv(`sign_out=0`) → binarize → conv → pool → flatten → dense×2 |

```bash
bnn model zoo models                 # 重新生成（幂等）+ 刷新 models/manifest.md
bnn model inspect models/lenet_bnn.bnn2
bnn model bench models/lenet_bnn.bnn2 20
bnn infer models/mlp_mnist.bnn "1,-1,1,..."        # BNN1：Rust 引擎
bnn infer-native models/mlp_mnist.bnn "1,-1,1,..." # BNN1：C 图执行器（两条路径应一致）
```

单线程实测（x64 / AVX2，C 图执行器）：

| 模型 | 单次推理 | 吞吐 |
| --- | --- | --- |
| `mlp_mnist.bnn`（784→512→10） | 0.004 ms | 27.4 万次/秒 |
| `mlp_deep.bnn`（1024→256→64→10） | 0.003 ms | 37.2 万次/秒 |
| `conv_stack.bnn2`（256 输入，2 卷积） | 1.61 ms | 623 次/秒 |
| `lenet_bnn.bnn2`（LeNet-BNN，784 输入） | 4.89 ms | 204 次/秒 |

LeNet 的 4.89 ms 里，两次卷积各约 90 万个 64 位点积、`fc1` 20 万个，
按实测 ~2.4 ns/次计算正好吻合——说明当前瓶颈是**逐点积的调用开销**，
即「8. 已知限制」中的卷积分块与多输出累加要解决的问题。

---

## 7. 与 Rust 调用层的对接

`../crates/bnn-native`：

1. `build.rs` 用系统 `cc`/`ar`（**不引入 cc/cmake crate**）把 `src/*.c` 编译为
   `libbnn_infer.a` 并声明链接参数；工具链缺失时打印告警、退化为桩，workspace 仍可编译。
2. `bnn_native::register()` 把 4 个 ABI 函数注册进 `bnn_core::ffi`。
3. `bnn_native::NativeModel` 由 **C 侧图执行器**加载 `.bnn` 并推理，
   用于与 Rust 引擎交叉验证同一模型的输出。

CLI 验证命令（工作区根目录）：

```bash
cargo build --release
../target/release/bnn info                     # 显示框架构建状态与 ISA
../target/release/bnn verify                   # 原生 vs Rust 参考内核一致性
../target/release/bnn model make /tmp/demo.bnn
../target/release/bnn infer /tmp/demo.bnn "1,-1,1,-1"          # Rust 引擎
../target/release/bnn infer-native /tmp/demo.bnn "1,-1,1,-1"   # C 框架加载执行
```

两条路径对同一模型给出相同 logits，构成「模型格式 + 位运算 + 图执行」的三重交叉验证。

---

## 8. 已知限制与后续路线

| 项 | 现状 | 后续 |
| --- | --- | --- |
| 并行 | CNN 图执行器仍单线程；LLM 模块已有持久 pthread 线程池（按打包行/词表行分块） | 图执行器接入同一线程池 |
| 卷积 | 逐 (oc, oy, ox, ky, kx) 直接点积 | 通道组分块 + 权重常量驻留寄存器、多输出累加 |
| i686 | 已编译验证；**本机 32 位运行库损坏，未能执行**（`gcc -m32` 的 hello-world 同样段错误） | 在正常 32 位环境或容器中跑 `make ARCH32=1 test` |
| ARM | 代码按 `__aarch64__`/`__ARM_NEON` 守卫，写法兼容 armv7 | 需 `aarch64-linux-gnu-gcc` 交叉编译 + qemu 验证 |
| 汇编 | SIMD 目前为 intrinsics | 热内核可替换为 `.S`（SSE/AVX2/NEON），ABI 不变 |
| 模型容器 | BNN1（DENSE）/ BNN2（全层） | BNN2 稳定化 + 版本兼容策略 |
| 量化输出 | 仅二值前向 | 与 `TrainingFramework` 的 BN/缩放折叠对齐 |
| 三值权重 | 内核已就绪（点积/GEMM/量化）；BitNet 2B-4T 端到端已跑通（见 §8.1） | 性能优化见 §8.1 后续 |

### 8.1 BitNet b1.58-2B-4T：本框架端到端跑通（2026-12-16）

不依赖 llama.cpp，纯 CPU + C 内核 + Rust 编排（分词/采样/CLI）。权重来自
`../../Deps/x86_64/models/bitnet-b1.58-2B-4T/` 官方 safetensors（1.18 GB，542 张量）：

| 里程碑 | 状态 | 说明 |
| --- | --- | --- |
| M1 三值内核 | ✅ | `ternary.c`：双位平面点积/GEMM/BitNet 量化（58 项测试） |
| M2 权重装载 + 基础算子 | ✅ | `llm/safetensors.c` mmap 解析；`llm/qlinear.c` W1A8 三值线性；RMSNorm / RoPE / relu2 |
| M3 Transformer + 生成 | ✅ | GQA(20/5) 因果注意力 + KV cache（f32）+ tied lm_head（BF16 行点积）；Rust `../crates/bnn-llm` 的 LLaMA-3 BPE 分词 + 采样器 + CLI |
| M4 性能 | ✅ | P0+P1+P2 优化：decode 12.3 → 18.4 → 23.5 → **30.7–31.0 tok/s**（6 线程，远超 llama.cpp 18.25，达成 30 tok/s 目标）；prefill 46 token 3.59 s → 0.44 s → **0.34–0.36 s**（接近 llama.cpp 329 ms）；模型加载 0.95 s → **0.13–0.16 s**（见 §8.1.3） |

实现要点：
- **权重格式**：`[out, in]` 打包为 U8 `[out/4, in]`，字节内 4 个 2-bit 码（低比特在前）
  对应逻辑行 `r + k·R`，码 `0/1/2 → -1/0/+1`。解包累加恒等式：`Σ W·x = Σ code·x − Σ x`，
  AVX2 用 `vpshufb` 免查表移位拆 4 个平面 + `vpmaddubsw`/`vpmaddwd`，一次处理 4 个输出行。
- **W1A8 线性**：`s = 127/max|x|`（下限 1e-5），`x_q = clamp(lrint(x·s), -128, 127)`，
  `y = weight_scale · (W·x_q) / s`，与 `transformers/integrations/bitnet.py` 一致。
- **网络细节**：`attn_sub_norm` 在注意力拼接后、`o_proj` 前；`ffn_sub_norm` 在
  `relu2(gate)*up` 后、`down_proj` 前；RoPE rotate-half θ=5e5；GQA 4:1；tied lm_head。
- **多线程**：持久 pthread 池（主线程参与），qlinear 按打包行、lm_head 按词表行分块。

### 8.1.1 二次优化（2026-12-16 下午，依据 llama.cpp 对比结论）

第一轮（vs llama.cpp 6 线程）暴露三个缺点，逐项修复：

| 缺点（第一轮） | 优化 | 效果 |
| --- | --- | --- |
| lm_head 读 657 MB BF16 | 加载时把 embedding 逐行量化成 **int8 + per-row scale**（328 MB），语义 `w*x = |w|·(x·sign(w))`，AVX2 `vpmaddubsw` 点积；权重 64B 对齐 | lm_head 39.4 → **18.8 ms**/token |
| 逐 token prefill、且每个提示 token 都算 lm_head | 新增 **`bnn_llm_prefill`**：最多 64 token/批；**2-token 复用打包权重的批量 qlinear**（权重一次读取服务两 token，行常驻 L1）；**中间 token 跳过 lm_head**；短 attention 全部走 KV | prefill 46 token 3.59 s → **0.44 s**（8.1×） |
| 三值权重 mmap 起始偏移 mod 64 = 52，32B 向量跨 cache line；注意力/归一化标量 | 权重装入 64B 对齐副本（行字节 2560/6912 均为 64 倍数，行行对齐）+ 预取；注意力与 RMSNorm AVX2 化 | qlinear 35.8 → **33.5 ms**；注意力 4.3 → **1.5 ms**；其他 0.7 → **0.4 ms** |

使用（CLI 在 `bnn-cli`，编排由 Rust 完成）：
```bash
../target/release/bnn llm-inspect                # 542 张量核对 / 打包检验 / 分词器
../target/release/bnn llm-bench --threads 6      # 延迟与分段耗时（含 prefill 分解）
../target/release/bnn llm-gen --prompt "The capital of France is" --max-new 64
../target/release/bnn llm-chat --threads 6       # 多轮对话（KV cache 复用 + 增量 prefill）
```

滑动窗口 KV 上下文开关（连续滑动上下文 vs 无跨上下文）：

- `--window N`（`llm-gen` / `llm-bench`）或环境变量 `BNN_CTX_WINDOW=N`：`N=0`（默认）关闭 = 完整上下文
  （pos 须 < ctx，“无跨上下文”）；`N>0` 启用连续滑动窗口（只读最近 N 个 token，pos 可连续超过 ctx，
  上限 max_pos，KV 按 `pos % ctx` 环形复用；N 钳制到 ctx）。C API：`bnn_llm_set_window` / `bnn_llm_get_window`。
- `examples/ppl.rs --context cold|sliding`：`cold`（默认）无跨上下文（每 ctx 个 token 冷块重置，块首 BOS，
  只计后半段）；`sliding` 连续滑动上下文（整条 token 流连续喂入、窗口 = ctx，窗口满后逐 token 计分）。

**最终实测**（Ryzen 5 PRO 5650U，6 核 12 线程；提示 46 token / 生成 64 token；ctx 1024、f32 KV）：

| 线程 | 自研 decode | llama.cpp tg64 | 自研 prefill(46) | llama.cpp pp46 |
| --- | --- | --- | --- | --- |
| 4 | 18.86 tok/s | 18.22 | 87.3 tok/s | 107.2 |
| **6** | **18.41 tok/s**（54.3 ms/tok） | **18.25** | **103.8 tok/s**（443 ms） | **139.7**（329 ms） |
| 8 | 18.44 | 18.06 | 96.6 | 137.3 |
| 12 | 17.28 | 12.30 | 110.0 | 120.6 |

6 线程单 token 54.3 ms 拆解：三值线性 33.5 ms（521 MB → 15.6 GB/s）、int8 lm_head 18.8 ms
（328 MB → 17.4 GB/s）、注意力 1.5 ms、其他 0.4 ms。合计访存 **0.851 GB/token**（llama.cpp
0.896 GB），有效带宽 15.7 GB/s（llama.cpp 16.4 GB/s）→ **decode 已追平/略胜**（18.41 vs 18.25）。
prefill 仍慢 1.35×：瓶颈在批量 qlinear（46 token 均摊 9.6 ms/token，实测 ~252 GMAC/s；
llama.cpp 批处理 GEMM 约 280+ GMAC/s），继续优化需更宽的 token 分块/手写 GEMM microkernel。

正确性侧证：`prefill(7 token)` 与逐个 `step` 的 logits **逐位一致（差异 0）**；int8 lm_head
对照 BF16 参考 argmax 一致、误差 < 0.6% max_abs；贪心续写
`"The capital of France is"` → `"Paris. Paris is a city that is known for its rich history,
culture, and architecture. It is also a city that is known for its famous landmarks..."`；
多轮 `"And of Germany?"` → `"The capital of Germany is Berlin."`。

### 8.1.2 三轮优化：v1.3（P0-A int4 lm_head + P0-B 自旋栅栏/调用合并，2026-12-16 晚）

依据 `../../AI-BNN任务书/BitNet-加速方案与硬件极限评估.md`（实测内存读带宽上限 17.5–18.8 GB/s，
0.851 GB/token 天花板 21.1 tok/s → 必须减少每 token 字节数）：

| 优化 | 做法 | 效果 |
| --- | --- | --- |
| **P0-A int4 lm_head + 重排** | 加载时把 BF16 embedding 按 128 列一组量化成对称 int4（码=q+8，奇偶 nibble 打包，164.2 MB）+ 每组 f32 scale（20 组/行，10.3 MB）；AVX2 将 x 拆奇偶两路，`and/srli` 拆 nibble 直接 `vpmaddubsw`；每组减 `8·Σxq` 乘组 scale。粗排全词表后取 **top-128**，从原 BF16 mmap 重算精确点积覆盖 | lm_head 19.96 → **10.0 ms**（174.5 MB → 17.5 GB/s）；内存占用 -154 MB；20 组提示 argmax 与精确 BF16 **逐位一致 20/20** |
| **P0-B 自旋栅栏** | 线程池改混合自旋：worker 先 `pause` 忙等 4000 次（≈40–100 µs），超时才进 condvar；主线程用 `seq/remaining` 原子计数同步。空任务栅栏 6 线程 11.6 → **0.48 µs**（×121 次 = 0.06 ms，原 ×210 次 = 2.43 ms） | decode 省 ~2.3 ms |
| **P0-B 调用合并** | `llm_qlinear_multi` / `llm_qlinear_batch_multi`：q/k/v、gate/up 共享同一输入的矩阵合并为一次池调度，输入量化只做一次，每层栅栏 7 → 4 次；prefill 同时受益（3+2 次批量调用 → 2 次） | 三值线性 35.7 → **30.6 ms**（521 MB → 17.0 GB/s，接近流式读上限）；prefill 534.6 → **408 ms**（46 token，6 线程） |
| 线程数复扫 | 3/4/5/6 线程：decode 23.99 / 23.68 / 23.46 / 23.29 tok/s；prefill 560 / 486 / 451 / 409 ms | 默认仍取 6（prefill 快 16%，decode 仅差 1.5%） |

**最终实测**（同一机器慢态，提示 46 token / 生成 64 token，ctx 1024）：

| 线程 | 优化前 decode | 优化后 decode | 优化前 prefill(46) | 优化后 prefill(46) |
| --- | --- | --- | --- | --- |
| 4 | 18.86 tok/s | **23.6–23.7 tok/s** | 486–526 ms | 478–486 ms |
| **6** | 18.41 tok/s | **23.2–23.5 tok/s** | 443–535 ms | **408–415 ms** |

6 线程单 token 42.9 ms 拆解：三值线性 30.6 ms（521 MB → 17.0 GB/s）、int4 lm_head 10.0 ms
（174.5 MB → 17.5 GB/s）、注意力 1.8 ms、其他 0.4 ms；合计访存 **0.696 GB/token**，
有效带宽 16.2 GB/s（流式读上限 18.8 GB/s 的 86%），相对 0.696 GB 的理论天花板 37 ms 留 14% 余量。
贪心输出与优化前**逐字一致**（`"The Eiffel Tower is one of the most famous landmarks in Paris..."`）；
prefill(7) 与逐 step 仍**逐位一致**；C 测试 123 项全通过，UBSan 无告警，i686 编译通过。

注：本机存在任务书所述快/慢两态（±10–20%）：上表为一般状态；负载高/降频的慢态下复测为
6 线程 **21.0–21.9 tok/s**（45.6–47.7 ms/token）、4 线程 21.9 tok/s、prefill 451–520 ms，仍高于
v1.3 验收线（慢态 6 线程 ≥21.5 取一般状态读数，最好观测 23.5）。

基准工具：`./build/bench_pool`（栅栏延迟）、`./build/bench_membw`（流式带宽）。
采集命令：`../target/release/bnn llm-bench --threads 6 --steps 64 --prompt "..."`。

### 8.1.3 四轮/五轮优化：v1.4（P1）+ v2.0（P2），目标 30 tok/s（2026-12-16 晚）

| 优化 | 做法 | 效果 |
| --- | --- | --- |
| **P1-A prefill 并行化** | 批内 input_layernorm / RoPE+KV 写 / 因果注意力 / attn_sub_norm / 残差+post_norm / relu2+ffn_sub_norm / 残差 按 token 跨步切分给线程池（注意力每个 token 独立 scores 缓冲）；KV cache 页在加载期预触（否则首 prefill 多线程写 KV 触发 THP 零页锁竞争，36 ms vs 串行 9 ms） | prefill other 22→~10 ms、attn 23→5.7 ms |
| **P1-A 批量线性指令精简** | 2-bit 与 base-3 批量/单 token 内核改为 int16 块累加 maddubs（每 32 chunk 折算 int32；s16 上界 32×512=16384 不溢出） | 指令数 -30%，prefill 408→**360 ms**（低负载） |
| **P1-B 线程亲和性** | Linux 读 sysfs topology，主线程+worker 各绑一个物理核（`BNN_NO_AFFINITY=1` 可关）；预取距离/T0/NTA 与 MAP_POPULATE 实测均变慢已回退 | 避免调度迁移与 SMT 同核冲突 |
| **P2-A base-3 三值压缩** | 5 trit/字节（3^5=243，1.6 bit/权重），每行 `M=align32(ceil(in/5))` 字节；打包时按 `col=k·M+m` 重排列，使 AVX2 解码 chunk 的 vpackuswb lane 恰好对应连续激活 digit 流；mulhi(21846) 逐 digit 解码；单 token 内联逐 digit madd + 4-token 批量内核（权重行解码一次到 L1 缓冲，4 token 共享读取）；2-bit→base-3 加载期并行转换 | 三值权重 521→**418.8 MB**（-102 MB）；与 2-bit 内核**逐位一致**；三值线性 30.6→**25.1 ms** |
| **P2-A int2 lm_head** | 2 bit/权重（隐藏 2560 → 10 组 ×256 列，Lloyd-Max 高斯 4 级：U∈{0,11,20,31}，连续 2-bit 打包，按列 mod 4 拆 4 路激活流），粗排后 **top-1024 精确 BF16 重排并行化** | 权重 174.5→**87.2 MB**；lm_head 10.0→**6.0 ms**；20 组真实隐藏态 argmax **20/20 精确**（top-64 命中 97.3%；`BNN_LM_MODE=4` 回退 int4） |
| **P2-B f16 KV + 并行注意力** | KV cache f32→f16（F16C 向量转换，标量回退）；decode 注意力按 head 切分给线程池 + FMA/F16C 内核，V 累加改为分块寄存器驻留 | KV 读字节减半；注意力 1.8→**0.6 ms** |
| **P2-B 离线格式 .bnnllm** | `bnn llm-convert [--lm-mode 2|4]` 一次性生成（header+embed BF16+norm f32+30 层 base-3 权重/scale+lm_head 量化表，64B 对齐）；加载 mmap 后只把 500 MB 热权重并行复制到 THP 堆（比文件 4 KB 页少 TLB miss），embed 留在 mmap | 模型加载 0.95 s → **0.13–0.16 s**（≤200 ms）；`BNN_NO_OFFLINE=1` 回退 safetensors |

**最终实测**（6 线程，46 token 提示 / 64 token 生成，ctx 1024，低外部负载状态）：

| 指标 | P0 后（§8.1.2） | P1+P2 后 |
| --- | --- | --- |
| decode | 23.2–23.5 tok/s（42.9 ms） | **30.7–31.0 tok/s**（32.2–32.6 ms） |
| └ 三值线性 | 30.6 ms（521 MB，2-bit） | **25.1 ms**（418.8 MB，base-3） |
| └ lm_head | 10.0 ms（174.5 MB，int4） | **6.0 ms**（87.2 MB，int2+重排） |
| └ 注意力 | 1.8 ms（f32 KV，单线程） | **0.6 ms**（f16 KV，按 head 并行） |
| └ 其他 | 0.4 ms | 0.4 ms |
| 每 token 访存 / 有效带宽 | 696 MB / 16.2 GB/s | **516 MB / 16.0 GB/s** |
| prefill(46) | 408–415 ms | **338–365 ms**（低负载，≤380 目标达成；外部负载高时 390–450） |
| 模型加载 | 0.47–0.58 s | **0.13–0.16 s** |

- 观测量子：`prefill(7) vs step` logits 逐位一致；base-3 vs 2-bit 内核逐位一致；int2 lm_head argmax
  20/20 精确；贪心输出 `"The Eiffel Tower is one of the most famous landmarks in Paris..."`
  （f16 KV 使约第 50 token 数值实现与 f32 KV 分叉为 `"...around the world. The Louvre Museum..."`，
  语义一致；int4 lm_head 对照同文本，说明差异来自 f16 KV 而非 int2 head）；采样生成连贯。
- 测试：C `test_llm` 141 项、全套 `make test` 通过；UBSan 无告警；`make ARCH32=1` 编译通过；
  Rust 测试通过。两套加载路径（`.bnnllm` 与 `BNN_NO_OFFLINE=1` legacy）均通过。
- 环境开关：`BNN_LM_MODE=4`（lm_head 回退 int4）、`BNN_NO_OFFLINE=1`（忽略 .bnnllm）、
  `BNN_NO_AFFINITY=1`（关闭物理核绑定）。
- 未做备选（P3，评估见任务书）：n-gram 推测解码（需批量 lm_head 内核 + KV 回滚，接受率场景相关）、
  多请求批处理（服务端聚合吞吐，不降单流延迟）。
### 8.1.4 质量回归评估与默认回退（2026-12-16 晚）

三段自然文本（法国/巴黎 194 token、计算机/BNN 184 token、天空为什么蓝 121 token；共 499 个
teacher-forced 评分 token，含 BOS，ctx 512）上对比 **精确 BF16 lm_head + f32 KV** 基线：

| 配置 | 综合 PPL（相对基线保留） | 单段最差 PPL 保留 | top-1 一致率 | 6 线程 decode |
| --- | --- | --- | --- | --- |
| 基线：exact BF16 lm_head + f32 KV | 6.6585（100%） | — | 100% | 15.1 tok/s |
| int2 + f16 KV（原默认） | 6.9168（**96.27%**） | 93.72%（文本 2） | 97.62% | **30.7–31.0** |
| int3 + f16 KV（新增可选中档） | 6.8804（96.77%） | 93.4%（文本 2） | 97.62% | 29.5–29.9 |
| int4 + f16 KV（**现默认**） | 6.7183（**99.11%**） | 98.03%（文本 2） | 97.62% | 27.9–28.0 |
| f16 KV 单独（exact head） | 99.4–99.5% | — | 96.7–98.5% | — |

- 结论：int2 lm_head 的 2-bit 尾部 logits 噪声使少数低概率目标 token 的 NLL 变差，综合保留
  96.3%（≥95%），但单段最差 93.7%（<95%）；按“剩余不足 95% 则回退”的准则 **默认回退到 int4**
  （PPL 保留 99.1%、最差 98.0%，代价是 decode 31.0→28.0 tok/s）。`BNN_LM_MODE=2` 可切回
  int2（31 tok/s）；`BNN_LM_MODE=3` 为 3-bit 折中（29.8 tok/s，lm_head 7.8–8.0 ms）；
  `BNN_LM_MODE=0` 为精确 BF16 lm_head；`BNN_KV_F32=1` 回退 f32 KV（注意力 0.6→2.2 ms，
  尚未并行化 f32 路径）。离线文件已按 lm_mode=4 重新生成（1.19 GB）。
- int3 实现：2-bit 低位平面 32B + 1-bit 高位平面 16B / 128 列（4 个 u32，第 k 个 word
  第 j 位 = 列 4j+k 高位），8 级对称电平 U∈{0,6,10,14,17,21,25,31}；AVX2 用
  `vpsrlvd + ×0x00204081` 把 u32 展开为 32 个 0/1 字节再合成 3-bit code，pshufb 查表后
  maddubs；top-256 BF16 精确重排。

测试：C 端 **779 项**（新增 test_llm 共 59 项）+ UBSan 通过；Rust 26 项通过。

后续优化已做量化评估与排名，见 `../../AI-BNN任务书/BitNet-加速方案与硬件极限评估.md`：
本机内存读带宽上限实测 17.5–18.8 GB/s，当前每 token 读 0.851 GB → 不降字节的理论天花板 21.1 tok/s；
**P0-A int4 lm_head + top-K BF16 重排**（0.687 GB）可稳过 20 tok/s（预计 22–24），
其次是 P0-B 自旋栅栏/调用合并、P1-A prefill 4-token 分块与批内并行。

### 8.1.5 内存优化与泄漏验证（2026-12-17）

详细报告见 `../../AI-BNN任务书/内存优化与同类框架对比评测报告-2026-12-17.md`。核心改动（默认开启，均可 env 回退）：

| 问题根因 | 优化 | 效果（实测 RSS/峰值） | 回退开关 |
| --- | --- | --- | --- |
| 离线热权重（562.5 MiB）复制到 THP 堆后源 mmap 页未回收（双份常驻） | 按文件偏移排序 ≤16 MiB 分块复制，逐块 `madvise(MADV_DONTNEED)` 释放已复制源页 | 加载后文件 RSS 565.8→3.6 MiB；常驻 1241→659 MiB（仅此项） | `BNN_NO_MMAP_RELEASE=1`、`BNN_COPY_CHUNK_MB=N` |
| KV cache 整块 75 MiB 预触 | `MADV_NOHUGEPAGE` + 只预触前 128 位置（≈9.4 MiB），其余按需 4K 分页 | 常驻 659→594.4 MiB；长上下文按使用量增长，写满仍上限 75 MiB | `BNN_KV_LAZY=0`、`BNN_KV_PRETOUCH_TOKENS=0` |
| embed BF16 mmap 页随生成累积（128 token +182.6 MiB） | 每 16 次 lm_head 对 embed 范围 `madvise(DONTNEED)`（page cache 保留，minor fault） | 128 token 结束 RSS 774→604 MiB、峰值 774→662 MiB；300 token 峰值 679 MiB | `BNN_EMBED_TRIM_EVERY=0/1/N` |
| 分词器重复存 vocab/id_to_token/merges 原始字符串 | 解析时直接转 ID 对、按实际容量建表、只保留一份字符串、`token_id` 惰性建表 | 分词器 56.8→22.6 MiB（峰值 80→43.5 MiB），加载耗时不变 | — |

- 总会话：加载常驻 **1241.3→594.7 MiB（-52.1%）**，32 token 峰值 **1324.9→662 MiB**，
  300 token 峰值 **1481→679 MiB**，卸载 `--trim` 后 4.3 MiB；无真实泄漏（3 cycle 平台稳定、FD 无增长）。
- 性能/精度：同 session 配对 decode/prefill 在宿主噪声内无系统退化；3 段贪心输出逐字符不变；
  C 779 项 + Rust 26 项测试全过；模型加载增加约 6 ms 内核回收页表开销（不影响推理吞吐/延迟）。
- 复现入口：`bnn llm-mem --steps 300 --cycles 1`（分阶段 RSS/HWM/FD）、
  `bnn llm-mem --cycles 3 --trim`（泄漏/回收验证）。

---

*推理框架 · 2026-12-14 · 更新 2026-12-17（BitNet 2B-4T 端到端 + P0/P1/P2 优化 + 内存优化；默认 int4 质量优先，int2 可选 31 tok/s） · 纯 CPU / C + SIMD / x64 · arm · x86*
