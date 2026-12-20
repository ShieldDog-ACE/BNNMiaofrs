# Rust 调用层 / Rust Calling Layer

> 本目录是 AI-BNN 项目的 **Rust 调用层**，遵循 `../AI-BNN任务书/准则.md`：
> 纯 CPU、仅 C/C++/Rust/汇编、兼容 x64/arm/x86、调用层全部用 Rust（准则五）。
> 原先需要 Python 脚本完成的调用与编排工作，现全部由本 workspace 承担，项目内零 Python。

## 目录结构

```
AI-BNN/
├── Cargo.toml                    # workspace 根
├── crates/
│   ├── bnn-core/                 # 调用层核心库
│   │   ├── build.rs              # 架构检测（x64/arm/x86 → cfg + env）
│   │   ├── include/bnn_kernel.h  # C ABI 契约头文件（对接底层内核）
│   │   └── src/
│   │       ├── lib.rs            # crate 根与导出
│   │       ├── arch.rs           # 架构抽象与三元组映射
│   │       ├── bits.rs           # 位打包 / popcount / XNOR 点积
│   │       ├── kernel.rs         # 内核 trait + 原生/参考实现 + 分发
│   │       ├── ffi.rs            # FFI 函数表（注册式，无链接期依赖）
│   │       ├── engine.rs         # 推理会话与二值网络
│   │       ├── model.rs          # .bnn 模型序列化
│   │       └── error.rs          # 统一错误类型
│   ├── bnn-native/               # 推理框架（C 内核）的 Rust 绑定
│   │   ├── build.rs              # 用系统 cc/ar 编译 InferenceFramework，无第三方 crate
│   │   └── src/lib.rs            # register() 注册 KernelAbi；NativeModel 走 C 图执行器
│   ├── bnn-train/                # 训练框架（C 内核）的 Rust 绑定
│   │   ├── build.rs              # 编译 TrainingFramework（同上，零第三方 crate）
│   │   └── src/lib.rs            # Dataset / TrainCfg / Trainer / ExportedLayer / text_features
│   ├── bnn-llm/                  # BitNet b1.58 Transformer 推理绑定 + 分词/采样
│   │   ├── build.rs              # 编译 InferenceFramework/llm（零第三方 crate）
│   │   └── src/{lib.rs,tokenizer.rs}  # Llm/inspect/sample_logits；LLaMA-3 BPE
│   └── bnn-cli/                  # 命令行工具（替代 Python 脚本）
│       ├── src/main.rs
│       ├── src/chat.rs           # 训练框架的意图 demo
│       └── src/llm_cmd.rs        # llm-inspect / llm-bench / llm-mem / llm-gen / llm-chat
└── target/                       # 构建产物（bnn 可执行文件）
```

## 设计要点

1. **调用层与内核解耦**：所有计算经 `BnnKernel` trait 访问。
   - 原生内核：底层 C/C++/汇编实现 `include/bnn_kernel.h` 的函数，经 `ffi::register_kernel` 注入函数表。
   - 参考内核：纯 Rust 实现，在原生内核未注册时自动回退，保证全链路可运行、可测试。
2. **三架构分发**：`build.rs` 依据编译 TARGET 注入 `bnn_x64`/`bnn_arm`/`bnn_x86` cfg；
   `Arch` 提供三元组映射与 SIMD 位宽提示。popcount 由编译器按目标架构生成 POPCNT/NEON/软件回退。
3. **无第三方依赖**：仅用 Rust 标准库，`cargo build` 无需联网。
4. **零 Python**：CLI `bnn` 提供全部调用/编排命令。

## 使用

```bash
# 编译（release）
cargo build --release

# 测试（18 个单元测试）
cargo test

# 查看架构 / 内核 / ABI 信息
./target/release/bnn info

# 生成示例模型 -> 查看结构 -> 推理
./target/release/bnn model make /tmp/demo.bnn
./target/release/bnn model inspect /tmp/demo.bnn
./target/release/bnn model zoo models          # 生成 5 个测试模型 + manifest.md
./target/release/bnn model inspect models/lenet_bnn.bnn2
./target/release/bnn model bench models/lenet_bnn.bnn2 20
./target/release/bnn llm-inspect
./target/release/bnn llm-bench --threads 6
./target/release/bnn llm-mem --steps 32 --cycles 2 --trim   # 分阶段内存/泄漏验证
./target/release/bnn llm-gen --prompt "The capital of France is" --max-new 64
./target/release/bnn llm-chat --threads 6
./target/release/bnn infer /tmp/demo.bnn "1,-1,1,-1"

# 内置自测（推理 + 序列化往返）
./target/release/bnn selftest

# 内核性能基准
./target/release/bnn bench --bits 4096 --iters 20000

# 打印 C 内核 ABI 契约（交给底层 C/汇编实现者）
./target/release/bnn abi
```

## 对接底层 C/汇编内核（后续）

1. 按 `crates/bnn-core/include/bnn_kernel.h` 实现 4 个函数：`bnn_popcount`、`bnn_binary_dot`、
   `bnn_pack_signs`、`bnn_binary_gemm`（纯 CPU，x64/arm/x86 各自优化）。
2. 在程序启动时调用 `bnn_core::ffi::register_kernel(KernelAbi { ... })` 注册函数指针。
3. 之后 `InferenceSession` 自动走原生内核，无需改动调用层代码。

## 当前状态

- ✅ workspace 骨架、三架构检测
- ✅ bnn-core：位运算、内核分发、FFI 契约、推理引擎、模型格式、错误类型
- ✅ bnn-cli：info / model make|inspect|zoo|bench / infer / infer-native / verify / selftest / bench / abi /
  train / mnist / chat / **llm-inspect / llm-bench / llm-mem / llm-gen / llm-chat**
- ✅ `crates/bnn-train` + CLI `bnn train` / `bnn mnist` / `bnn chat`：训练 → 折叠导出 → Rust 引擎复评
- ✅ `crates/bnn-llm`：封装 `InferenceFramework/llm/`（三值 W1A8、KV cache、tied lm_head）+ LLaMA-3 BPE 分词 + 采样；
  端到端跑通 BitNet b1.58-2B-4T（30 层，1.18 GB），6 线程 **13.2 tok/s**（76 ms/token，内存带宽受限）
- ✅ `models/` 测试模型库：3 个 BNN1 + 2 个 BNN2（含 LeNet-BNN），权重确定性可复现
- ✅ `cargo test`：全部通过；`cargo build --release` 无警告
- ✅ **底层 C 内核已落地**（`InferenceFramework/`）：AVX2/SSSE3/POPCNT/NEON/SSE2-32 五条路径，
  CPUID + XCR0 运行时分发；`cargo build` 时由 `crates/bnn-native/build.rs` 用系统 cc/ar 编译链接
- ✅ 启动时自动注册原生内核，`bnn info` 显示 `bnn-infer-native / avx2`
- ✅ 实测（x64 AVX2）：C 内核 272 Gbit/s（4096 bit 点积），经 FFI 200 Gbit/s（Rust 参考 103 Gbit/s）
- ✅ 交叉验证：`bnn verify` 原生 vs 参考内核 8/8 一致；`bnn infer`（Rust 引擎）与
  `bnn infer-native`（C 图执行器）对同一 `.bnn` 输出相同 logits
- ✅ `TrainingFramework/` 已建并在 MNIST 验证（导出后 95.32%）；卷积训练留 v2；
  CNN 图执行器仍为单线程逐点卷积，LLM 模块已有 pthread 线程池

---

*调用层由 Rust 实现 · 2026-12-14 · 更新 2026-12-16*
