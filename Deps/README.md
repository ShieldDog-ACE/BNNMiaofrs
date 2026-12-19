# Deps — 第三方依赖库 / Third-Party Dependencies

按架构环境分目录，**一个环境一个文件夹、一个库一个文件夹**：

| 目录 | 环境 | 目标三元组 |
| --- | --- | --- |
| `x86_64/` | x86 家族（x86-64 / i686 共用） | `x86_64-unknown-linux-gnu` / `i686-unknown-linux-gnu` |
| `arm/` | ARM64 / ARMv7 | `aarch64-unknown-linux-gnu` / `armv7-unknown-linux-gnueabihf` |

## 目录内容

| 库 | 说明 | 许可证 |
| --- | --- | --- |
| `dabnn/` | JD 二值 CNN 移动端推理框架（仅作参考/本地评测） | 见库内 `LICENSE` |
| `larq-compute-engine/` | TFLite 二值算子库（仅作参考） | 见库内 `LICENSE` |
| `t-mac/` | 低比特 LUT GEMM 参考源码 | 见库内 `LICENSE` |
| `eigen/` 3.4.0 | 线性代数模板库（dabnn 构建依赖） | 见 `COPYING.*` |
| `glog/` 0.4.0 | C++ 日志库（dabnn 构建依赖） | BSD-3-Clause |
| `flatbuffers/` 1.11.0 | 序列化库（dabnn 构建依赖） | Apache-2.0 |
| `googletest/` 1.18.0 | C++ 单元测试框架（dabnn 构建依赖） | BSD-3-Clause |

- 每个库保留原始 `LICENSE` / `COPYING` 与来源说明 `.source_info`（repo / commit / 版本）。
- `arm/` 为同一批库的源码副本，不含 x86 构建产物与 `.git`。
- **模型权重与数据集不随仓库分发**：BitNet b1.58-2B-4T 权重与分词器请自行准备到
  `Deps/x86_64/models/bitnet-b1.58-2B-4T/`；MNIST 数据集请在需要训练时放到 `Deps/x86_64/datasets/mnist/`。
  可用 `--model-dir DIR` 或 `BNN_DEPS_DIR` 覆盖路径。
- 自研 `BNNmiaofrs` 运行时不依赖上述任何第三方库（零第三方依赖、零 Python）；
  `InferenceFramework/llm/` C 源码由 `../BNNmiaofrs/InferenceFramework/Makefile` 与
  `../BNNmiaofrs/crates/bnn-llm/build.rs` 直接编译。
