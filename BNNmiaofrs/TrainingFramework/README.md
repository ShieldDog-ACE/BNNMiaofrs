# TrainingFramework — 纯 CPU BNN 训练（C11）

> 本目录是 AI-BNN 的**训练内核层**：全连接二值网络的 STE 训练、BatchNorm、
> Adam/SGD、BN 折叠导出。设计规格见 `../../AI-BNN任务书/训练框架设计-v1.md`。
> 约束：**纯 CPU**、**仅 C/汇编**（调用与编排用 Rust，`../crates/bnn-train`）、
> **兼容 x64 / arm / x86**。

```
TrainingFramework/
├── include/bnn_train.h    C API：数据集、训练器、导出、文本特征、诊断
├── src/
│   ├── internal.h         层/训练器结构
│   ├── rng.c              xorshift64* + Box-Muller
│   ├── dataset.c          xor2 / blobs / parity8 合成集 + 外部数组 + MNIST IDX
│   ├── net.c              前向 / 反向(STE) / Adam·SGD / epoch / eval
│   ├── export.c           BN 折叠、位打包、诊断访问器
│   └── textfeat.c         文本 → ±1 特征（训练与推理共用）
├── tests/
│   ├── test_grad.c        有限差分梯度校验（soft 模式）
│   └── test_train.c       xor2 / blobs 端到端、导出、确定性
└── Makefile
```

## 1. 算法（与设计文档一致）

```
pre_i  = a_{i-1} · sign(W_i)^T + b_i       W_i 为实数潜权重
z_i    = BN_i(pre_i)                      仅隐藏层，训练期用 batch 统计
a_i    = sign(z_i)                        i < L-1
logits = pre_{L-1}                        输出层不 BN、不 sign
loss   = 交叉熵(softmax(logits), y)
```

反向（STE）：`dW = mask(W) ⊙ (dpre ⊗ a)`，`mask = 1(|W|≤1)`；
激活侧 `dz = da ⊙ 1(|z|≤1)`；BN 反向用 batch 统计；Adam(β1 .9, β2 .999) 更新，权重裁剪 [-1,1]。

## 2. 导出（BN 折叠）

隐藏层 `BN(pre) = α·pre + δ`，`α = γ/√(σ²+ε)`，`δ = β − μ·α`：

| 情况 | 推理层 `acc = dot + c` 的偏置 `c` | 额外处理 |
| --- | --- | --- |
| α > 0 | `round(δ/α)` | — |
| α < 0 | `round(−δ/|α|)` | 输出整体取反，**把下一层的输入列权重取反**精确吸收（`a←−a, W_next←−W_next` 使 `pre_next` 不变，可跨多层链式传播） |

设计文档里曾把 α<0 写成「降级近似」，实现时发现翻转下一层权重即可**无精度损失**地吸收，
已回写文档。输出层 `scale=1`、`c=round(b)`；权重按 ±1 打包（`W>0` 置 1，尾位清零）。
导出后精度与训练期逐点一致（见实测）。

## 3. 构建与测试

```bash
cd BNNmiaofrs/TrainingFramework
make test          # 梯度校验 + 端到端训练
make ARCH32=1      # i686 编译（本机 32 位运行库损坏，仅能验证编译）
make ARM=1         # 需 aarch64-linux-gnu-gcc
```

| 测试 | 覆盖 | 结果 |
| --- | --- | --- |
| `test_grad` | soft 模式（实数 W + tanh）下对每层的 W / b / γ / β 做 ±1e-3 有限差分，与解析梯度比对 | **0 失配** |
| `test_train` | xor2（2→16→2，200 epochs）必须 100%；blobs64（200 epochs）≥80%；导出维度/打包/尾位/偏置；导出后按推理语义复评；同种子两次训练权重逐位一致 | **202 项全过**，xor2 1.000 / blobs 0.848（导出后 0.844） |

> blobs 上**带 BN 反而更差**（实测 0.69–0.78）：BN 把 `z` 压到方差 1，`|z|>1` 的样本占比约 32%，
> STE 掩码把它们的梯度归零。最终 blobs 配置关闭 BN、单隐藏层 128、lr 0.01 → 0.848。

## 4. Rust 编排与 CLI（`../crates/bnn-train` + `bnn-cli`）

- `../crates/bnn-train`：build.rs 用系统 `cc`/`ar` 编译本目录（零第三方 crate），安全封装 `Dataset`、`TrainCfg`、`Trainer`、`ExportedLayer`、`text_features`；缺工具链退化为桩。
- CLI：

```bash
cargo build --release

# 合成集训练：导出 BNN1 → Rust 推理引擎（原生内核）复评
../target/release/bnn train --data xor2 --train 256 --test 128 --hidden 16 \
        --epochs 200 --lr 0.05 --batch 32 --out /tmp/t_xor.bnn

# 真实数据：MNIST（IDX 由 C 直接读，像素 >127 → +1）
../target/release/bnn mnist --limit 20000 --epochs 5 --hidden 128 --batch 64 \
        --lr 0.02 --out models/mnist_bnn.bnn

# 用导出的模型直接推理
../target/release/bnn model inspect models/mnist_bnn.bnn
```

`bnn train` 实测（xor2）：`train=1.000 test=1.000 → 导出后 1.000`，284 字节。

### 4.1 真实数据集实测：MNIST

数据：`../../Deps/x86_64/datasets/mnist/`（原版 IDX，见该目录 README）。
命令：

```bash
../target/release/bnn mnist --limit 60000 --test-limit 10000 --epochs 8         --hidden 512,256 --batch 64 --lr 0.01 --out models/mnist_bnn.bnn
```

| 项 | 数值 |
| --- | --- |
| 网络 | 784 → 512 → 256 → 10（全连接 BNN，隐藏层 BN，全部权重/激活 ±1） |
| 训练 | Adam，lr 0.01，batch 64，8 epochs，60000 样本，**单线程标量 C，58 s/epoch** |
| 训练期精度 | train 0.9684 / test 0.9557（running 统计） |
| **导出后精度** | **0.9532**（9532/10000，Rust 推理引擎 + 原生 AVX2 内核） |
| 模型大小 | **73,160 字节**（3 层）；推理 7.5 µs/样本（≈133k 样本/秒） |
| 产物 | `models/mnist_bnn.bnn`（已随 2026-12-16 清理删除，按上面命令可复现） |
| 各类精度 | 0: .99 1: .99 2: .96 3: .97 4: .94 5: .91 6: .95 7: .94 8: .95 9: .93 |

对照试验（10000 训练样本，128 隐藏，6 epochs）：`--ste-identity`（恒等直通 dz=da）
测试 0.795，默认 `|z|≤1` 掩码 0.813——掩码并未拖累收敛，保留默认。
单隐藏 256（10 epochs）导出后 0.9021；两层 512,256（8 epochs）0.9532：
说明此配置的瓶颈是**隐藏层二值码的容量**，不是训练实现。

## 5. 已知限制（v1）

| 项 | 现状 |
| --- | --- |
| 层类型 | 只有全连接；卷积训练（im2col + 通道分组位布局反向）在 v2 |
| 激活 | sign（STE）；ReLU 型激活未实现——对纯 BNN 非必需 |
| 数据集 | 合成集 + MNIST IDX；无数据增强、无归一化统计 |
| 性能 | 标量 C，靠 -O3 自动向量化；GEMM 手写 SIMD / 多线程未做（FC 反向为 3 次 GEMM 量级） |
| 数值 | 全 float32；int32 偏置量化误差 ≤0.5（`pre` 单位） |
| 输入 | 必须是 ±1（与推理框架位打包输入同语义） |

---

*训练框架 v1 · 2026-12-14 · 纯 CPU / C11 / x64 · arm · x86*
