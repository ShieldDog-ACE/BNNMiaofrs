//! bnn — Rust 调用层命令行工具
//!
//! 替代原先需要 Python 脚本完成的调用/编排工作：
//!   bnn info              显示架构、内核、ABI 信息
//!   bnn model make        生成一个示例 .bnn 模型（用于演示/测试）
//!   bnn model inspect     查看模型结构（BNN1 / BNN2）
//!   bnn model zoo         生成测试模型库（5 个模型 + 清单）
//!   bnn infer <file.bnn> <±1序列> 加载模型并推理（输入 ±1 序列）
//!   bnn infer-native <file.bnn> <±1序列> 由 C 侧框架（InferenceFramework）加载并推理
//!   bnn verify            原生内核 vs Rust 参考内核 一致性验证
//!   bnn selftest          运行内置推理自测
//!   bnn bench             运行内核性能基准
//!   bnn abi               打印 C 内核 ABI 头文件契约
//!   bnn llm-inspect       检查 BitNet b1.58-2B-4T 权重与分词器
//!   bnn llm-bench         测自研框架运行 2B 模型的速度
//!   bnn llm-gen           原始文本补全（自研框架 + 本地 BitNet）
//!   bnn llm-chat          与本地 BitNet 2B 模型多轮对话

mod chat;
mod llm_cmd;

use bnn_core::arch::Arch;
use bnn_core::bits;
use bnn_core::engine::{BinaryLinear, BinaryNet, InferenceSession};
use bnn_core::kernel::{best_kernel_name, BnnKernel, NativeKernel, ReferenceKernel};
use bnn_core::model;
use std::env;
use std::fs;
use std::time::Instant;

fn usage() {
    eprintln!(
        "bnn — 纯 CPU BNN Rust 调用层 (v{})\n\
         用法:\n\
         \x20 bnn info                     显示架构 / 内核 / ABI 信息\n\
         \x20 bnn model make <file.bnn>    生成示例模型（4 输入 -> 2 输出）\n\
         \x20 bnn model inspect <file>     查看模型结构（BNN1 / BNN2）\n\
         \x20 bnn model zoo <目录>         生成测试模型库（5 个 + 清单）\n\
         \x20 bnn infer <file.bnn> <±1序列> 加载模型并推理\n\
         \x20 bnn infer-native <file> <±1序列> 由 C 侧推理框架加载并推理\n\
         \x20 bnn verify                   原生内核 vs Rust 参考内核一致性\n\
         \x20 bnn train --data <集> ...     用训练框架训练并导出 BNN1\n\
         \x20 bnn mnist [--limit N] ...     在真实 MNIST 上训练 BNN 并评估\n\
         \x20 bnn chat [--train]            与本地 BNN 意图模型对话\n\
         \x20 bnn selftest                运行内置推理自测\n\
         \x20 bnn bench [--bits N] [--iters N]  内核性能基准\n\
         \x20 bnn abi                      打印 C 内核 ABI 头文件契约\n\
         \x20 bnn llm-inspect [--model-dir D]  检查 BitNet 2B 权重/分词器\n\
         \x20 bnn llm-convert [--out F] [--lm-mode 2|3|4]  生成离线格式 .bnnllm（mmap 直读）\n\
         \x20 bnn llm-bench [--threads N] [--steps N]  测 BitNet 推理速度\n\
         \x20 bnn llm-mem [--steps N] [--cycles N] [--trim]  分阶段内存/泄漏验证\n\
         \x20 bnn llm-gen --prompt \"..\" [--max-new N] 原始补全\n\
         \x20 bnn llm-chat [--threads N] [--temp T]     多轮对话（自研推理框架）",
        bnn_core::VERSION
    );
}

fn cmd_info() {
    println!("BNN Rust 调用层 v{}", bnn_core::VERSION);
    println!("  目标架构      : {} ({})", Arch::TARGET, Arch::TARGET_TRIPLE);
    println!("  推荐三元组    : {}", Arch::TARGET.triple());
    println!("  SIMD 位宽提示 : {} bit", Arch::TARGET.simd_bits());
    println!("  活跃内核      : {}", best_kernel_name());
    println!(
        "  原生 C 内核   : {}",
        if bnn_core::ffi::has_native_kernel() {
            "已注册"
        } else {
            "未注册（使用 Rust 参考内核）"
        }
    );
    println!("  框架构建      : {}", if bnn_native::AVAILABLE { "已编译链接" } else { "桩模式" });
    if let Some(isa) = bnn_native::isa_name() {
        println!("  框架 ISA      : {isa}（ABI v{}）", bnn_native::abi_version());
    }
    println!("\n支持的架构:");
    for a in bnn_core::arch::all() {
        println!("  - {:3} -> {}", a.as_str(), a.triple());
    }
}

fn cmd_abi() {
    println!("{}", bnn_core::ffi::KERNEL_HEADER);
}

fn cmd_model_make(path: &str) -> Result<(), String> {
    let bytes = model::to_bytes(&make_selftest_net());
    fs::write(path, &bytes).map_err(|e| format!("写入失败: {e}"))?;
    println!("已生成示例模型: {path} ({} 字节)", bytes.len());
    Ok(())
}

fn cmd_model_inspect(path: &str) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("读取失败: {e}"))?;
    // BNN2 含卷积/池化，Rust 侧模型结构只认 DENSE；交给 C 侧统一格式化
    if bytes.len() >= 4 && &bytes[..4] == b"BNN2" {
        if bnn_native::AVAILABLE {
            println!("{}", bnn_native::model_summary(path)?);
            return Ok(());
        }
        return Err("BNN2 需要 bnn-native（C 图执行器）解析，当前为桩模式".into());
    }
    let net = model::from_bytes(&bytes).map_err(|e| e.to_string())?;
    println!("模型: {}", net.name);
    println!("层数: {}", net.layers.len());
    println!("{:<12} {:>10} {:>10} {:>10} {:>8}", "层", "in_bits", "out_dim", "weights", "sign_out");
    for (i, l) in net.layers.iter().enumerate() {
        println!(
            "{:<12} {:>10} {:>10} {:>10} {:>8}",
            format!("{}:{}", i, l.name),
            l.in_bits,
            l.out_dim,
            l.weights.len(),
            l.sign_out
        );
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 测试模型库（bnn model zoo）
// ---------------------------------------------------------------------------

/// 确定性伪随机权重生成器：同一 seed 永不改变输出，便于回归比对。
struct Gen {
    seed: u64,
}

impl Gen {
    fn new(seed: u64) -> Self {
        Self { seed }
    }

    fn next(&mut self) -> u64 {
        self.seed = self
            .seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.seed ^ (self.seed >> 31)
    }

    /// 行主序二值权重；每行尾部（不足 64 位的部分）清零，符合位约定。
    fn dense_weights(&mut self, in_bits: usize, out_dim: usize) -> Vec<u64> {
        let wper = bits::words_for(in_bits);
        let rem = in_bits % 64;
        let mut w: Vec<u64> = (0..wper * out_dim).map(|_| self.next()).collect();
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            for o in 0..out_dim {
                let last = o * wper + wper - 1;
                w[last] &= mask;
            }
        }
        w
    }

    /// 卷积权重 `[out_c][kh][kw][cg]`，通道组尾位清零。
    fn conv_weights(&mut self, in_c: i32, out_c: i32, kh: i32, kw: i32) -> Vec<u64> {
        let cg = ((in_c.max(1) as usize) + 63) / 64;
        let per = (kh * kw).max(1) as usize;
        let groups = out_c.max(1) as usize * per;
        let mut w: Vec<u64> = (0..groups * cg).map(|_| self.next()).collect();
        let rem = in_c.max(1) as usize % 64;
        if rem != 0 {
            let mask = (1u64 << rem) - 1;
            for g in 0..groups {
                w[g * cg + cg - 1] &= mask;
            }
        }
        w
    }

    fn bias(&mut self, n: usize) -> Vec<i32> {
        (0..n).map(|_| (self.next() % 21) as i32 - 10).collect()
    }
}

fn human_bytes(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.2} MiB", n as f64 / (1024.0 * 1024.0))
    } else if n >= 1024 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

fn pattern_signs(n: usize) -> Vec<i8> {
    (0..n).map(|i| if (i * 7 + 3) % 5 == 0 { -1 } else { 1 }).collect()
}

/// BNN1 模型：Rust 引擎与 C 框架各跑一次，返回两条路径的首个 logit 供比对。
fn smoke_bnn1(path: &str, net: &BinaryNet, input: &[i8]) -> Result<String, String> {
    let sess = InferenceSession::new(net.clone()).map_err(|e| e.to_string())?;
    let a = sess.infer(input).map_err(|e| e.to_string())?;
    if !bnn_native::AVAILABLE {
        return Ok(format!("Rust {:.4}（C 侧未编译）", a[0]));
    }
    let model = bnn_native::NativeModel::load(path)?;
    let b = model.run(input)?;
    let same = a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() < 1e-6);
    if !same {
        return Err(format!("{path}: Rust 与 C 框架输出不一致"));
    }
    Ok(format!("{:.4}（双引擎一致）", a[0]))
}

/// BNN2 模型：C 图执行器跑两次，验证可加载且确定性。
fn smoke_bnn2(path: &str, input: &[i8]) -> Result<String, String> {
    if !bnn_native::AVAILABLE {
        return Ok("BNN2（C 侧未编译）".to_string());
    }
    let model = bnn_native::NativeModel::load(path)?;
    let a = model.run(input)?;
    let b = model.run(input)?;
    if a != b {
        return Err(format!("{path}: 两次推理结果不一致"));
    }
    Ok(format!("{:.4}（C 图执行器，确定性通过）", a[0]))
}

fn write_bnn1(path: &str, net: &BinaryNet) -> Result<u64, String> {
    let bytes = model::to_bytes(net);
    fs::write(path, &bytes).map_err(|e| format!("写入 {path} 失败: {e}"))?;
    Ok(bytes.len() as u64)
}

fn cmd_model_bench(path: &str, iters: usize) -> Result<(), String> {
    let model = bnn_native::NativeModel::load(path)?;
    let n_out = model.output_dim();
    let mut out = vec![0f32; n_out];
    // 由摘要推断输入规模：直接按 n_layers 首层？改用 C 摘要中的输入行解析
    let summary = bnn_native::model_summary(path)?;
    let mut n_in = 0usize;
    // 摘要行形如 "输入   : 1x28x28  (784 个 ±1 符号)"，取括号内数字
    for line in summary.lines() {
        if let Some(rest) = line.strip_prefix("输入   :") {
            if let Some(l) = rest.find('(') {
                let digits: String = rest[l + 1..]
                    .chars()
                    .take_while(|c| c.is_ascii_digit())
                    .collect();
                n_in = digits.parse().unwrap_or(0);
            }
        }
    }
    if n_in == 0 {
        return Err("无法从摘要解析输入规模".into());
    }
    let input = pattern_signs(n_in);
    let _ = model.run(&input)?; // 预热
    let t0 = Instant::now();
    for _ in 0..iters {
        let r = model.run(&input)?;
        out[0] = r[0];
    }
    let dt = t0.elapsed().as_secs_f64();
    let per = dt * 1e3 / iters as f64;
    println!("模型   : {path}");
    println!("输入   : {n_in} 个 ±1, 输出 {n_out} 个 logits");
    println!("迭代   : {iters} 次（C 图执行器 / {}）", bnn_native::isa_name().unwrap_or("?"));
    println!("单次   : {per:.3} ms  =>  {:.1} 次/秒", 1.0 / (per / 1e3));
    println!("首 logit: {:.4}", out[0]);
    Ok(())
}

fn cmd_model_zoo(dir: &str) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("创建目录 {dir} 失败: {e}"))?;
    if !bnn_native::AVAILABLE {
        return Err("测试模型库需要 bnn-native（C 图执行器 / 序列化）".into());
    }
    let mut g = Gen::new(0x5EED_BEEF_1234_5678);

    struct Row {
        file: String,
        fmt: &'static str,
        desc: String,
        size: u64,
        run: String,
    }
    let mut rows: Vec<Row> = Vec::new();

    // 1) 最小已知答案模型：4 输入 → 2 输出，权重全 +1，scale 0.5
    {
        let name = "dense_tiny.bnn";
        let path = format!("{dir}/{name}");
        let net = BinaryNet::new(
            "dense_tiny",
            vec![BinaryLinear::new("fc", 4, 2, vec![0xF, 0xF], vec![0, 0], 0.5, false)
                .map_err(|e| e.to_string())?],
        );
        let size = write_bnn1(&path, &net)?;
        let run = smoke_bnn1(&path, &net, &[1, 1, 1, 1])?;
        rows.push(Row {
            file: name.into(),
            fmt: "BNN1",
            desc: "4→2 全 +1，已知输出 2.0，用于冒烟/自测对齐".into(),
            size,
            run,
        });
    }

    // 2) MLP-BNN（MNIST 尺寸）：784→512→10，隐含层二值化
    {
        let name = "mlp_mnist.bnn";
        let path = format!("{dir}/{name}");
        let l1 = BinaryLinear::new("fc1", 784, 512, g.dense_weights(784, 512), g.bias(512), 0.25, true)
            .map_err(|e| e.to_string())?;
        let l2 = BinaryLinear::new("fc2", 512, 10, g.dense_weights(512, 10), g.bias(10), 0.25, false)
            .map_err(|e| e.to_string())?;
        let net = BinaryNet::new("mlp_mnist", vec![l1, l2]);
        let size = write_bnn1(&path, &net)?;
        let run = smoke_bnn1(&path, &net, &pattern_signs(784))?;
        rows.push(Row {
            file: name.into(),
            fmt: "BNN1",
            desc: "MLP 784→512→10，784 非 64 倍数（覆盖尾位掩码）".into(),
            size,
            run,
        });
    }

    // 3) 深层 MLP：1024→256→64→10，两层连续二值化
    {
        let name = "mlp_deep.bnn";
        let path = format!("{dir}/{name}");
        let l1 = BinaryLinear::new("fc1", 1024, 256, g.dense_weights(1024, 256), g.bias(256), 0.25, true)
            .map_err(|e| e.to_string())?;
        let l2 = BinaryLinear::new("fc2", 256, 64, g.dense_weights(256, 64), g.bias(64), 0.25, true)
            .map_err(|e| e.to_string())?;
        let l3 = BinaryLinear::new("fc3", 64, 10, g.dense_weights(64, 10), g.bias(10), 0.25, false)
            .map_err(|e| e.to_string())?;
        let net = BinaryNet::new("mlp_deep", vec![l1, l2, l3]);
        let size = write_bnn1(&path, &net)?;
        let run = smoke_bnn1(&path, &net, &pattern_signs(1024))?;
        rows.push(Row {
            file: name.into(),
            fmt: "BNN1",
            desc: "深层 MLP 1024→256→64→10，连续两层 sign_out".into(),
            size,
            run,
        });
    }

    // 4) LeNet-BNN（BNN2）：1×28×28 → conv128 → pool → conv256 → pool → flatten → dense1024 → dense10
    {
        let name = "lenet_bnn.bnn2";
        let path = format!("{dir}/{name}");
        let mut b = bnn_native::GraphBuilder::new(bnn_native::Shape::new(1, 28, 28))?;
        b.conv2d("conv1", 1, 28, 28, 128, 3, 3, 1, 1, 1, &g.conv_weights(1, 128, 3, 3), &g.bias(128), 0.25, true)?;
        b.maxpool("pool1", 2, 2)?;
        b.conv2d("conv2", 128, 14, 14, 256, 3, 3, 1, 1, 1, &g.conv_weights(128, 256, 3, 3), &g.bias(256), 0.25, true)?;
        b.maxpool("pool2", 2, 2)?;
        b.flatten("flatten")?;
        b.dense("fc1", 12544, 1024, &g.dense_weights(12544, 1024), &g.bias(1024), 0.25, true)?;
        b.dense("fc2", 1024, 10, &g.dense_weights(1024, 10), &g.bias(10), 0.25, false)?;
        b.save(&path, 2)?;
        let size = fs::metadata(&path).map_err(|e| e.to_string())?.len();
        let run = smoke_bnn2(&path, &pattern_signs(784))?;
        rows.push(Row {
            file: name.into(),
            fmt: "BNN2",
            desc: "LeNet-BNN（dabnn 风格）：2 卷积 + 2 池化 + 2 全连接，输入 1×28×28".into(),
            size,
            run,
        });
    }

    // 5) 全层类型覆盖（BNN2）：conv(sign_out=0) → binarize → conv → pool → flatten → dense
    {
        let name = "conv_stack.bnn2";
        let path = format!("{dir}/{name}");
        let mut b = bnn_native::GraphBuilder::new(bnn_native::Shape::new(1, 16, 16))?;
        b.conv2d("conv1", 1, 16, 16, 64, 3, 3, 1, 1, 1, &g.conv_weights(1, 64, 3, 3), &g.bias(64), 1.0, false)?;
        b.binarize("binarize1")?;
        b.conv2d("conv2", 64, 16, 16, 128, 3, 3, 1, 1, 1, &g.conv_weights(64, 128, 3, 3), &g.bias(128), 0.25, true)?;
        b.maxpool("pool1", 2, 2)?;
        b.flatten("flatten")?;
        b.dense("fc1", 8192, 256, &g.dense_weights(8192, 256), &g.bias(256), 0.25, true)?;
        b.dense("fc2", 256, 10, &g.dense_weights(256, 10), &g.bias(10), 0.25, false)?;
        b.save(&path, 2)?;
        let size = fs::metadata(&path).map_err(|e| e.to_string())?.len();
        let run = smoke_bnn2(&path, &pattern_signs(256))?;
        rows.push(Row {
            file: name.into(),
            fmt: "BNN2",
            desc: "覆盖 BINARIZE 与 sign_out=0 卷积：conv→binarize→conv→pool→flatten→dense×2".into(),
            size,
            run,
        });
    }

    // 清单
    let mut md = String::new();
    md.push_str("# 测试模型库 / Test Model Zoo\n\n");
    md.push_str("> 由 `bnn model zoo models` 生成。权重为**确定性伪随机**（固定种子，可复现），\n");
    md.push_str("> 仅用于结构校验、性能基准与回归测试，**不代表任何真实精度**。\n\n");
    md.push_str("| 文件 | 格式 | 大小 | 结构 | 首 logit |\n|---|---|---|---|---|\n");
    let mut total = 0u64;
    for r in &rows {
        total += r.size;
        md.push_str(&format!(
            "| `{}` | {} | {} | {} | {} |\n",
            r.file,
            r.fmt,
            human_bytes(r.size),
            r.desc,
            r.run
        ));
    }
    md.push_str(&format!("\n合计 {} 个模型，{}。\n", rows.len(), human_bytes(total)));
    md.push_str("\n## 结构明细\n");
    for r in &rows {
        let path = format!("{dir}/{}", r.file);
        md.push_str(&format!("\n### `{}`\n\n```\n{}\n```\n", r.file, bnn_native::model_summary(&path)?));
    }
    md.push_str("\n## 用法\n\n```bash\n");
    md.push_str("bnn model inspect models/lenet_bnn.bnn2\n");
    md.push_str("bnn infer-native models/lenet_bnn.bnn2 \"1,-1,1,...\"   # ±1 序列长度 = 输入元素数\n");
    md.push_str("bnn infer models/mlp_mnist.bnn \"1,1,-1,...\"            # BNN1 支持 Rust 引擎\n");
    md.push_str("```\n");
    fs::write(format!("{dir}/manifest.md"), md).map_err(|e| format!("写 manifest 失败: {e}"))?;

    println!("已生成 {} 个测试模型 -> {dir}", rows.len());
    println!("{:<20} {:>10} {:>10}", "文件", "格式", "大小");
    for r in &rows {
        println!("{:<20} {:>10} {:>10}", r.file, r.fmt, human_bytes(r.size));
    }
    println!("清单: {dir}/manifest.md");
    Ok(())
}


// ---------------------------------------------------------------------------
// 训练与对话（命令编排在 Rust，计算在 TrainingFramework）
// ---------------------------------------------------------------------------

fn arg_val(args: &[String], key: &str) -> Option<String> {
    args.iter().position(|a| a == key).and_then(|i| args.get(i + 1)).cloned()
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    if !bnn_train::AVAILABLE {
        return Err("bnn-train 未编译（缺少 C 工具链）".into());
    }
    let data = arg_val(args, "--data").unwrap_or_else(|| "xor2".to_string());
    let n_train: i32 = arg_val(args, "--train").and_then(|s| s.parse().ok()).unwrap_or(512);
    let n_test: i32 = arg_val(args, "--test").and_then(|s| s.parse().ok()).unwrap_or(128);
    let epochs: usize = arg_val(args, "--epochs").and_then(|s| s.parse().ok()).unwrap_or(200);
    let out = arg_val(args, "--out").unwrap_or_else(|| "/tmp/bnn_train.bnn".to_string());
    let hidden: Vec<i32> = arg_val(args, "--hidden")
        .unwrap_or_else(|| "32".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let use_bn = !args.iter().any(|a| a == "--no-bn");
    let opt_adam = arg_val(args, "--opt").map(|s| s != "sgd").unwrap_or(true);
    let lr: f32 = arg_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(0.03);
    let batch: i32 = arg_val(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(32);
    let log_every: usize = arg_val(args, "--log").and_then(|s| s.parse().ok()).unwrap_or(25);

    let tr = bnn_train::Dataset::synthetic(&data, n_train, 0x1111)?;
    let te = bnn_train::Dataset::synthetic(&data, n_test, 0x2222)?;
    let mut cfg = bnn_train::TrainCfg::new(tr.classes(), &hidden);
    cfg.batch = batch;
    cfg.lr = lr;
    cfg.use_bn = use_bn;
    cfg.adam = opt_adam;
    let mut t = bnn_train::Trainer::new(tr.dims(), &cfg)?;

    println!(
        "训练: 集={data} {}/{} 维={} 类={} 隐藏={:?} bn={} opt={} lr={lr} batch={batch}",
        tr.len(), te.len(), tr.dims(), tr.classes(), hidden, use_bn, if opt_adam { "adam" } else { "sgd" }
    );
    for e in 0..epochs {
        let loss = t.step_epoch(&tr);
        if e % log_every == 0 || e + 1 == epochs {
            println!(
                "  epoch {e:>3} loss={loss:.4} train={:.3} test={:.3}",
                t.eval(&tr),
                t.eval(&te)
            );
        }
    }

    // 导出 → BNN1 → 用 Rust 推理引擎复评（同一测试集）
    let layers = t.export_all()?;
    let mut lin = Vec::new();
    for (i, l) in layers.iter().enumerate() {
        lin.push(
            bnn_core::engine::BinaryLinear::new(
                format!("fc{i}"),
                l.in_bits as usize,
                l.out_dim as usize,
                l.weights.clone(),
                l.bias.clone(),
                l.scale,
                l.sign_out,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let net = bnn_core::engine::BinaryNet::new("trained", lin);
    let bytes = bnn_core::model::to_bytes(&net);
    fs::write(&out, &bytes).map_err(|e| format!("写入 {out} 失败: {e}"))?;
    let sess = InferenceSession::new(net).map_err(|e| e.to_string())?;

    let eval_exported = |d: &bnn_train::Dataset| -> f32 {
        let x = d.x();
        let y = d.y();
        let dims = d.dims() as usize;
        let mut ok = 0;
        for i in 0..y.len() {
            let row = &x[i * dims..(i + 1) * dims];
            let signs: Vec<i8> = row.iter().map(|&v| if v > 0.0 { 1 } else { -1 }).collect();
            if let Ok(o) = sess.infer(&signs) {
                let mut best = 0;
                for c in 1..o.len() {
                    if o[c] > o[best] {
                        best = c;
                    }
                }
                if best == y[i] as usize {
                    ok += 1;
                }
            }
        }
        ok as f32 / y.len().max(1) as f32
    };

    println!("导出: {} 层, {} 字节, 折叠告警 {}", sess.net().layers.len(), bytes.len(), t.warnings());
    println!(
        "精度: 训练期 train={:.3} test={:.3} → 导出后 train={:.3} test={:.3}",
        t.eval(&tr), t.eval(&te), eval_exported(&tr), eval_exported(&te)
    );
    println!("模型: {out}（bnn infer {out} \"1,-1,...\" 可直接推理）");
    if let Err(e) = bnn_native::register() { eprintln!("提示: {e}"); }
    Ok(())
}


fn cmd_mnist(args: &[String]) -> Result<(), String> {
    if !bnn_train::AVAILABLE {
        return Err("bnn-train 未编译（缺少 C 工具链）".into());
    }
    let dir = arg_val(args, "--dir").unwrap_or_else(bnn_llm::paths::default_dataset_dir);
    let limit: i32 = arg_val(args, "--limit").and_then(|s| s.parse().ok()).unwrap_or(20000);
    let test_limit: i32 = arg_val(args, "--test-limit").and_then(|s| s.parse().ok()).unwrap_or(10000);
    let epochs: usize = arg_val(args, "--epochs").and_then(|s| s.parse().ok()).unwrap_or(5);
    let hidden: Vec<i32> = arg_val(args, "--hidden")
        .unwrap_or_else(|| "128".to_string())
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let lr: f32 = arg_val(args, "--lr").and_then(|s| s.parse().ok()).unwrap_or(0.02);
    let batch: i32 = arg_val(args, "--batch").and_then(|s| s.parse().ok()).unwrap_or(64);
    let use_bn = !args.iter().any(|a| a == "--no-bn");
    let adam = arg_val(args, "--opt").map(|s| s != "sgd").unwrap_or(true);
    let act_mask = !args.iter().any(|a| a == "--ste-identity");
    let out = arg_val(args, "--out").unwrap_or_else(|| "models/mnist_bnn.bnn".to_string());

    let tr = bnn_train::Dataset::idx(
        &format!("{dir}/train-images-idx3-ubyte"),
        &format!("{dir}/train-labels-idx1-ubyte"),
        limit,
    )?;
    let te = bnn_train::Dataset::idx(
        &format!("{dir}/t10k-images-idx3-ubyte"),
        &format!("{dir}/t10k-labels-idx1-ubyte"),
        test_limit,
    )?;
    println!(
        "MNIST: train={} test={} dims={} classes={}",
        tr.len(), te.len(), tr.dims(), tr.classes()
    );

    let mut cfg = bnn_train::TrainCfg::new(tr.classes(), &hidden);
    cfg.batch = batch;
    cfg.lr = lr;
    cfg.use_bn = use_bn;
    cfg.adam = adam;
    cfg.act_mask = act_mask;
    cfg.seed = 0x1BAD_B002_DEAD_BEEF;
    let mut t = bnn_train::Trainer::new(tr.dims(), &cfg)?;

    println!(
        "配置: hidden={:?} bn={} opt={} ste={} lr={lr} batch={batch} epochs={epochs}",
        hidden, use_bn, if adam { "adam" } else { "sgd" },
        if act_mask { "clip" } else { "identity" }
    );
    let start = Instant::now();
    for e in 0..epochs {
        let t0 = Instant::now();
        let loss = t.step_epoch(&tr);
        let acc_tr = t.eval(&tr);
        let acc_te = t.eval(&te);
        println!(
            "  epoch {e:>2}  loss={loss:.4}  train={acc_tr:.4}  test={acc_te:.4}  {:.1}s",
            t0.elapsed().as_secs_f64()
        );
    }
    println!("训练总耗时: {:.1}s", start.elapsed().as_secs_f64());

    let layers = t.export_all()?;
    let mut lin = Vec::new();
    for (i, l) in layers.iter().enumerate() {
        lin.push(
            bnn_core::engine::BinaryLinear::new(
                format!("fc{i}"),
                l.in_bits as usize,
                l.out_dim as usize,
                l.weights.clone(),
                l.bias.clone(),
                l.scale,
                l.sign_out,
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let net = bnn_core::engine::BinaryNet::new("mnist_bnn", lin);
    let bytes = bnn_core::model::to_bytes(&net);
    fs::write(&out, &bytes).map_err(|e| format!("写入 {out} 失败: {e}"))?;
    let sess = InferenceSession::new(net).map_err(|e| e.to_string())?;
    println!(
        "导出: {} 层, {} 字节 ({:.1} KiB), 内核 {}",
        sess.net().layers.len(),
        bytes.len(),
        bytes.len() as f64 / 1024.0,
        sess.kernel_name()
    );

    // 导出版精度 + 单样本延迟
    let dims = te.dims() as usize;
    let x = te.x();
    let y = te.y();
    let mut ok = 0usize;
    let mut per_class = [[0usize; 2]; 10];
    let t0 = Instant::now();
    for i in 0..y.len() {
        let signs: Vec<i8> = x[i * dims..(i + 1) * dims]
            .iter()
            .map(|&v| if v > 0.0 { 1 } else { -1 })
            .collect();
        if let Ok(logits) = sess.infer(&signs) {
            let mut best = 0;
            for c in 1..logits.len() {
                if logits[c] > logits[best] {
                    best = c;
                }
            }
            if best == y[i] as usize {
                ok += 1;
                per_class[y[i] as usize][0] += 1;
            }
            per_class[y[i] as usize][1] += 1;
        }
    }
    let el = t0.elapsed().as_secs_f64();
    let n = y.len().max(1);
    println!(
        "导出后 test 精度: {:.4} ({}/{}), {:.2} ms/样本, {:.0} 样本/秒",
        ok as f64 / n as f64,
        ok,
        n,
        el * 1e3 / n as f64,
        n as f64 / el
    );
    print!("  各类精度:");
    for c in 0..10 {
        if per_class[c][1] > 0 {
            print!(
                " {}={:.2}",
                c,
                per_class[c][0] as f64 / per_class[c][1] as f64
            );
        }
    }
    println!();
    println!("模型: {out}");
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    if !bnn_train::AVAILABLE {
        return Err("bnn-train 未编译（缺少 C 工具链）".into());
    }
    let path = arg_val(args, "--model").unwrap_or_else(|| "models/chat_intent.bnn".to_string());
    let retrain = args.iter().any(|a| a == "--train") || !std::path::Path::new(&path).exists();
    let epochs: usize = arg_val(args, "--epochs").and_then(|s| s.parse().ok()).unwrap_or(300);

    let session = if retrain {
        println!("训练意图模型（12 类，{} 比特特征，{epochs} epochs）...", chat::NBITS);
        let (s, tr, te) = chat::train_and_save(&path, epochs, false)?;
        println!("模型已保存: {path}（导出后 train={tr:.3} test={te:.3}）\n");
        s
    } else {
        println!("加载模型: {path}");
        chat::load_session(&path)?
    };
    chat::repl(&session)
}

fn parse_signs(s: &str) -> Result<Vec<i8>, String> {
    let mut out = Vec::new();
    for tok in s.split(|c| c == ',' || c == ' ' || c == ';') {
        let tok = tok.trim();
        if tok.is_empty() {
            continue;
        }
        match tok.parse::<i8>() {
            Ok(v) => out.push(if v >= 0 { 1 } else { -1 }),
            Err(_) => return Err(format!("无效符号 '{tok}'，应为 1 或 -1")),
        }
    }
    if out.is_empty() {
        return Err("未提供输入符号".into());
    }
    Ok(out)
}

fn cmd_infer(path: &str, input_str: &str) -> Result<(), String> {
    let bytes = fs::read(path).map_err(|e| format!("读取失败: {e}"))?;
    let net = model::from_bytes(&bytes).map_err(|e| e.to_string())?;
    let signs = parse_signs(input_str)?;
    let sess = InferenceSession::new(net).map_err(|e| e.to_string())?;
    let out = sess.infer(&signs).map_err(|e| e.to_string())?;
    println!("内核: {}", sess.kernel_name());
    println!("输出 logits:");
    for (i, v) in out.iter().enumerate() {
        println!("  [{i}] {v:+.4}");
    }
    Ok(())
}

fn cmd_infer_native(path: &str, input_str: &str) -> Result<(), String> {
    if !bnn_native::AVAILABLE {
        return Err("bnn-native 以桩模式编译（缺少 C 工具链或框架源码）".into());
    }
    let signs = parse_signs(input_str)?;
    let model = bnn_native::NativeModel::load(path)?;
    let out = model.run(&signs)?;
    println!("框架内核: {}", bnn_native::isa_name().unwrap_or("unknown"));
    println!("层数    : {}", model.n_layers());
    println!("输出 logits（C 侧图执行器）:");
    for (i, v) in out.iter().enumerate() {
        println!("  [{i}] {v:+.4}");
    }
    Ok(())
}

fn rand_next(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed ^ (*seed >> 31)
}

/// 原生内核与 Rust 参考内核的结果逐值比对（同一网络、同一输入，两条独立实现路径）。
fn cmd_verify() -> Result<(), String> {
    if !bnn_core::ffi::has_native_kernel() {
        return Err("原生内核未注册：bnn-native 未编译（缺少 C 工具链或框架源码）".into());
    }
    let mut seed = 0x243F6A8885A308D3u64;
    let dims = [256usize, 64, 32, 10];
    let mut layers = Vec::new();
    for i in 0..dims.len() - 1 {
        let in_bits = dims[i];
        let out_dim = dims[i + 1];
        let wper = bits::words_for(in_bits);
        let mut weights: Vec<u64> = (0..wper * out_dim).map(|_| rand_next(&mut seed)).collect();
        if in_bits % 64 != 0 {
            let mask = (1u64 << (in_bits % 64)) - 1;
            for o in 0..out_dim {
                let last = o * wper + wper - 1;
                weights[last] &= mask;
            }
        }
        let bias: Vec<i32> = (0..out_dim)
            .map(|_| (rand_next(&mut seed) % 21) as i32 - 10)
            .collect();
        layers.push(
            BinaryLinear::new(
                format!("fc{i}"),
                in_bits,
                out_dim,
                weights,
                bias,
                0.25,
                i + 2 < dims.len(),
            )
            .map_err(|e| e.to_string())?,
        );
    }
    let net = BinaryNet::new("verify", layers);
    let ref_sess = InferenceSession::with_kernel(net.clone(), Box::new(ReferenceKernel))
        .map_err(|e| e.to_string())?;
    let nat_sess =
        InferenceSession::with_kernel(net, Box::new(NativeKernel)).map_err(|e| e.to_string())?;

    println!("内核对照: {} vs {}", ref_sess.kernel_name(), nat_sess.kernel_name());
    println!("网络: 256 -> 64 -> 32 -> 10（3 层，前两层 sign_out）");

    let mut cases = 0;
    let mut bad = 0;
    for _ in 0..8 {
        let input: Vec<i8> = (0..dims[0])
            .map(|_| if rand_next(&mut seed) & 1 == 1 { 1 } else { -1 })
            .collect();
        let a = ref_sess.infer(&input).map_err(|e| e.to_string())?;
        let b = nat_sess.infer(&input).map_err(|e| e.to_string())?;
        cases += 1;
        if a.len() != b.len() || a.iter().zip(b.iter()).any(|(x, y)| (x - y).abs() > 1e-6) {
            bad += 1;
            println!("  输入用例不一致: ref={a:?} native={b:?}");
        }
    }
    println!("一致性: {}/{} 通过", cases - bad, cases);
    if bad == 0 {
        Ok(())
    } else {
        Err("原生内核与参考内核结果不一致".into())
    }
}

fn make_selftest_net() -> BinaryNet {
    let k = ReferenceKernel;
    // 单层 4->2，2 行权重(每行 4 bit = 1 word)全 +1，scale=0.5，输出层
    let row = k.pack_signs(&[1, 1, 1, 1]);
    let mut w = row.clone();
    w.extend_from_slice(&row);
    let l = BinaryLinear::new("fc", 4, 2, w, vec![0, 0], 0.5, false).unwrap();
    BinaryNet::new("selftest", vec![l])
}

fn cmd_selftest() -> Result<(), String> {
    let sess = InferenceSession::new(make_selftest_net()).map_err(|e| e.to_string())?;
    let cases: [(&[i8], f32); 3] = [
        (&[1, 1, 1, 1], 2.0),
        (&[1, -1, 1, -1], 0.0),
        (&[-1, -1, -1, -1], -2.0),
    ];
    let mut ok = 0;
    for (input, expect) in cases {
        let out = sess.infer(input).map_err(|e| e.to_string())?;
        let pass = out.iter().all(|&v| (v - expect).abs() < 1e-6);
        println!("输入 {:?} -> {:?} 期望 {expect}  {}", input, out, if pass { "OK" } else { "FAIL" });
        if pass { ok += 1; }
    }
    // 模型序列化往返
    let net = make_selftest_net();
    let bytes = model::to_bytes(&net);
    let back = model::from_bytes(&bytes).map_err(|e| e.to_string())?;
    let rt = back.layers.len() == net.layers.len();
    println!("模型序列化往返: {}", if rt { "OK" } else { "FAIL" });
    if rt { ok += 1; }
    println!("\n通过 {ok}/4");
    if ok == 4 { Ok(()) } else { Err("自测失败".into()) }
}

fn cmd_bench(bits: usize, iters: usize) {
    // 使用当前最佳内核：原生 C 内核已注册时即为 AVX2/NEON 实现
    let k = bnn_core::kernel::best_kernel();
    let wper = (bits + 63) / 64;
    let a: Vec<u64> = (0..wper).map(|i| 0x9E3779B97F4A7C15u64.wrapping_mul((i as u64) + 1)).collect();
    let b: Vec<u64> = (0..wper).map(|i| 0xD1B54A32D192ED03u64.wrapping_mul((i as u64) + 1)).collect();
    // 预热
    for _ in 0..100 { let _ = k.binary_dot(&a, &b, bits); }
    let start = Instant::now();
    let mut acc = 0i32;
    for _ in 0..iters { acc += k.binary_dot(&a, &b, bits); }
    let elapsed = start.elapsed();
    let ns_per = elapsed.as_nanos() as f64 / iters as f64;
    println!("binary_dot: bits={bits} iters={iters}");
    println!("  耗时        : {elapsed:?}");
    println!("  每次        : {ns_per:.1} ns");
    // 1 bit/ns == 1 Gbit/s
    println!("  吞吐        : {:.2} Gbit/s", (bits as f64) / ns_per);
    println!("  校验和      : {acc}（防止优化掉）");
    println!("  内核        : {} / 架构 {}", k.name(), k.arch());
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        usage();
        std::process::exit(2);
    }

    // 优先注册 C 侧原生内核；失败时静默回退到 Rust 参考内核（bnn info 会显示状态）
    let _ = bnn_native::register();

    let result = match args[1].as_str() {
        "info" => { cmd_info(); Ok(()) }
        "abi" => { cmd_abi(); Ok(()) }
        "model" => match args.get(2).map(|s| s.as_str()) {
            Some("make") => match args.get(3) {
                Some(p) => cmd_model_make(p),
                None => Err("用法: bnn model make <file.bnn>".into()),
            },
            Some("inspect") => match args.get(3) {
                Some(p) => cmd_model_inspect(p),
                None => Err("用法: bnn model inspect <file>".into()),
            },
            Some("zoo") => match args.get(3) {
                Some(d) => cmd_model_zoo(d),
                None => Err("用法: bnn model zoo <目录>".into()),
            },
            Some("bench") => match args.get(3) {
                Some(f) => {
                    let mut iters = 50usize;
                    if let Some(v) = args.get(4).and_then(|s| s.parse().ok()) {
                        iters = v;
                    }
                    cmd_model_bench(f, iters)
                }
                None => Err("用法: bnn model bench <file> [迭代次数]".into()),
            },
            Some(other) => Err(format!("未知 model 子命令 '{other}'")),
            None => Err("用法: bnn model <make|inspect>".into()),
        },
        "infer" => {
            match (args.get(2), args.get(3)) {
                (Some(p), Some(s)) => cmd_infer(p, s),
                _ => Err("用法: bnn infer <file.bnn> <±1序列>".into()),
            }
        }
        "llm-inspect" => llm_cmd::cmd_llm_inspect(&args),
        "llm-convert" => llm_cmd::cmd_llm_convert(&args),
        "llm-bench" => llm_cmd::cmd_llm_bench(&args),
        "llm-mem" => llm_cmd::cmd_llm_mem(&args),
        "llm-gen" => llm_cmd::cmd_llm_gen(&args),
        "llm-chat" => llm_cmd::cmd_llm_chat(&args),
        "selftest" => cmd_selftest(),
        "train" => cmd_train(&args),
        "mnist" => cmd_mnist(&args),
        "chat" => cmd_chat(&args),
        "verify" => cmd_verify(),
        "infer-native" => match (args.get(2), args.get(3)) {
            (Some(p), Some(s)) => cmd_infer_native(p, s),
            _ => Err("用法: bnn infer-native <file> <±1序列>".into()),
        },
        "bench" => {
            let mut bits = 4096usize;
            let mut iters = 100_000usize;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--bits" => { bits = args.get(i+1).and_then(|s| s.parse().ok()).unwrap_or(bits); i += 2; }
                    "--iters" => { iters = args.get(i+1).and_then(|s| s.parse().ok()).unwrap_or(iters); i += 2; }
                    _ => i += 1,
                }
            }
            cmd_bench(bits, iters);
            Ok(())
        }
        "-h" | "--help" => { usage(); Ok(()) }
        other => Err(format!("未知子命令 '{other}'")),
    };
    if let Err(e) = result {
        eprintln!("错误: {e}");
        std::process::exit(1);
    }
}
