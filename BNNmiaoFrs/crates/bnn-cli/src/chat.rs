//! 对话示例：在「我们自己的训练框架 + 推理框架」上跑一个意图对话模型
//!
//! 全链路：
//!   1. 文本 → ±1 特征（C 侧 `bnn_text_features`，训练与推理同一实现）
//!   2. C 训练框架：dense BNN + STE +（可选）BN + Adam → 折叠导出
//!   3. Rust 组合成 `BinaryNet` 并写 BNN1（`bnn_core::model`）
//!   4. Rust 推理引擎加载，`bnn_core::kernel::best_kernel()`（原生 AVX2 内核）前向
//!
//! 说明：v1 是**意图分类 + 模板回复**，不是生成式对话；生成要等 Transformer 里程碑。

use bnn_core::engine::{BinaryLinear, BinaryNet, InferenceSession};
use bnn_core::model;
use bnn_train::{Dataset, TrainCfg, Trainer};
use std::fs;
use std::io::{self, BufRead, Write};

pub const NBITS: usize = 256;

/// 意图表：(意图名, 回复, 语料)。同一意图下的说法差异越大，泛化测试越有意义。
struct Intent {
    name: &'static str,
    reply: &'static str,
    phrases: &'static [&'static str],
}

const INTENTS: &[Intent] = &[
    Intent {
        name: "greeting",
        reply: "你好，我是用 AI-BNN 训练框架自己训出来的二值小模型，权重全是 ±1。",
        phrases: &["你好", "您好", "嗨", "哈喽", "早上好", "下午好", "晚上好", "在吗"],
    },
    Intent {
        name: "who",
        reply: "我是 BNN 小模型：特征被散列成位，前向全靠 XNOR + popcount。",
        phrases: &[
            "你是谁",
            "你叫什么",
            "你是什么",
            "介绍一下你自己",
            "你的名字是什么",
            "你是什么东西",
        ],
    },
    Intent {
        name: "capability",
        reply: "我会把一句话分到意图类别，再给出该类的回复；真正的自由生成还没有。",
        phrases: &[
            "你能做什么",
            "你会什么",
            "能帮我什么",
            "你有什么功能",
            "能干什么用",
            "你可以干嘛",
        ],
    },
    Intent {
        name: "bnn",
        reply: "二值网络把权重压到 +1/-1，乘加退化成位运算：XNOR 后数 1 的个数。",
        phrases: &[
            "什么是二值网络",
            "BNN是什么",
            "讲讲二值神经网络",
            "二值网络原理",
            "为什么用一位权重",
            "解释一下二值化",
        ],
    },
    Intent {
        name: "project",
        reply: "AI-BNN 是纯 CPU 的二值网络推理与训练框架：C 写内核，Rust 写调用层。",
        phrases: &[
            "这个项目是什么",
            "项目介绍",
            "你们在做什么",
            "AI-BNN 是什么",
            "这是哪个项目",
            "介绍一下这个工程",
        ],
    },
    Intent {
        name: "training",
        reply: "训练用 STE 替代梯度、BN 归一化和 Adam；导出时把 BN 折叠成整型偏置。",
        phrases: &[
            "怎么训练的",
            "训练框架",
            "用了什么算法",
            "怎么学到参数的",
            "训练流程是什么",
            "讲讲训练方法",
        ],
    },
    Intent {
        name: "size",
        reply: "这个意图模型只有几万比特；2B 那类要等 Transformer 算子补齐。",
        phrases: &[
            "模型多大",
            "多少参数",
            "占多少内存",
            "模型体积",
            "参数规模是多少",
            "跑得动吗",
        ],
    },
    Intent {
        name: "accuracy",
        reply: "它只做意图分类，换个问法就可能分错；别拿它当通用助手。",
        phrases: &[
            "你准确吗",
            "会答错吗",
            "靠谱吗",
            "聪明吗",
            "能不能理解我",
            "为什么答非所问",
        ],
    },
    Intent {
        name: "weather",
        reply: "我没有联网也没有时钟，天气和时间都答不了。",
        phrases: &[
            "今天天气",
            "现在几点",
            "明天会下雨吗",
            "几号了",
            "气温多少",
            "外面冷吗",
        ],
    },
    Intent {
        name: "thanks",
        reply: "不客气，能帮上就好。",
        phrases: &["谢谢", "多谢", "感谢", "谢啦", "非常感谢", "辛苦了"],
    },
    Intent {
        name: "praise",
        reply: "谢谢，不过它只会分类，别期待太高。",
        phrases: &["厉害", "牛", "不错", "很棒", "可以啊", "有点东西"],
    },
    Intent {
        name: "bye",
        reply: "再见，随时回来。",
        phrases: &["再见", "拜拜", "退出", "结束", "下次聊", "先这样"],
    },
];

fn build_corpus() -> (Vec<f32>, Vec<i32>, Vec<usize>, Vec<usize>, Vec<String>) {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut train_idx = Vec::new();
    let mut test_idx = Vec::new();
    let mut texts = Vec::new();

    let mut k = 0usize;
    for (ci, it) in INTENTS.iter().enumerate() {
        for (pi, phrase) in it.phrases.iter().enumerate() {
            let feats = bnn_train::text_features(phrase, NBITS);
            for f in feats {
                x.push(f as f32);
            }
            y.push(ci as i32);
            texts.push(format!("{}:{}", it.name, phrase));
            // 每个意图留最后 2 条作测试集
            if pi + 2 >= it.phrases.len() {
                test_idx.push(k);
            } else {
                train_idx.push(k);
            }
            k += 1;
        }
    }
    (x, y, train_idx, test_idx, texts)
}

fn gather(x: &[f32], y: &[i32], idx: &[usize]) -> (Vec<f32>, Vec<i32>) {
    let mut xs = Vec::with_capacity(idx.len() * NBITS);
    let mut ys = Vec::with_capacity(idx.len());
    for &i in idx {
        xs.extend_from_slice(&x[i * NBITS..(i + 1) * NBITS]);
        ys.push(y[i]);
    }
    (xs, ys)
}

fn to_net(t: &Trainer) -> Result<BinaryNet, String> {
    let layers = t.export_all()?;
    let mut lin = Vec::with_capacity(layers.len());
    for (i, l) in layers.iter().enumerate() {
        lin.push(
            BinaryLinear::new(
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
    Ok(BinaryNet::new("chat_intent", lin))
}

fn accuracy(session: &InferenceSession, x: &[f32], y: &[i32]) -> f32 {
    let mut ok = 0;
    let n = y.len();
    for i in 0..n {
        let row = &x[i * NBITS..(i + 1) * NBITS];
        let signs: Vec<i8> = row.iter().map(|&v| if v > 0.0 { 1 } else { -1 }).collect();
        if let Ok(out) = session.infer(&signs) {
            let mut best = 0;
            for c in 1..out.len() {
                if out[c] > out[best] {
                    best = c;
                }
            }
            if best == y[i] as usize {
                ok += 1;
            }
        }
    }
    if n == 0 {
        0.0
    } else {
        ok as f32 / n as f32
    }
}

/// 训练 + 导出 + 双路评估，返回会话（供 chat 直接使用）。
pub fn train_and_save(path: &str, epochs: usize, quiet: bool) -> Result<(InferenceSession, f32, f32), String> {
    let (x, y, tr_idx, te_idx, _) = build_corpus();
    let (xtr, ytr) = gather(&x, &y, &tr_idx);
    let (xte, yte) = gather(&x, &y, &te_idx);

    let tr = Dataset::from_arrays(&xtr, &ytr, tr_idx.len() as i32, NBITS as i32, INTENTS.len() as i32)?;
    let te = Dataset::from_arrays(&xte, &yte, te_idx.len() as i32, NBITS as i32, INTENTS.len() as i32)?;

    let mut cfg = TrainCfg::new(INTENTS.len() as i32, &[64]);
    cfg.batch = 16;
    cfg.lr = 0.01;
    cfg.use_bn = false;
    cfg.seed = 0x1234_5678_9ABC_DEF0;
    let mut t = Trainer::new(NBITS as i32, &cfg)?;

    for e in 0..epochs {
        let loss = t.step_epoch(&tr);
        if !quiet && (e % 50 == 0 || e + 1 == epochs) {
            println!(
                "  epoch {:>3}  loss={:.4}  train={:.3}  test={:.3}",
                e,
                loss,
                t.eval(&tr),
                t.eval(&te)
            );
        }
    }

    let acc_tr = t.eval(&tr);
    let acc_te = t.eval(&te);
    let net = to_net(&t)?;
    let bytes = model::to_bytes(&net);
    fs::write(path, &bytes).map_err(|e| format!("写入 {path} 失败: {e}"))?;

    let session = InferenceSession::new(net).map_err(|e| e.to_string())?;
    let (xtr_full, ytr_full) = (xtr.clone(), ytr.clone());
    let acc_export_tr = accuracy(&session, &xtr_full, &ytr_full);
    let acc_export_te = accuracy(&session, &xte, &yte);
    if !quiet {
        println!(
            "  导出: {} 层, {} 字节, 折叠告警 {} 次, 内核 {}",
            session.net().layers.len(),
            bytes.len(),
            t.warnings(),
            session.kernel_name()
        );
        println!(
            "  训练期 train={:.3} test={:.3}  导出后 train={:.3} test={:.3}",
            acc_tr, acc_te, acc_export_tr, acc_export_te
        );
    }
    Ok((session, acc_export_tr, acc_export_te))
}

pub fn load_session(path: &str) -> Result<InferenceSession, String> {
    let bytes = fs::read(path).map_err(|e| format!("读取 {path} 失败: {e}"))?;
    let net = model::from_bytes(&bytes).map_err(|e| e.to_string())?;
    if net.layers.first().map(|l| l.in_bits) != Some(NBITS) {
        return Err(format!("模型输入维度不是 {NBITS}，请重新训练"));
    }
    InferenceSession::new(net).map_err(|e| e.to_string())
}

fn softmax(logits: &[f32]) -> Vec<f32> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut e: Vec<f32> = logits.iter().map(|v| (v - mx).exp()).collect();
    let s: f32 = e.iter().sum();
    for v in &mut e {
        *v /= s;
    }
    e
}

pub fn reply(session: &InferenceSession, text: &str) -> (String, &'static str, f32) {
    let feats = bnn_train::text_features(text, NBITS);
    let signs: Vec<i8> = feats.iter().map(|&v| if v > 0 { 1 } else { -1 }).collect();
    match session.infer(&signs) {
        Ok(logits) => {
            let p = softmax(&logits);
            let mut best = 0;
            for c in 1..p.len() {
                if p[c] > p[best] {
                    best = c;
                }
            }
            let conf = p[best];
            if conf < 0.35 {
                return (
                    "这句我没把握。我会的是二值网络、这个项目、训练方式这类话题。".to_string(),
                    "unknown",
                    conf,
                );
            }
            let it = &INTENTS[best];
            (it.reply.to_string(), it.name, conf)
        }
        Err(e) => (format!("推理失败: {e}"), "error", 0.0),
    }
}

pub fn repl(session: &InferenceSession) -> Result<(), String> {
    println!("本地 BNN 对话（输入 exit 退出）。模型只有意图分类能力，答复来自模板。");
    println!("用的内核: {}", session.kernel_name());
    let stdin = io::stdin();
    let mut out = io::stdout();
    loop {
        print!("你> ");
        out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let text = line.trim();
        if text.is_empty() {
            continue;
        }
        if text == "exit" || text == "quit" {
            break;
        }
        let (text_reply, intent, conf) = reply(session, text);
        println!("小模型[{intent} {:.0}%]> {}", conf * 100.0, text_reply);
    }
    Ok(())
}
