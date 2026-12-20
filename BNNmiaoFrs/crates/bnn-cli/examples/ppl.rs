//! 困惑度/交叉熵评测，支持两种上下文协议（`--context`）：
//!
//! - `cold`（默认，**无跨上下文**，严格对齐 llama-perplexity 的 legacy 协议）：
//!   - token 序列以 BOS 开头；按 ctx 切成 n_chunk = floor(tokens/ctx) 个完整块（余量丢弃）
//!   - 每块清 KV（自研从 pos=0 顺序覆盖 KV，因果注意力等价），块首 token 替换为 BOS
//!   - 只对每块后半段计分：score j ∈ [ctx/2, ctx-2]，由位置 j 的 logits 预测 j+1
//!   - loss = NLL/token, PPL = exp(loss)
//! - `sliding`（**连续滑动上下文**）：整条 token 流连续喂入（KV 环形复用，窗口 = ctx），
//!   不重置上下文；从窗口填满处（第 ctx-1 位起）逐 token 计分（预测下一个 token）。
//!   需要 C 内核支持滑动窗口（`bnn_llm_set_window`）。
//!
//! 用法：cargo run --release -p bnn-cli --example ppl -- --file /tmp/ppl_std.txt --ctx 128 [--context cold|sliding]

use bnn_llm::{Llm, Tokenizer};
use std::time::Instant;

const BOS: u32 = 128000;

fn opt(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn nll_of(logits: &[f32], target: usize) -> f64 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum = 0f64;
    for &v in logits {
        sum += (v as f64 - max).exp();
    }
    max + sum.ln() - logits[target] as f64
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "用法: ppl --file TEXT [--ctx 128] [--threads 6] [--model-dir DIR] [--context cold|sliding]"
        );
        println!("  --context cold    无跨上下文（默认）：每 ctx 个 token 冷块重置，块首 BOS，只计后半段");
        println!("  --context sliding 连续滑动上下文：整条流连续喂入，窗口=ctx 环形复用，窗口满后逐 token 计分");
        return Ok(());
    }
    let file = opt(&args, "--file").ok_or("缺少 --file")?;
    let dir = opt(&args, "--model-dir").unwrap_or_else(bnn_llm::paths::default_model_dir);
    let ctx: usize = opt(&args, "--ctx")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let threads: usize = opt(&args, "--threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let context = opt(&args, "--context").unwrap_or_else(|| "cold".to_string());
    let sliding = match context.as_str() {
        "cold" | "none" | "no-cross" => false,
        "sliding" | "slide" | "continuous" => true,
        other => return Err(format!("未知 --context {other}（可选 cold|sliding）")),
    };
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译".into());
    }
    if ctx < 4 {
        return Err(format!("ctx={ctx} 过小"));
    }
    let text = std::fs::read_to_string(&file).map_err(|e| format!("读取 {file} 失败: {e}"))?;
    let tok = Tokenizer::from_dir(&dir)?;
    let mut ids = vec![BOS];
    ids.extend(tok.encode(&text));
    let n_tok = ids.len();

    let mut llm = Llm::load(&dir, ctx, threads)?;
    let mut logits = vec![0f32; llm.vocab()];
    let t0 = Instant::now();

    if sliding {
        // 连续滑动上下文：窗口 = ctx，KV 环形复用，位置可连续超过 ctx（上限 max_pos）
        if n_tok <= ctx {
            return Err(format!("滑动上下文需要 token 数 > ctx（当前 {n_tok} ≤ {ctx}）"));
        }
        let win = ctx;
        llm.set_window(win);
        let mut nll = 0f64;
        let mut nll2 = 0f64;
        let mut scored = 0usize;
        let mut trace: Vec<f64> = Vec::new();

        llm.step(ids[0], 0, &mut logits)?;
        for i in 0..n_tok - 1 {
            // 当前 logits 来自 step(ids[i], i)，预测 ids[i+1]
            if i >= win - 1 {
                let v = nll_of(&logits, ids[i + 1] as usize);
                nll += v;
                nll2 += v * v;
                scored += 1;
                if scored % win == 0 {
                    trace.push((nll / scored as f64).exp());
                }
            }
            if i + 1 < n_tok - 1 {
                llm.step(ids[i + 1], i + 1, &mut logits)?;
            }
        }
        for (i, p) in trace.iter().enumerate() {
            eprintln!("  [{}]{:.4},", i + 1, p);
        }
        let loss = nll / scored as f64;
        let ppl = loss.exp();
        let std = ((nll2 / scored as f64 - loss * loss).max(0.0) / scored as f64).sqrt();
        println!(
            "tokens={} ctx={} window={} scored={} loss={:.4} nats/tok (±{:.4}) PPL={:.4} 用时 {:.2}s（滑动上下文，{}）",
            n_tok,
            ctx,
            win,
            scored,
            loss,
            std,
            ppl,
            t0.elapsed().as_secs_f64(),
            file
        );
        return Ok(());
    }

    // ---- cold：无跨上下文（原协议，保持不变） ----
    let n_chunk = n_tok / ctx;
    if n_chunk < 1 {
        return Err(format!("token 数 {} 不足 ctx={} 的一块", n_tok, ctx));
    }
    let first = ctx / 2; // llama-perplexity: 只统计窗口后半段

    let mut nll = 0f64;
    let mut nll2 = 0f64;
    let mut scored = 0usize;
    let mut chunk_ppls = Vec::new();

    for ci in 0..n_chunk {
        let start = ci * ctx;
        let mut chunk = ids[start..start + ctx].to_vec();
        chunk[0] = BOS; // llama-perplexity 每块块首插入/替换为 BOS
        llm.step(chunk[0], 0, &mut logits)?;
        for pos in 1..ctx - 1 {
            let v = nll_of(&logits, chunk[pos] as usize);
            if pos >= first {
                nll += v;
                nll2 += v * v;
                scored += 1;
            }
            llm.step(chunk[pos], pos, &mut logits)?;
        }
        // 与 llama-perplexity 一致：[i] 为累积到第 i 块的 PPL
        chunk_ppls.push((nll / scored as f64).exp());
    }
    for (i, p) in chunk_ppls.iter().enumerate() {
        eprintln!("  [{}]{:.4},", i + 1, p);
    }
    let loss = nll / scored as f64;
    let ppl = loss.exp();
    let std = ((nll2 / scored as f64 - loss * loss).max(0.0) / scored as f64).sqrt();
    println!(
        "tokens={} chunks={} scored={} loss={:.4} nats/tok (±{:.4}) PPL={:.4} 用时 {:.2}s（{}）",
        n_tok,
        n_chunk,
        scored,
        loss,
        std,
        ppl,
        t0.elapsed().as_secs_f64(),
        file
    );
    Ok(())
}
