//! llm_cmd.rs — 基于自研推理框架运行 BitNet b1.58-2B-4T 的 CLI 编排
//!
//! 计算（三值 W1A8 线性、BF16 lm_head、注意力/KV cache）全部在
//! `InferenceFramework/llm/` 的 C 内核里；这里只做分词、采样与交互。

use bnn_llm::{sample_logits, Llm, Rng, Tokenizer};
use std::io::{self, BufRead, Write};
use std::time::Instant;

/// 默认模型目录：解析「依赖库」根目录后拼出（见 `bnn_llm::paths`）。
pub fn default_model_dir() -> String {
    bnn_llm::paths::default_model_dir()
}
const BOS: u32 = 128000;
const EOT: u32 = 128009;
const EOS_IDS: [u32; 2] = [128001, 128009];

fn opt(args: &[String], key: &str) -> Option<String> {
    args.iter()
        .position(|a| a == key)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn opt_usize(args: &[String], key: &str, def: usize) -> usize {
    opt(args, key).and_then(|s| s.parse().ok()).unwrap_or(def)
}

fn opt_f32(args: &[String], key: &str, def: f32) -> f32 {
    opt(args, key).and_then(|s| s.parse().ok()).unwrap_or(def)
}

fn default_threads() -> usize {
    // 内存带宽受限的访存型负载：超线程收益为负（12 逻辑核时 6 线程最快），
    // 默认取逻辑核数的一半，可用 --threads 覆盖。
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(6);
    if n > 6 {
        (n / 2).max(1)
    } else {
        n
    }
}

fn model_dir(args: &[String]) -> String {
    opt(args, "--model-dir").unwrap_or_else(default_model_dir)
}

/* ------------------------------------------------------------------ */
/* 流式打印（处理多字节 UTF-8 跨 token 的情况）                         */
/* ------------------------------------------------------------------ */

struct StreamPrinter<'a> {
    tok: &'a Tokenizer,
    bytes: Vec<u8>,
    printed: usize,
}

impl<'a> StreamPrinter<'a> {
    fn new(tok: &'a Tokenizer) -> Self {
        Self {
            tok,
            bytes: Vec::new(),
            printed: 0,
        }
    }
    fn push(&mut self, id: u32) {
        let b = self.tok.decode_bytes(&[id]);
        self.bytes.extend_from_slice(&b);
        self.flush(false);
    }
    fn flush(&mut self, final_flush: bool) {
        loop {
            if self.printed >= self.bytes.len() {
                break;
            }
            let slice = &self.bytes[self.printed..];
            match std::str::from_utf8(slice) {
                Ok(s) => {
                    let out = s.to_string();
                    self.printed = self.bytes.len();
                    if !out.is_empty() {
                        print!("{out}");
                        let _ = io::stdout().flush();
                    }
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        let out = String::from_utf8_lossy(&slice[..valid]).into_owned();
                        self.printed += valid;
                        print!("{out}");
                        let _ = io::stdout().flush();
                        continue;
                    }
                    if final_flush {
                        let out = String::from_utf8_lossy(&self.bytes[self.printed..]).into_owned();
                        self.printed = self.bytes.len();
                        if !out.is_empty() {
                            print!("{out}");
                            let _ = io::stdout().flush();
                        }
                    }
                    break;
                }
            }
        }
    }
    fn finish(&mut self) {
        self.flush(true);
    }
}

/* ------------------------------------------------------------------ */
/* llm-inspect                                                         */
/* ------------------------------------------------------------------ */

pub fn cmd_llm_inspect(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let summary = bnn_llm::inspect(&dir)?;
    print!("{summary}");
    let tok = Tokenizer::from_dir(&dir)?;
    println!(
        "分词器   : vocab={}（基础 {} + added {}），merges={}",
        tok.vocab_size(),
        tok.base_vocab_size(),
        tok.vocab_size().saturating_sub(tok.base_vocab_size() as usize),
        tok.merges_len()
    );
    let sample = "Hello, world!";
    let ids = tok.encode(sample);
    println!("编码样例 : {sample:?} → {ids:?}");
    println!("解码还原 : {:?}", tok.decode(&ids));
    println!("特殊符  : BOS={BOS} EOT={EOT}（chat 模板：User: …<|eot_id|>Assistant: ）");
    Ok(())
}

/* ------------------------------------------------------------------ */
/* llm-convert：生成离线对齐格式 .bnnllm                               */
/* ------------------------------------------------------------------ */

pub fn cmd_llm_convert(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let out = opt(args, "--out").unwrap_or_else(|| format!("{dir}/model.bnnllm"));
    let lm_mode: i32 = opt(args, "--lm-mode").and_then(|s| s.parse().ok()).unwrap_or(4);
    let t0 = Instant::now();
    bnn_llm::convert(&dir, &out, lm_mode)?;
    let sz = std::fs::metadata(&out).map(|m| m.len()).unwrap_or(0);
    println!(
        "已生成离线格式: {out}（{:.1} MB，lm_mode={}，耗时 {:.2} s）；之后 llm-bench/llm-gen/llm-chat 将自动 mmap 直读",
        sz as f64 / 1048576.0,
        lm_mode,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/* ------------------------------------------------------------------ */
/* 公共：加载模型 + 分词器                                             */
/* ------------------------------------------------------------------ */

struct Loaded {
    tok: Tokenizer,
    llm: Llm,
    logits: Vec<f32>,
    load_ms: f64,
    tok_ms: f64,
}

fn load_all(dir: &str, ctx: usize, threads: usize, window: usize) -> Result<Loaded, String> {
    let t0 = Instant::now();
    let tok = Tokenizer::from_dir(dir)?;
    let tok_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let mut llm = Llm::load(dir, ctx, threads)?;
    if window > 0 {
        llm.set_window(window);
    }
    let load_ms = t1.elapsed().as_secs_f64() * 1e3;
    let logits = vec![0f32; llm.vocab()];
    Ok(Loaded {
        tok,
        llm,
        logits,
        load_ms,
        tok_ms,
    })
}

fn feed_prompt(
    llm: &mut Llm,
    logits: &mut [f32],
    ids: &[u32],
    pos0: usize,
) -> Result<usize, String> {
    // 批量 prefill：权重一次读服务多个提示 token，只对最后一个 token 算 logits
    llm.prefill(ids, pos0, logits)?;
    Ok(pos0 + ids.len())
}

/* ------------------------------------------------------------------ */
/* llm-bench                                                           */
/* ------------------------------------------------------------------ */

pub fn cmd_llm_bench(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let threads = opt_usize(args, "--threads", default_threads());
    let ctx = opt_usize(args, "--ctx", 1024);
    let steps = opt_usize(args, "--steps", 32);
    let window = opt_usize(args, "--window", 0);
    let prompt = opt(args, "--prompt").unwrap_or_else(|| "The capital of France is".to_string());

    let mut ld = load_all(&dir, ctx, threads, window)?;
    let st0 = ld.llm.stats();
    println!("模型     : {dir}");
    println!(
        "结构     : {} 层, hidden={}, ffn={}, heads={}/{}, vocab={}",
        st0.n_layers, st0.hidden, st0.ffn, st0.n_heads, st0.n_kv_heads, st0.vocab
    );
    println!(
        "运行时   : threads={}, AVX2={}, ctx={}, 分词器加载 {:.0} ms, 模型加载 {:.0} ms",
        st0.threads,
        if st0.isa_avx2 != 0 { "是" } else { "否" },
        st0.ctx,
        ld.tok_ms,
        ld.load_ms
    );

    let mut prompt_ids = vec![BOS];
    prompt_ids.extend(ld.tok.encode(&prompt));
    let t_pre = Instant::now();
    let mut pos = feed_prompt(&mut ld.llm, &mut ld.logits, &prompt_ids, 0)?;
    let pre_ms = t_pre.elapsed().as_secs_f64() * 1e3;
    let s_pre = ld.llm.stats();
    println!(
        "prefill  : {} token, {:.1} ms ({:.2} ms/token)",
        prompt_ids.len(),
        pre_ms,
        pre_ms / prompt_ids.len() as f64
    );

    let limit = if window > 0 { st0.max_pos as usize } else { ctx };
    let max_steps = steps.min(limit.saturating_sub(pos + 1));
    let mut rng = Rng::new(0xC0FFEE);
    let mut gen = Vec::new();
    let t_dec = Instant::now();
    for _ in 0..max_steps {
        let next = sample_logits(&ld.logits, 0.0, 0, 1.0, &mut rng);
        gen.push(next);
        ld.llm.step(next, pos, &mut ld.logits)?;
        pos += 1;
    }
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1e3;
    let s = ld.llm.stats();
    let d_total = s.t_total_ms - s_pre.t_total_ms;
    let d_lin = s.t_qlinear_ms - s_pre.t_qlinear_ms;
    let d_attn = s.t_attn_ms - s_pre.t_attn_ms;
    let d_lm = s.t_lmhead_ms - s_pre.t_lmhead_ms;
    let d_other = s.t_other_ms - s_pre.t_other_ms;
    let n = max_steps.max(1) as f64;
    println!(
        "decode   : {} token, {:.1} ms, {:.2} ms/token → {:.2} tok/s（墙钟，含贪心采样）",
        max_steps,
        dec_ms,
        dec_ms / n,
        n / (dec_ms / 1e3)
    );
    println!(
        "前向分解 : 合计 {:.2} ms/token | 三值线性 {:.2} | 注意力 {:.2} | lm_head {:.2} | 其他 {:.2}",
        d_total / n,
        d_lin / n,
        d_attn / n,
        d_lm / n,
        d_other / n
    );
    let pn = prompt_ids.len() as f64;
    println!(
        "  [prefill 合计] {:>6.1} ms | lin {:>6.1} | attn {:>5.1} | lm {:>5.1} | other {:>5.1} (逐 token 均摊 {:.2} ms)",
        s_pre.t_total_ms - st0.t_total_ms,
        s_pre.t_qlinear_ms - st0.t_qlinear_ms,
        s_pre.t_attn_ms - st0.t_attn_ms,
        s_pre.t_lmhead_ms - st0.t_lmhead_ms,
        s_pre.t_other_ms - st0.t_other_ms,
        (s_pre.t_total_ms - st0.t_total_ms) / pn
    );
    println!("贪心输出 : {}", ld.tok.decode(&gen));
    Ok(())
}

/* ------------------------------------------------------------------ */
/* llm-gen（原始补全，非对话模板）                                     */
/* ------------------------------------------------------------------ */

pub fn cmd_llm_gen(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let prompt = opt(args, "--prompt").ok_or("用法: bnn llm-gen --prompt \"...\" [--max-new N] [--temp T] [--top-k K] [--top-p P] [--threads N]")?;
    let threads = opt_usize(args, "--threads", default_threads());
    let ctx = opt_usize(args, "--ctx", 1024);
    let window = opt_usize(args, "--window", 0);
    let max_new = opt_usize(args, "--max-new", 128);
    let temp = opt_f32(args, "--temp", 0.6);
    let top_k = opt_usize(args, "--top-k", 50);
    let top_p = opt_f32(args, "--top-p", 0.9);
    let mut rng = match opt(args, "--seed") {
        Some(s) => Rng::new(s.parse().unwrap_or(42)),
        None => Rng::from_entropy(),
    };

    let mut ld = load_all(&dir, ctx, threads, window)?;
    let limit = if window > 0 { ld.llm.stats().max_pos as usize } else { ctx };
    let mut ids = vec![BOS];
    ids.extend(ld.tok.encode(&prompt));
    let mut pos = feed_prompt(&mut ld.llm, &mut ld.logits, &ids, 0)?;
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut printer = StreamPrinter::new(&ld.tok);
    let mut generated = Vec::new();
    let t0 = Instant::now();
    for i in 0..max_new {
        let next = sample_logits(&ld.logits, temp, top_k, top_p, &mut rng);
        if EOS_IDS.contains(&next) {
            break;
        }
        printer.push(next);
        generated.push(next);
        if i + 1 >= max_new || pos >= limit {
            break;
        }
        ld.llm.step(next, pos, &mut ld.logits)?;
        pos += 1;
    }
    printer.finish();
    let dt = t0.elapsed().as_secs_f64();
    let n = generated.len().max(1) as f64;
    println!();
    println!(
        "—— {} token, {:.2} s, {:.2} tok/s（{} 线程）",
        generated.len(),
        dt,
        n / dt.max(1e-6),
        ld.llm.stats().threads
    );
    Ok(())
}

/* ------------------------------------------------------------------ */
/* llm-chat（多轮，KV cache 复用）                                     */
/* ------------------------------------------------------------------ */

pub fn cmd_llm_chat(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let threads = opt_usize(args, "--threads", default_threads());
    let ctx = opt_usize(args, "--ctx", 1024);
    let max_new = opt_usize(args, "--max-new", 256);
    let temp = opt_f32(args, "--temp", 0.6);
    let top_k = opt_usize(args, "--top-k", 50);
    let top_p = opt_f32(args, "--top-p", 0.9);
    let mut rng = match opt(args, "--seed") {
        Some(s) => Rng::new(s.parse().unwrap_or(42)),
        None => Rng::from_entropy(),
    };

    let mut ld = load_all(&dir, ctx, threads, 0)?;
    println!(
        "BitNet b1.58-2B-4T 已加载（{} 层 / {} 线程 / ctx {} / 加载 {:.0} ms）",
        ld.llm.stats().n_layers,
        ld.llm.stats().threads,
        ld.llm.stats().ctx,
        ld.load_ms
    );
    println!("输入消息回车发送；/reset 清空上下文，/exit 退出。\n");

    let mut pos = 0usize;
    let mut turn = 0usize;
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("你> ");
        let _ = io::stdout().flush();
        let Some(line) = lines.next() else {
            break;
        };
        let line = line.map_err(|e| format!("读取输入失败: {e}"))?;
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg == "/exit" || msg == "/quit" {
            break;
        }
        if msg == "/reset" {
            ld.llm.reset();
            pos = 0;
            turn = 0;
            println!("（上下文已清空）\n");
            continue;
        }
        if msg == "/help" {
            println!("命令: /reset 清空上下文，/exit 退出；其余内容作为用户消息发送。\n");
            continue;
        }

        // 构造本轮增量 token：首轮含 BOS；后续轮依赖上一轮已喂入的 <|eot_id|>
        let mut turn_ids: Vec<u32> = Vec::new();
        if pos == 0 {
            turn_ids.push(BOS);
        }
        turn_ids.extend(ld.tok.encode(&format!("User: {msg}")));
        turn_ids.push(EOT);
        turn_ids.extend(ld.tok.encode("Assistant: "));

        if pos + turn_ids.len() + 2 >= ctx {
            println!("（上下文已满，请输入 /reset 清空后继续）\n");
            continue;
        }

        // 喂入本轮提示（批量 prefill）
        ld.llm.prefill(&turn_ids, pos, &mut ld.logits)?;
        pos += turn_ids.len();

        print!("AI> ");
        let _ = io::stdout().flush();
        let mut printer = StreamPrinter::new(&ld.tok);
        let mut generated: Vec<u32> = Vec::new();
        let mut ended_with_eot = false;
        let t0 = Instant::now();
        for _ in 0..max_new {
            let next = sample_logits(&ld.logits, temp, top_k, top_p, &mut rng);
            if EOS_IDS.contains(&next) {
                // 把结束符也写入 KV，供下一轮续接
                if pos < ctx {
                    ld.llm.step(next, pos, &mut ld.logits)?;
                    pos += 1;
                }
                ended_with_eot = next == EOT;
                break;
            }
            printer.push(next);
            generated.push(next);
            if pos >= ctx {
                break;
            }
            // 每个已输出的 token 都写入 KV；到上限时最后一个也已写入
            ld.llm.step(next, pos, &mut ld.logits)?;
            pos += 1;
        }
        printer.finish();
        // 若因长度上限/其他 EOS 结束，补一个 <|eot_id|> 作为助手轮结束符
        if !ended_with_eot && pos < ctx {
            ld.llm.step(EOT, pos, &mut ld.logits)?;
            pos += 1;
        }
        let dt = t0.elapsed().as_secs_f64();
        let n = generated.len().max(1) as f64;
        println!(
            "\n（{} token，{:.2} s，{:.2} tok/s；上下文 {}/{}）\n",
            generated.len(),
            dt,
            n / dt.max(1e-6),
            pos,
            ctx
        );
        turn += 1;
        let _ = turn;
    }
    println!("再见。");
    Ok(())
}

/* ------------------------------------------------------------------ */
/* llm-mem：分阶段内存剖析 / 泄漏与回收验证                             */
/* ------------------------------------------------------------------ */

#[derive(Clone, Copy, Default)]
struct MemInfo {
    rss_kb: u64,
    hwm_kb: u64,
    anon_kb: u64,
    file_kb: u64,
    shmem_kb: u64,
    huge_kb: u64,
}

fn proc_status_kb(key: &str) -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix(key) {
            let rest = rest.trim_start_matches(':').trim();
            if let Some(num) = rest.split_whitespace().next() {
                if let Ok(v) = num.parse::<u64>() {
                    return v;
                }
            }
        }
    }
    0
}

fn read_mem() -> MemInfo {
    let mut m = MemInfo {
        rss_kb: proc_status_kb("VmRSS"),
        hwm_kb: proc_status_kb("VmHWM"),
        anon_kb: proc_status_kb("RssAnon"),
        file_kb: proc_status_kb("RssFile"),
        shmem_kb: proc_status_kb("RssShmem"),
        huge_kb: 0,
    };
    if let Ok(s) = std::fs::read_to_string("/proc/self/smaps_rollup") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("AnonHugePages:") {
                if let Some(num) = rest.split_whitespace().next() {
                    m.huge_kb = num.parse().unwrap_or(0);
                }
            }
        }
    }
    m
}

extern "C" {
    fn malloc_trim(pad: usize) -> i32;
}

fn maybe_trim(enabled: bool) {
    if enabled {
        unsafe {
            let _ = malloc_trim(0);
        }
    }
}

fn fd_count() -> usize {
    std::fs::read_dir("/proc/self/fd").map(|it| it.count()).unwrap_or(0)
}

fn print_mem(stage: &str, m: MemInfo) {
    println!(
        "  [{stage:<18}] RSS={:>7.1} MiB  HWM={:>7.1} MiB  匿名={:>7.1}  文件={:>7.1}  共享={:>5.1}  THP={:>6.1}  FD={}",
        m.rss_kb as f64 / 1024.0,
        m.hwm_kb as f64 / 1024.0,
        m.anon_kb as f64 / 1024.0,
        m.file_kb as f64 / 1024.0,
        m.shmem_kb as f64 / 1024.0,
        m.huge_kb as f64 / 1024.0,
        fd_count(),
    );
}

pub fn cmd_llm_mem(args: &[String]) -> Result<(), String> {
    if !bnn_llm::AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".into());
    }
    let dir = model_dir(args);
    let threads = opt_usize(args, "--threads", default_threads());
    let ctx = opt_usize(args, "--ctx", 1024);
    let steps = opt_usize(args, "--steps", 16);
    let cycles = opt_usize(args, "--cycles", 1);
    let trim = args.iter().any(|a| a == "--trim");
    let prompt = opt(args, "--prompt").unwrap_or_else(|| "The capital of France is".to_string());

    println!("模型目录 : {dir}");
    println!("配置     : threads={threads} ctx={ctx} steps={steps} cycles={cycles} trim={trim}");
    let m_start = read_mem();
    print_mem("start", m_start);

    for c in 0..cycles {
        println!("-- cycle {}/{} --", c + 1, cycles);
        let t0 = Instant::now();
        let tok = Tokenizer::from_dir(&dir)?;
        let tok_ms = t0.elapsed().as_secs_f64() * 1e3;
        print_mem("tokenizer_loaded", read_mem());
        println!("  分词器加载 {:.0} ms", tok_ms);

        let t1 = Instant::now();
        let mut llm = Llm::load(&dir, ctx, threads)?;
        let load_ms = t1.elapsed().as_secs_f64() * 1e3;
        print_mem("model_loaded", read_mem());
        println!("  模型加载   {:.0} ms", load_ms);

        let mut logits = vec![0f32; llm.vocab()];
        let mut ids = vec![BOS];
        ids.extend(tok.encode(&prompt));
        let t2 = Instant::now();
        llm.prefill(&ids, 0, &mut logits)?;
        let pre_ms = t2.elapsed().as_secs_f64() * 1e3;
        print_mem("prefill_done", read_mem());

        let mut pos = ids.len();
        let mut rng = Rng::new(0xC0FFEE);
        let t3 = Instant::now();
        let mut gen = Vec::new();
        for _ in 0..steps {
            let next = sample_logits(&logits, 0.0, 0, 1.0, &mut rng);
            gen.push(next);
            if pos >= ctx {
                break;
            }
            llm.step(next, pos, &mut logits)?;
            pos += 1;
        }
        let dec_ms = t3.elapsed().as_secs_f64() * 1e3;
        print_mem("decode_done", read_mem());
        let n = gen.len().max(1) as f64;
        println!(
            "  prefill {} tok {:.1} ms；decode {} tok {:.1} ms ({:.2} tok/s)；末尾文本 {:?}",
            ids.len(),
            pre_ms,
            gen.len(),
            dec_ms,
            n / (dec_ms / 1e3).max(1e-9),
            tok.decode(&gen[gen.len().saturating_sub(6)..])
        );

        drop(logits);
        drop(llm);
        maybe_trim(trim);
        print_mem("llm_dropped", read_mem());
        drop(tok);
        maybe_trim(trim);
        print_mem("tokenizer_dropped", read_mem());
    }
    Ok(())
}
