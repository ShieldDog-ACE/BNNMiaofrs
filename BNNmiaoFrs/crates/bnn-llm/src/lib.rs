//! bnn-llm — BitNet b1.58-2B-4T 推理的 Rust 调用层
//!
//! 分层（准则五）：
//!   - 计算（三值 W1A8 线性、BF16 lm_head、注意力、KV cache）在
//!     `InferenceFramework/llm/` 的纯 C 内核里；
//!   - 本 crate 负责 FFI 封装、BPE 分词（`tokenizer`）、采样。
//!
//! 缺少 C 工具链时退化为桩（`AVAILABLE == false`），workspace 仍可编译。

pub mod paths;
pub mod tokenizer;

use std::ffi::CString;
use std::os::raw::c_char;
use std::time::{SystemTime, UNIX_EPOCH};

pub use tokenizer::Tokenizer;

pub const AVAILABLE: bool = cfg!(bnn_llm_native);

#[repr(C)]
pub struct BnnLlm {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct LlmStats {
    pub n_layers: i32,
    pub hidden: i32,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub ffn: i32,
    pub vocab: i32,
    pub ctx: i32,
    pub max_pos: i32,
    pub threads: i32,
    pub isa_avx2: i32,
    pub steps: u64,
    pub t_total_ms: f64,
    pub t_qlinear_ms: f64,
    pub t_attn_ms: f64,
    pub t_lmhead_ms: f64,
    pub t_other_ms: f64,
}

impl LlmStats {
    pub fn ms_per_token(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.t_total_ms / self.steps as f64
        }
    }
}

#[cfg(bnn_llm_native)]
mod sys {
    use super::{BnnLlm, LlmStats};
    use std::os::raw::c_char;

    extern "C" {
        pub fn bnn_llm_load(
            model_dir: *const c_char,
            ctx: i32,
            threads: i32,
            err: *mut c_char,
            errlen: usize,
        ) -> *mut BnnLlm;
        pub fn bnn_llm_free(m: *mut BnnLlm);
        pub fn bnn_llm_reset(m: *mut BnnLlm);
        pub fn bnn_llm_set_window(m: *mut BnnLlm, win: i32) -> i32;
        pub fn bnn_llm_get_window(m: *const BnnLlm) -> i32;
        pub fn bnn_llm_step(
            m: *mut BnnLlm,
            token: i32,
            pos: i32,
            out_logits: *mut f32,
            err: *mut c_char,
            errlen: usize,
        ) -> i32;
        pub fn bnn_llm_prefill(
            m: *mut BnnLlm,
            tokens: *const i32,
            n: i32,
            pos: i32,
            out_logits: *mut f32,
            err: *mut c_char,
            errlen: usize,
        ) -> i32;
        pub fn bnn_llm_vocab(m: *const BnnLlm) -> i32;
        pub fn bnn_llm_get_stats(m: *const BnnLlm, out: *mut LlmStats);
        pub fn bnn_llm_inspect(
            model_dir: *const c_char,
            buf: *mut c_char,
            buflen: usize,
            err: *mut c_char,
            errlen: usize,
        ) -> i32;
        pub fn bnn_llm_convert(
            model_dir: *const c_char,
            out_path: *const c_char,
            lm_mode: i32,
            err: *mut c_char,
            errlen: usize,
        ) -> i32;
    }
}

#[cfg(not(bnn_llm_native))]
mod sys {
    use super::{BnnLlm, LlmStats};
    use std::os::raw::c_char;

    pub unsafe fn bnn_llm_load(
        _model_dir: *const c_char,
        _ctx: i32,
        _threads: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnLlm {
        std::ptr::null_mut()
    }
    pub unsafe fn bnn_llm_free(_m: *mut BnnLlm) {}
    pub unsafe fn bnn_llm_reset(_m: *mut BnnLlm) {}
    pub unsafe fn bnn_llm_set_window(_m: *mut BnnLlm, _win: i32) -> i32 {
        -1
    }
    pub unsafe fn bnn_llm_get_window(_m: *const BnnLlm) -> i32 {
        0
    }
    pub unsafe fn bnn_llm_step(
        _m: *mut BnnLlm,
        _token: i32,
        _pos: i32,
        _out_logits: *mut f32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        -1
    }
    pub unsafe fn bnn_llm_prefill(
        _m: *mut BnnLlm,
        _tokens: *const i32,
        _n: i32,
        _pos: i32,
        _out_logits: *mut f32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        -1
    }
    pub unsafe fn bnn_llm_vocab(_m: *const BnnLlm) -> i32 {
        0
    }
    pub unsafe fn bnn_llm_get_stats(_m: *const BnnLlm, out: *mut LlmStats) {
        if !out.is_null() {
            *out = LlmStats::default();
        }
    }
    pub unsafe fn bnn_llm_inspect(
        _model_dir: *const c_char,
        _buf: *mut c_char,
        _buflen: usize,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        -1
    }
    pub unsafe fn bnn_llm_convert(
        _model_dir: *const c_char,
        _out_path: *const c_char,
        _lm_mode: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> i32 {
        -1
    }
}

fn cstring(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|_| format!("字符串包含 NUL: {s:?}"))
}

fn take_err(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

/// 加载 BitNet 模型目录。`ctx` 为 KV cache 容量，`threads` 为计算线程数。
pub struct Llm {
    ptr: *mut BnnLlm,
    vocab: usize,
}

// 独占使用（内部线程池生命周期由 C 侧管理；只在创建/销毁线程池的线程上操作）
unsafe impl Send for Llm {}

impl Llm {
    pub fn load(model_dir: &str, ctx: usize, threads: usize) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-llm C 内核未编译（缺少 C 工具链）".to_string());
        }
        let dir = cstring(model_dir)?;
        let mut err = [0 as c_char; 512];
        let ptr = unsafe {
            sys::bnn_llm_load(
                dir.as_ptr(),
                ctx as i32,
                threads as i32,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ptr.is_null() {
            return Err(take_err(&err));
        }
        let vocab = unsafe { sys::bnn_llm_vocab(ptr) };
        if vocab <= 0 {
            unsafe { sys::bnn_llm_free(ptr) };
            return Err("vocab 非法".to_string());
        }
        Ok(Self {
            ptr,
            vocab: vocab as usize,
        })
    }

    pub fn vocab(&self) -> usize {
        self.vocab
    }

    pub fn reset(&mut self) {
        unsafe { sys::bnn_llm_reset(self.ptr) };
    }

    /// 设置滑动窗口 KV 上下文大小（token 数）。
    /// 0 = 关闭（默认，完整上下文，pos 须 < ctx）；>0 = 连续滑动上下文，
    /// 注意力只读最近 win 个 token，pos 可连续超过 ctx（上限 max_pos）。
    pub fn set_window(&mut self, win: usize) {
        unsafe { sys::bnn_llm_set_window(self.ptr, win.min(i32::MAX as usize) as i32) };
    }

    /// 当前滑动窗口大小（0 = 完整上下文）。
    pub fn get_window(&self) -> usize {
        let w = unsafe { sys::bnn_llm_get_window(self.ptr) };
        if w < 0 { 0 } else { w as usize }
    }

    /// 前向一个 token（写入 KV 位置 pos），logits 写入 `out`（长度须 >= vocab）。
    pub fn step(&mut self, token: u32, pos: usize, out: &mut [f32]) -> Result<(), String> {
        if out.len() < self.vocab {
            return Err(format!("logits 缓冲长度 {} < vocab {}", out.len(), self.vocab));
        }
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            sys::bnn_llm_step(
                self.ptr,
                token as i32,
                pos as i32,
                out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(take_err(&err));
        }
        Ok(())
    }

    /// 批量前向一段 token（位置 pos 起连续写入 KV），只返回最后一个 token 的 logits。
    /// 语义等价于逐个 step 后取最后一次 logits。
    pub fn prefill(&mut self, tokens: &[u32], pos: usize, out: &mut [f32]) -> Result<(), String> {
        if tokens.is_empty() {
            return Err("prefill: tokens 为空".to_string());
        }
        if out.len() < self.vocab {
            return Err(format!("logits 缓冲长度 {} < vocab {}", out.len(), self.vocab));
        }
        let ids: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            sys::bnn_llm_prefill(
                self.ptr,
                ids.as_ptr(),
                ids.len() as i32,
                pos as i32,
                out.as_mut_ptr(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(take_err(&err));
        }
        Ok(())
    }

    pub fn stats(&self) -> LlmStats {
        let mut st = LlmStats::default();
        unsafe { sys::bnn_llm_get_stats(self.ptr, &mut st) };
        st
    }
}

impl Drop for Llm {
    fn drop(&mut self) {
        unsafe { sys::bnn_llm_free(self.ptr) };
    }
}

/// 转换为离线对齐格式（.bnnllm）：`lm_mode` 2（int2+重排）或 4（int4+重排）。
pub fn convert(model_dir: &str, out_path: &str, lm_mode: i32) -> Result<(), String> {
    if !AVAILABLE {
        return Err("bnn-llm C 内核未编译（缺少 C 工具链）".to_string());
    }
    let dir = cstring(model_dir)?;
    let out = cstring(out_path)?;
    let mut err = [0 as c_char; 512];
    let rc = unsafe {
        sys::bnn_llm_convert(
            dir.as_ptr(),
            out.as_ptr(),
            lm_mode,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if rc != 0 {
        let e = take_err(&err);
        return Err(if e.is_empty() {
            format!("llm-convert 失败 (rc={rc})")
        } else {
            e
        });
    }
    Ok(())
}

/// 只读检查模型目录，返回人类可读摘要。
pub fn inspect(model_dir: &str) -> Result<String, String> {
    if !AVAILABLE {
        return Err("bnn-llm C 内核未编译".to_string());
    }
    let dir = cstring(model_dir)?;
    let mut buf = vec![0 as c_char; 32768];
    let mut err = [0 as c_char; 512];
    let rc = unsafe {
        sys::bnn_llm_inspect(dir.as_ptr(), buf.as_mut_ptr(), buf.len(), err.as_mut_ptr(), err.len())
    };
    if rc != 0 {
        let e = take_err(&err);
        return Err(if e.is_empty() {
            format!("inspect 失败 (rc={rc})")
        } else {
            e
        });
    }
    Ok(take_err(&buf))
}

/* ------------------------------------------------------------------ */
/* 采样                                                                */
/* ------------------------------------------------------------------ */

/// 小型 xorshift 随机数发生器（无第三方依赖）。
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
        .fixed()
    }
    fn fixed(mut self) -> Self {
        if self.state == 0 {
            self.state = 0x1234_5678_9ABC_DEF1;
        }
        // 预热
        for _ in 0..4 {
            self.next_u64();
        }
        self
    }
    pub fn from_entropy() -> Self {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678);
        let s = t ^ ((std::process::id() as u64) << 32).wrapping_mul(0x9E37_79B9);
        Self::new(s)
    }
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// 从 logits 采样：
///   - `temp <= 0`：贪心（argmax）
///   - `top_k > 0`：仅保留概率最高的 k 个候选（先按 logit 选 top-k）
///   - `top_p` ∈ (0,1)：核采样（按概率降序累积到 top_p）
pub fn sample_logits(
    logits: &[f32],
    temp: f32,
    top_k: usize,
    top_p: f32,
    rng: &mut Rng,
) -> u32 {
    let v = logits.len();
    if v == 0 {
        return 0;
    }
    if temp <= 0.0 {
        let mut best = 0usize;
        for i in 1..v {
            if logits[i] > logits[best] {
                best = i;
            }
        }
        return best as u32;
    }

    let mut cand: Vec<(f32, u32)> = if top_k == 0 || top_k >= v {
        logits.iter().enumerate().map(|(i, &l)| (l, i as u32)).collect()
    } else {
        // 最小堆维护 top-k（按 logit，平局时保留较小 index）
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;
        #[derive(Copy, Clone, PartialEq)]
        struct Item(f32, u32);
        impl Eq for Item {}
        impl PartialOrd for Item {
            fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
                Some(self.cmp(o))
            }
        }
        impl Ord for Item {
            fn cmp(&self, o: &Self) -> Ordering {
                self.0
                    .partial_cmp(&o.0)
                    .unwrap_or(Ordering::Equal)
                    .then(self.1.cmp(&o.1))
            }
        }
        let mut heap: BinaryHeap<Item> = BinaryHeap::with_capacity(top_k.min(v));
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            if heap.len() < top_k {
                heap.push(Item(l, i as u32));
            } else if let Some(&min) = heap.peek() {
                if l > min.0 {
                    heap.pop();
                    heap.push(Item(l, i as u32));
                }
            }
        }
        heap.into_iter().map(|it| (it.0, it.1)).collect()
    };
    if cand.is_empty() {
        return 0;
    }
    cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));

    let max = cand[0].0;
    let mut probs: Vec<f32> = cand
        .iter()
        .map(|(l, _)| (((*l - max) / temp).clamp(-80.0, 0.0)).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return cand[0].1;
    }
    for p in &mut probs {
        *p /= sum;
    }
    let mut keep = probs.len();
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        keep = 0;
        for &p in &probs {
            cum += p;
            keep += 1;
            if cum >= top_p {
                break;
            }
        }
        if keep == 0 {
            keep = 1;
        }
    }
    let total: f32 = probs[..keep].iter().sum();
    let r = rng.next_f32() * total;
    let mut acc = 0.0f32;
    for i in 0..keep {
        acc += probs[i];
        if r <= acc {
            return cand[i].1;
        }
    }
    cand[keep - 1].1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_seeded_sampling() {
        let logits = [0.1f32, 3.0, 2.5, -1.0];
        let mut rng = Rng::new(42);
        assert_eq!(sample_logits(&logits, 0.0, 0, 1.0, &mut rng), 1);
        // temp>0 时只可能落在 top-2 内（top_k=2）
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            seen.insert(sample_logits(&logits, 0.8, 2, 0.9, &mut rng));
        }
        for id in seen {
            assert!(id == 1 || id == 2, "采样越界: {id}");
        }
    }

    #[test]
    fn stats_layout() {
        // repr(C) 字段顺序与 C 结构一致：11×i32（含 max_pos）+ 4B 对齐填充 + u64 + 5×f64
        assert_eq!(std::mem::size_of::<LlmStats>(), 11 * 4 + 4 + 8 + 5 * 8);
    }
}
