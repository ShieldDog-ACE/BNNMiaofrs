//! bnn-native — 推理框架（`InferenceFramework/`）的 Rust 绑定
//!
//! 职责（准则五：调用层一律 Rust）：
//!   1. 把 `InferenceFramework` 的 C 内核注册进 `bnn_core::ffi::KernelAbi`，
//!      之后 `bnn_core::engine::InferenceSession` 会自动走原生 AVX2/NEON/SSE2 内核；
//!   2. 提供 `NativeModel`：由 C 侧的图执行器加载 `.bnn` 并推理，
//!      用于和 Rust 引擎交叉验证（同一模型、两条独立实现路径）。
//!
//! 当构建环境缺少 C 工具链时，本 crate 退化为桩（`AVAILABLE == false`），
//! workspace 依旧可以编译，只是内核不会注册。

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(bnn_native)]
pub(crate) mod sys {
    use std::ffi::{c_char, c_int};

    /// C 侧 `bnn_shape`（三个 int32，按值传递，与 C ABI 布局一致）
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct BnnShape {
        pub c: i32,
        pub h: i32,
        pub w: i32,
    }

    /// C 侧 `struct bnn_graph`（对 Rust 不透明）
    #[repr(C)]
    pub struct BnnGraph {
        _private: [u8; 0],
    }

    extern "C" {
        pub fn bnn_kernel_init_cpu();
        pub fn bnn_isa_name() -> *const c_char;
        pub fn bnn_abi_version() -> u32;

        pub fn bnn_popcount(words: *const u64, nbits: usize) -> c_int;
        pub fn bnn_binary_dot(a: *const u64, b: *const u64, nbits: usize) -> c_int;
        pub fn bnn_pack_signs(signs: *const i8, out: *mut u64, n: usize);
        pub fn bnn_binary_gemm(
            input: *const u64,
            weights: *const u64,
            out: *mut i32,
            in_bits: usize,
            out_dim: usize,
        );

        pub fn bnn_model_load(path: *const c_char, err: *mut c_char, errlen: usize) -> *mut BnnGraph;
        pub fn bnn_graph_free(g: *mut BnnGraph);
        pub fn bnn_graph_n_layers(g: *const BnnGraph) -> c_int;
        pub fn bnn_graph_output_dim(g: *const BnnGraph) -> usize;
        pub fn bnn_graph_run(
            g: *const BnnGraph,
            input: *const i8,
            n_in: usize,
            out: *mut f32,
            n_out: usize,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        pub fn bnn_model_summary(
            path: *const c_char,
            buf: *mut c_char,
            buflen: usize,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;

        /* 图构建与保存（Rust 编排、C 侧执行与序列化，单一格式实现源头） */
        pub fn bnn_graph_new(input: BnnShape, err: *mut c_char, errlen: usize) -> *mut BnnGraph;
        pub fn bnn_graph_add_dense(
            g: *mut BnnGraph,
            name: *const c_char,
            in_bits: i32,
            out_dim: i32,
            weights: *const u64,
            weights_len: usize,
            bias: *const i32,
            bias_len: i32,
            scale: f32,
            sign_out: c_int,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        #[allow(clippy::too_many_arguments)]
        pub fn bnn_graph_add_conv2d(
            g: *mut BnnGraph,
            name: *const c_char,
            in_c: i32,
            in_h: i32,
            in_w: i32,
            out_c: i32,
            kh: i32,
            kw: i32,
            sh: i32,
            sw: i32,
            pad: i32,
            weights: *const u64,
            weights_len: usize,
            bias: *const i32,
            bias_len: i32,
            scale: f32,
            sign_out: c_int,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        pub fn bnn_graph_add_maxpool(
            g: *mut BnnGraph,
            name: *const c_char,
            k: i32,
            s: i32,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        pub fn bnn_graph_add_binarize(
            g: *mut BnnGraph,
            name: *const c_char,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        pub fn bnn_graph_add_flatten(
            g: *mut BnnGraph,
            name: *const c_char,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
        pub fn bnn_model_save(
            g: *const BnnGraph,
            path: *const c_char,
            version: c_int,
            err: *mut c_char,
            errlen: usize,
        ) -> c_int;
    }
}

#[cfg(not(bnn_native))]
pub(crate) mod sys {
    use std::ffi::{c_char, c_int};

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct BnnShape {
        pub c: i32,
        pub h: i32,
        pub w: i32,
    }

    #[repr(C)]
    pub struct BnnGraph {
        _private: [u8; 0],
    }

    pub unsafe fn bnn_kernel_init_cpu() {}
    pub unsafe fn bnn_isa_name() -> *const c_char {
        std::ptr::null()
    }
    pub unsafe fn bnn_abi_version() -> u32 {
        0
    }
    pub unsafe fn bnn_model_load(
        _path: *const c_char,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnGraph {
        std::ptr::null_mut()
    }
    pub unsafe fn bnn_graph_free(_g: *mut BnnGraph) {}
    pub unsafe fn bnn_graph_n_layers(_g: *const BnnGraph) -> c_int {
        0
    }
    pub unsafe fn bnn_graph_output_dim(_g: *const BnnGraph) -> usize {
        0
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_run(
        _g: *const BnnGraph,
        _input: *const i8,
        _n_in: usize,
        _out: *mut f32,
        _n_out: usize,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    pub unsafe fn bnn_model_summary(
        _path: *const c_char,
        _buf: *mut c_char,
        _buflen: usize,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }

    pub unsafe fn bnn_graph_new(
        _input: BnnShape,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnGraph {
        std::ptr::null_mut()
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_add_dense(
        _g: *mut BnnGraph,
        _name: *const c_char,
        _in_bits: i32,
        _out_dim: i32,
        _weights: *const u64,
        _weights_len: usize,
        _bias: *const i32,
        _bias_len: i32,
        _scale: f32,
        _sign_out: c_int,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_add_conv2d(
        _g: *mut BnnGraph,
        _name: *const c_char,
        _in_c: i32,
        _in_h: i32,
        _in_w: i32,
        _out_c: i32,
        _kh: i32,
        _kw: i32,
        _sh: i32,
        _sw: i32,
        _pad: i32,
        _weights: *const u64,
        _weights_len: usize,
        _bias: *const i32,
        _bias_len: i32,
        _scale: f32,
        _sign_out: c_int,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_add_maxpool(
        _g: *mut BnnGraph,
        _name: *const c_char,
        _k: i32,
        _s: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_add_binarize(
        _g: *mut BnnGraph,
        _name: *const c_char,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn bnn_graph_add_flatten(
        _g: *mut BnnGraph,
        _name: *const c_char,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
    pub unsafe fn bnn_model_save(
        _g: *const BnnGraph,
        _path: *const c_char,
        _version: c_int,
        _err: *mut c_char,
        _errlen: usize,
    ) -> c_int {
        -7
    }
}

use std::ffi::{CStr, CString};

mod graph;
pub use graph::{GraphBuilder, Shape, model_summary};

/// 可复用的 C 错误缓冲（256 字节，C 侧以 NUL 结尾写入）。
pub(crate) struct LazyErr {
    buf: [std::ffi::c_char; 256],
}

impl LazyErr {
    pub(crate) fn new() -> Self {
        Self {
            buf: [0 as std::ffi::c_char; 256],
        }
    }

    pub(crate) fn as_ptr(&self) -> *mut std::ffi::c_char {
        self.buf.as_ptr() as *mut std::ffi::c_char
    }

    pub(crate) fn cap(&self) -> usize {
        self.buf.len()
    }

    pub(crate) fn get(&self) -> String {
        let text = unsafe { CStr::from_ptr(self.buf.as_ptr()) }
            .to_string_lossy()
            .trim()
            .to_string();
        if text.is_empty() {
            "未知错误".to_string()
        } else {
            text
        }
    }
}

/// 本次构建是否成功编译并链接了原生内核。
pub const AVAILABLE: bool = cfg!(bnn_native);

/// C 内核 ABI 版本（桩模式下为 0）。
pub fn abi_version() -> u32 {
    unsafe { sys::bnn_abi_version() }
}

/// 原生内核选中的指令集名（`avx2` / `ssse3` / `popcnt` / `sse2-32` / `neon` / `scalar`）。
pub fn isa_name() -> Option<&'static str> {
    unsafe {
        let p = sys::bnn_isa_name();
        if p.is_null() {
            return None;
        }
        CStr::from_ptr(p).to_str().ok()
    }
}

/// 把推理框架内核注册到 Rust 调用层。
///
/// 成功后可经 `bnn_core::kernel::best_kernel()` 使用原生实现；
/// 重复调用只生效一次（`OnceLock` 语义）。
pub fn register() -> Result<(), String> {
    if !AVAILABLE {
        return Err("bnn-native 未编译（缺少 C 工具链或 InferenceFramework 源码）".to_string());
    }
    unsafe {
        sys::bnn_kernel_init_cpu();
        let abi = bnn_core::ffi::KernelAbi {
            name: "bnn-infer-native",
            popcount: sys::bnn_popcount,
            binary_dot: sys::bnn_binary_dot,
            pack_signs: sys::bnn_pack_signs,
            binary_gemm: sys::bnn_binary_gemm,
        };
        bnn_core::ffi::register_kernel(abi).map_err(|e| e.to_string())
    }
}

fn c_error(buf: &[std::ffi::c_char]) -> String {
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
    let text = s.to_string_lossy().trim().to_string();
    if text.is_empty() {
        "未知错误".to_string()
    } else {
        text
    }
}

/// 由 C 侧图执行器加载的模型句柄（RAII：Drop 时释放）。
pub struct NativeModel {
    graph: *mut sys::BnnGraph,
}

// C 侧图对象在推理期间只读（bnn_graph_run 接受 const 指针），可安全跨线程共享。
unsafe impl Send for NativeModel {}
unsafe impl Sync for NativeModel {}

impl NativeModel {
    /// 从 `.bnn`（BNN1）或 `.bnn2`（BNN2）文件加载。
    pub fn load(path: &str) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-native 未编译".to_string());
        }
        let cpath = CString::new(path).map_err(|e| format!("路径含 NUL: {e}"))?;
        let mut err = [0 as std::ffi::c_char; 256];
        let graph = unsafe { sys::bnn_model_load(cpath.as_ptr(), err.as_mut_ptr(), err.len()) };
        if graph.is_null() {
            return Err(c_error(&err));
        }
        Ok(Self { graph })
    }

    pub fn n_layers(&self) -> usize {
        unsafe { sys::bnn_graph_n_layers(self.graph).max(0) as usize }
    }

    pub fn output_dim(&self) -> usize {
        unsafe { sys::bnn_graph_output_dim(self.graph) }
    }

    /// 按 ±1 符号序列推理，返回 logits。
    pub fn run(&self, signs: &[i8]) -> Result<Vec<f32>, String> {
        let n_out = self.output_dim();
        if n_out == 0 {
            return Err("模型输出维度为 0".to_string());
        }
        let mut out = vec![0f32; n_out];
        let mut err = [0 as std::ffi::c_char; 256];
        let rc = unsafe {
            sys::bnn_graph_run(
                self.graph,
                signs.as_ptr(),
                signs.len(),
                out.as_mut_ptr(),
                out.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            return Err(c_error(&err));
        }
        Ok(out)
    }
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        unsafe { sys::bnn_graph_free(self.graph) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_is_idempotent() {
        if !AVAILABLE {
            return;
        }
        assert!(register().is_ok());
        assert!(register().is_ok());
        assert!(isa_name().is_some());
        assert_eq!(abi_version(), 1);
    }

    #[test]
    fn dot_matches_rust_reference() {
        if !AVAILABLE {
            return;
        }
        register().ok();
        let a = [0x0123_4567_89AB_CDEFu64, 0xFEDC_BA98_7654_3210];
        let b = [0x0123_4567_89AB_CDEFu64, 0x0F0F_0F0F_0F0F_0F0Fu64];

        let abi = bnn_core::ffi::registered_kernel().expect("内核已注册");
        let got = unsafe { (abi.binary_dot)(a.as_ptr(), b.as_ptr(), 128) };
        let expect = bnn_core::bits::binary_dot(&a, &b, 128);
        assert_eq!(got, expect);

        let pc_native = unsafe { (abi.popcount)(a.as_ptr(), 128) };
        assert_eq!(pc_native as u32, bnn_core::bits::popcount_slice(&a, 128));
    }
}
