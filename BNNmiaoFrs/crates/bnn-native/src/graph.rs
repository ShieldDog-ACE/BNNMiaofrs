//! 图构建器与模型摘要 —— 对 `InferenceFramework` 图 API 的安全封装
//!
//! 用途：Rust 侧编排（生成测试模型、组合层）时调用 C 侧构建与序列化，
//! 保证 BNN1/BNN2 两种容器只有**一份**实现（`InferenceFramework/src/model_io.c`），
//! Rust 不重复实现二进制格式。

use std::ffi::{c_char, CString};

use crate::sys;
use crate::LazyErr;

/// 张量形状（与 C 侧 `bnn_shape` 同布局）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub c: i32,
    pub h: i32,
    pub w: i32,
}

impl Shape {
    pub const fn new(c: i32, h: i32, w: i32) -> Self {
        Self { c, h, w }
    }

    pub fn count(&self) -> usize {
        if self.c <= 0 || self.h <= 0 || self.w <= 0 {
            0
        } else {
            self.c as usize * self.h as usize * self.w as usize
        }
    }

    fn to_c(self) -> sys::BnnShape {
        sys::BnnShape {
            c: self.c,
            h: self.h,
            w: self.w,
        }
    }
}

fn cname(name: &str) -> Result<CString, String> {
    CString::new(name).map_err(|e| format!("层名含 NUL: {e}"))
}

fn check(rc: i32, err: &LazyErr) -> Result<(), String> {
    if rc == 0 {
        Ok(())
    } else {
        Err(err.get())
    }
}

/// 顺序图构建器；Drop 时释放 C 侧对象。
pub struct GraphBuilder {
    g: *mut sys::BnnGraph,
    err: LazyErr,
}

unsafe impl Send for GraphBuilder {}

impl GraphBuilder {
    pub fn new(input: Shape) -> Result<Self, String> {
        if !crate::AVAILABLE {
            return Err("bnn-native 未编译".to_string());
        }
        let err = LazyErr::new();
        let g = unsafe { sys::bnn_graph_new(input.to_c(), err.as_ptr(), err.cap()) };
        if g.is_null() {
            return Err(err.get());
        }
        Ok(Self { g, err })
    }

    pub fn n_layers(&self) -> usize {
        unsafe { sys::bnn_graph_n_layers(self.g).max(0) as usize }
    }

    /// 全连接层：权重行主序、每行 `ceil(in_bits/64)` 个 u64。
    pub fn dense(
        &mut self,
        name: &str,
        in_bits: i32,
        out_dim: i32,
        weights: &[u64],
        bias: &[i32],
        scale: f32,
        sign_out: bool,
    ) -> Result<(), String> {
        let n = cname(name)?;
        let rc = unsafe {
            sys::bnn_graph_add_dense(
                self.g,
                n.as_ptr(),
                in_bits,
                out_dim,
                weights.as_ptr(),
                weights.len(),
                if bias.is_empty() { std::ptr::null() } else { bias.as_ptr() },
                bias.len() as i32,
                scale,
                sign_out as i32,
                self.err.as_ptr(),
                self.err.cap(),
            )
        };
        check(rc, &self.err)
    }

    /// 二值卷积层：权重 `[out_c][kh][kw][ceil(in_c/64)]`。
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        name: &str,
        in_c: i32,
        in_h: i32,
        in_w: i32,
        out_c: i32,
        kh: i32,
        kw: i32,
        sh: i32,
        sw: i32,
        pad: i32,
        weights: &[u64],
        bias: &[i32],
        scale: f32,
        sign_out: bool,
    ) -> Result<(), String> {
        let n = cname(name)?;
        let rc = unsafe {
            sys::bnn_graph_add_conv2d(
                self.g,
                n.as_ptr(),
                in_c,
                in_h,
                in_w,
                out_c,
                kh,
                kw,
                sh,
                sw,
                pad,
                weights.as_ptr(),
                weights.len(),
                if bias.is_empty() { std::ptr::null() } else { bias.as_ptr() },
                bias.len() as i32,
                scale,
                sign_out as i32,
                self.err.as_ptr(),
                self.err.cap(),
            )
        };
        check(rc, &self.err)
    }

    pub fn maxpool(&mut self, name: &str, k: i32, s: i32) -> Result<(), String> {
        let n = cname(name)?;
        let rc = unsafe {
            sys::bnn_graph_add_maxpool(self.g, n.as_ptr(), k, s, self.err.as_ptr(), self.err.cap())
        };
        check(rc, &self.err)
    }

    pub fn binarize(&mut self, name: &str) -> Result<(), String> {
        let n = cname(name)?;
        let rc = unsafe {
            sys::bnn_graph_add_binarize(self.g, n.as_ptr(), self.err.as_ptr(), self.err.cap())
        };
        check(rc, &self.err)
    }

    pub fn flatten(&mut self, name: &str) -> Result<(), String> {
        let n = cname(name)?;
        let rc = unsafe {
            sys::bnn_graph_add_flatten(self.g, n.as_ptr(), self.err.as_ptr(), self.err.cap())
        };
        check(rc, &self.err)
    }

    /// 保存为 BNN1（version=1，仅 DENSE）或 BNN2（version=2，全层）。
    pub fn save(&self, path: &str, version: i32) -> Result<(), String> {
        let p = CString::new(path).map_err(|e| format!("路径含 NUL: {e}"))?;
        let rc = unsafe {
            sys::bnn_model_save(self.g, p.as_ptr(), version, self.err.as_ptr(), self.err.cap())
        };
        check(rc, &self.err)
    }
}

impl Drop for GraphBuilder {
    fn drop(&mut self) {
        unsafe { sys::bnn_graph_free(self.g) }
    }
}

/// 读取模型摘要（由 C 侧格式化，BNN1/BNN2 通用）。
pub fn model_summary(path: &str) -> Result<String, String> {
    if !crate::AVAILABLE {
        return Err("bnn-native 未编译".to_string());
    }
    let p = CString::new(path).map_err(|e| format!("路径含 NUL: {e}"))?;
    let mut buf = vec![0i8; 64 * 1024];
    let err = LazyErr::new();
    let rc = unsafe {
        sys::bnn_model_summary(
            p.as_ptr(),
            buf.as_mut_ptr() as *mut c_char,
            buf.len(),
            err.as_ptr(),
            err.cap(),
        )
    };
    if rc != 0 {
        return Err(err.get());
    }
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    Ok(String::from_utf8_lossy(&bytes).trim_end().to_string())
}
