//! 内核分发 / Kernel dispatch.
//!
//! 调用层统一通过 [`BnnKernel`] trait 访问计算内核：
//! - [`NativeKernel`]：调用已注册的 C/C++/汇编内核（经 FFI 函数表）。
//! - [`ReferenceKernel`]：纯 Rust 参考实现，保证任何架构下都能运行。
//!
//! `best()` 优先返回原生内核，未注册时回退到参考内核。

use crate::arch::Arch;
use crate::bits;
use crate::error::{BnnError, Result};

/// 计算内核 trait（所有方法纯 CPU）。
pub trait BnnKernel {
    /// 内核名称。
    fn name(&self) -> &'static str;
    /// 该内核针对的架构。
    fn arch(&self) -> Arch;
    /// popcount。
    fn popcount(&self, words: &[u64], bits: usize) -> u32;
    /// 二值点积。
    fn binary_dot(&self, a: &[u64], b: &[u64], bits: usize) -> i32;
    /// 位打包。
    fn pack_signs(&self, values: &[i8]) -> Vec<u64>;
    /// 二值矩阵乘（行主序权重）。
    fn binary_gemm(
        &self,
        input: &[u64],
        weights: &[u64],
        in_bits: usize,
        out_dim: usize,
    ) -> Vec<i32>;
}

/// 纯 Rust 参考内核（回退实现，三架构通用）。
pub struct ReferenceKernel;

impl BnnKernel for ReferenceKernel {
    fn name(&self) -> &'static str {
        "rust-reference"
    }
    fn arch(&self) -> Arch {
        Arch::TARGET
    }
    fn popcount(&self, words: &[u64], bits: usize) -> u32 {
        bits::popcount_slice(words, bits)
    }
    fn binary_dot(&self, a: &[u64], b: &[u64], bits: usize) -> i32 {
        bits::binary_dot(a, b, bits)
    }
    fn pack_signs(&self, values: &[i8]) -> Vec<u64> {
        bits::pack_signs(values)
    }
    fn binary_gemm(
        &self,
        input: &[u64],
        weights: &[u64],
        in_bits: usize,
        out_dim: usize,
    ) -> Vec<i32> {
        let wper = bits::words_for(in_bits);
        let mut out = Vec::with_capacity(out_dim);
        for o in 0..out_dim {
            let start = o * wper;
            let end = start + wper;
            out.push(bits::binary_dot(input, &weights[start..end], in_bits));
        }
        out
    }
}

/// 原生内核：通过 FFI 函数表调用底层 C/C++/汇编实现。
pub struct NativeKernel;

impl BnnKernel for NativeKernel {
    fn name(&self) -> &'static str {
        crate::ffi::registered_kernel()
            .map(|k| k.name)
            .unwrap_or("native(unregistered)")
    }
    fn arch(&self) -> Arch {
        Arch::TARGET
    }
    fn popcount(&self, words: &[u64], bits: usize) -> u32 {
        let abi = crate::ffi::registered_kernel().expect("原生内核未注册");
        unsafe { (abi.popcount)(words.as_ptr(), bits) as u32 }
    }
    fn binary_dot(&self, a: &[u64], b: &[u64], bits: usize) -> i32 {
        let abi = crate::ffi::registered_kernel().expect("原生内核未注册");
        unsafe { (abi.binary_dot)(a.as_ptr(), b.as_ptr(), bits) as i32 }
    }
    fn pack_signs(&self, values: &[i8]) -> Vec<u64> {
        let abi = crate::ffi::registered_kernel().expect("原生内核未注册");
        let mut out = vec![0u64; bits::words_for(values.len())];
        unsafe { (abi.pack_signs)(values.as_ptr(), out.as_mut_ptr(), values.len()) }
        out
    }
    fn binary_gemm(
        &self,
        input: &[u64],
        weights: &[u64],
        in_bits: usize,
        out_dim: usize,
    ) -> Vec<i32> {
        let abi = crate::ffi::registered_kernel().expect("原生内核未注册");
        let mut out = vec![0i32; out_dim];
        unsafe {
            (abi.binary_gemm)(
                input.as_ptr(),
                weights.as_ptr(),
                out.as_mut_ptr(),
                in_bits,
                out_dim,
            )
        }
        out
    }
}

/// 返回当前可用内核名称（原生优先）。
pub fn best_kernel_name() -> &'static str {
    if crate::ffi::has_native_kernel() {
        crate::ffi::registered_kernel().unwrap().name
    } else {
        "rust-reference"
    }
}

/// 构造最佳可用内核的盒子。
pub fn best_kernel() -> Box<dyn BnnKernel + Send + Sync> {
    if crate::ffi::has_native_kernel() {
        Box::new(NativeKernel)
    } else {
        Box::new(ReferenceKernel)
    }
}

/// 校验 GEMM 输入维度。
pub fn validate_gemm(in_bits: usize, out_dim: usize, weights_len: usize) -> Result<()> {
    let need = bits::words_for(in_bits) * out_dim;
    if weights_len < need {
        return Err(BnnError::DimMismatch {
            expected: need,
            got: weights_len,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_kernel_dot() {
        let k = ReferenceKernel;
        let a = k.pack_signs(&[1, -1, 1, -1]);
        let b = k.pack_signs(&[1, -1, 1, -1]);
        assert_eq!(k.binary_dot(&a, &b, 4), 4);
    }

    #[test]
    fn reference_kernel_gemm() {
        let k = ReferenceKernel;
        // 2 个输出，每个 4 位，全相同 -> dot=4
        let input = k.pack_signs(&[1, -1, 1, -1]);
        let w0 = k.pack_signs(&[1, -1, 1, -1]);
        let w1 = k.pack_signs(&[-1, 1, -1, 1]);
        let mut weights = w0;
        weights.extend_from_slice(&w1);
        let out = k.binary_gemm(&input, &weights, 4, 2);
        assert_eq!(out, vec![4, -4]);
    }

    #[test]
    fn fallback_when_no_native() {
        unsafe { crate::ffi::clear_kernel() };
        assert_eq!(best_kernel_name(), "rust-reference");
    }

    #[test]
    fn validate_weights() {
        assert!(validate_gemm(4, 2, 2).is_ok());
        assert!(validate_gemm(65, 2, 2).is_err());
    }
}
