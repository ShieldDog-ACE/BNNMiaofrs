//! FFI 绑定层 / FFI binding layer.
//!
//! Rust 调用层通过本模块对接底层 C / C++ / 汇编内核。
//! 底层内核尚未提供时，使用运行时函数表注册；注册后即可由 [`crate::kernel::NativeKernel`] 调用。
//! 函数签名与 `include/bnn_kernel.h` 中的 C ABI 声明一一对应。
//!
//! 所有 ABI 函数均为纯 CPU、同步、无异常跨越边界（C ABI）。

use crate::error::{BnnError, Result};
use core::ffi::{c_char, c_int, c_void};

/// C ABI：popcount —— 统计 nbits 个有效位中置位数量。
pub type FnPopcount = unsafe extern "C" fn(*const u64, usize) -> c_int;

/// C ABI：二值点积 —— 返回 2*same - bits。
pub type FnBinaryDot = unsafe extern "C" fn(*const u64, *const u64, usize) -> c_int;

/// C ABI：位打包 —— 将 signs（长度 n，>0 为 +1）写入 out。
pub type FnPackSigns = unsafe extern "C" fn(*const i8, *mut u64, usize);

/// C ABI：二值矩阵乘（GEMM）—— out[o] = binary_dot(in, weights[o], in_bits)。
pub type FnBinaryGemm = unsafe extern "C" fn(
    *const u64, // input
    *const u64, // weights (row-major, packed)
    *mut i32,   // output
    usize,      // in_bits
    usize,      // out_dim
);

/// 底层内核函数表（C ABI 实现由 C/C++/汇编提供并注册）。
#[derive(Clone, Copy)]
pub struct KernelAbi {
    pub name: &'static str,
    pub popcount: FnPopcount,
    pub binary_dot: FnBinaryDot,
    pub pack_signs: FnPackSigns,
    pub binary_gemm: FnBinaryGemm,
}

// 函数指针是 Send + Sync（指向静态原生代码），注册表用静态变量持有。
unsafe impl Send for KernelAbi {}
unsafe impl Sync for KernelAbi {}

static REGISTRY: std::sync::OnceLock<KernelAbi> = std::sync::OnceLock::new();

/// 注册底层原生内核（通常由生成的 C/汇编绑定在初始化时调用一次）。
///
/// 使用 `OnceLock`：仅首次注册生效，之后并发只读，无数据竞争。
///
/// # Safety
/// 调用者必须保证传入的函数指针有效、线程安全，且遵循 `bnn_kernel.h` 的契约。
pub unsafe fn register_kernel(abi: KernelAbi) -> Result<()> {
    if abi.name.is_empty() {
        return Err(BnnError::Other("内核名不能为空".into()));
    }
    let _ = REGISTRY.set(abi); // 已注册则忽略重复注册
    Ok(())
}

/// 查询已注册的原生内核。
pub fn registered_kernel() -> Option<&'static KernelAbi> {
    REGISTRY.get()
}

/// 是否已注册原生内核。
pub fn has_native_kernel() -> bool {
    REGISTRY.get().is_some()
}

/// 仅供测试：在尚未注册时清空注册表。
///
/// # Panics
/// 若运行环境不支持重建 OnceLock，则不保证生效；单测中在首次注册前调用。
#[cfg(test)]
pub unsafe fn clear_kernel() {
    // OnceLock 无法真正“清空”。测试通过独立进程/单测串行执行保证首次注册前调用。
    // 这里不做任何事；若已有注册则保持不变（当前测试均不注册原生内核）。
}

/// C 内核头文件内容（编译期嵌入），供文档与外部构建使用。
pub const KERNEL_HEADER: &str = include_str!("../include/bnn_kernel.h");

/// 供 C 侧回调 Rust 的 opaque句柄占位（预留给未来的对象式 API）。
#[repr(C)]
pub struct OpaqueHandle {
    _private: [u8; 0],
}

/// 将 C 字符串安全的转为 Rust &str（仅用于错误信息）。
///
/// # Safety
/// ptr 必须为有效的 NUL 结尾 C 字符串。
pub unsafe fn cstr(ptr: *const c_char) -> Option<&'static str> {
    if ptr.is_null() {
        return None;
    }
    core::ffi::CStr::from_ptr(ptr).to_str().ok()
}

/// 复用 c_void 以避免未使用导入（保留供未来扩展）。
#[allow(dead_code)]
fn _void_marker(_: *mut c_void) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_is_embedded() {
        assert!(KERNEL_HEADER.contains("bnn_binary_dot"));
        assert!(KERNEL_HEADER.contains("bnn_popcount"));
    }

    #[test]
    fn registry_defaults_empty() {
        unsafe { clear_kernel() };
        assert!(!has_native_kernel());
    }
}
