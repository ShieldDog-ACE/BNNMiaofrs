//! 架构抽象与分发 / Architecture abstraction and dispatch.
//!
//! 支持三大架构族：x64（x86_64）、arm（aarch64/armv7）、x86（i686 32-bit）。
//! 编译期由 build.rs 通过 cfg 选定；运行期可通过 [`Arch::host`] 查询。

use core::fmt;

/// 架构族。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arch {
    X64,
    Arm,
    X86,
    Unknown,
}

impl Arch {
    /// 编译目标架构（由 build.rs 注入的 cfg 决定）。
    #[cfg(bnn_x64)]
    pub const TARGET: Arch = Arch::X64;
    #[cfg(bnn_arm)]
    pub const TARGET: Arch = Arch::Arm;
    #[cfg(bnn_x86)]
    pub const TARGET: Arch = Arch::X86;
    #[cfg(not(any(bnn_x64, bnn_arm, bnn_x86)))]
    pub const TARGET: Arch = Arch::Unknown;

    /// 编译目标的三元组字符串。
    pub const TARGET_TRIPLE: &'static str = env!("BNN_TARGET");

    /// 架构规范名。
    pub const fn as_str(self) -> &'static str {
        match self {
            Arch::X64 => "x64",
            Arch::Arm => "arm",
            Arch::X86 => "x86",
            Arch::Unknown => "unknown",
        }
    }

    /// 对应的 Rust 目标三元组（典型 Linux 环境）。
    pub const fn triple(self) -> &'static str {
        match self {
            Arch::X64 => "x86_64-unknown-linux-gnu",
            Arch::Arm => "aarch64-unknown-linux-gnu",
            Arch::X86 => "i686-unknown-linux-gnu",
            Arch::Unknown => "unknown-unknown-unknown",
        }
    }

    /// SIMD 位宽提示（用于向量化位运算）。
    pub const fn simd_bits(self) -> usize {
        match self {
            Arch::X64 => 256, // AVX2
            Arch::Arm => 128, // NEON
            Arch::X86 => 128, // SSE2
            Arch::Unknown => 64,
        }
    }
}

impl fmt::Display for Arch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 返回所有受支持的架构。
pub const fn all() -> [Arch; 3] {
    [Arch::X64, Arch::Arm, Arch::X86]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_arch_is_known() {
        assert_ne!(Arch::TARGET, Arch::Unknown);
    }

    #[test]
    fn strings_are_stable() {
        assert_eq!(Arch::X64.as_str(), "x64");
        assert_eq!(Arch::Arm.as_str(), "arm");
        assert_eq!(Arch::X86.as_str(), "x86");
    }
}
