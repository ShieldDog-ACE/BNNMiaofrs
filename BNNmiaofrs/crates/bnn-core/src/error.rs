//! 统一错误类型 / Unified error type for the calling layer.

use core::fmt;

/// 调用层错误枚举。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BnnError {
    /// 维度不匹配（期望值，实际值）。
    DimMismatch { expected: usize, got: usize },
    /// 模型格式错误。
    BadModel(String),
    /// 不支持的目标架构。
    UnsupportedArch(String),
    /// 内核未注册 / 未找到。
    KernelUnavailable(String),
    /// I/O 错误描述（保持 no_std 友好，仅存字符串）。
    Io(String),
    /// 其他错误。
    Other(String),
}

impl fmt::Display for BnnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BnnError::DimMismatch { expected, got } => {
                write!(f, "维度不匹配：期望 {expected}，实际 {got}")
            }
            BnnError::BadModel(msg) => write!(f, "模型格式错误：{msg}"),
            BnnError::UnsupportedArch(a) => write!(f, "不支持的架构：{a}"),
            BnnError::KernelUnavailable(k) => write!(f, "内核不可用：{k}"),
            BnnError::Io(msg) => write!(f, "I/O 错误：{msg}"),
            BnnError::Other(msg) => write!(f, "错误：{msg}"),
        }
    }
}

impl std::error::Error for BnnError {}

/// 便捷结果别名。
pub type Result<T> = core::result::Result<T, BnnError>;
