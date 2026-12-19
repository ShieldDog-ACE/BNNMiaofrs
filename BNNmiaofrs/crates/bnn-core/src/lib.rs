//! # bnn-core
//!
//! AI-BNN 项目的 **Rust 调用层**（纯 CPU，兼容 x64 / arm / x86）。
//!
//! 本 crate 是调用层核心：对外提供推理会话、模型加载、位运算与内核分发；
//! 对内通过 FFI 契约（`ffi`、`include/bnn_kernel.h`）对接未来用 C/C++/汇编实现的内核。
//! 在原生内核注册之前，自动回退到纯 Rust 参考内核，保证全链路可用、可测。
//!
//! 遵循 `../../AI-BNN任务书/准则.md`：纯 CPU；仅 C/C++/Rust/汇编；三架构兼容；调用层 Rust。

pub mod arch;
pub mod bits;
pub mod engine;
pub mod error;
pub mod ffi;
pub mod kernel;
pub mod model;

pub use arch::Arch;
pub use engine::{BinaryLinear, BinaryNet, InferenceSession};
pub use error::{BnnError, Result};
pub use kernel::{best_kernel, best_kernel_name, BnnKernel};

/// 调用层版本。
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
