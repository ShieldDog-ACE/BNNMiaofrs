//! 构建期架构检测：x64 / arm / x86
//! 依据 TARGET 三元组判定目标架构族，向 Rust 代码暴露 cfg 与 env。

use std::env;

fn main() {
    let target = env::var("TARGET").unwrap_or_else(|_| "unknown".to_string());

    // 声明自定义 cfg，避免 unexpected_cfg 警告
    println!("cargo:rustc-check-cfg=cfg(bnn_x64)");
    println!("cargo:rustc-check-cfg=cfg(bnn_arm)");
    println!("cargo:rustc-check-cfg=cfg(bnn_x86)");

    let arch = if target.starts_with("x86_64") {
        println!("cargo:rustc-cfg=bnn_x64");
        "x64"
    } else if target.starts_with("aarch64") || target.starts_with("arm") {
        println!("cargo:rustc-cfg=bnn_arm");
        "arm"
    } else if target.starts_with("i686") || target.starts_with("i586") || target.starts_with("i386") {
        println!("cargo:rustc-cfg=bnn_x86");
        "x86"
    } else {
        "unknown"
    };

    println!("cargo:rustc-env=BNN_ARCH={arch}");
    println!("cargo:rustc-env=BNN_TARGET={target}");
}
