//! 构建脚本：把 `TrainingFramework/` 的 C 训练内核编译为静态库并链接进 Rust
//!
//! 只用 `std`（不引入 cc / cmake 等 crate，符合「零第三方依赖」）：
//!   1. 按目标三元组挑选编译器（x64/i686 用系统 cc，arm 用交叉编译器）
//!   2. 逐个编译 `TrainingFramework/src/*.c` 为 .o
//!   3. `ar rcs` 打包为 libbnn_train.a，向 cargo 声明链接参数（另需 -lm）
//!
//! 若工具链不可用，则打印告警并**不**声明 `bnn_train_native` cfg，
//! 此时 bnn-native 会退化为一组返回错误的桩函数，整个 workspace 仍可编译运行。

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn warn(msg: &str) {
    println!("cargo:warning={msg}");
}

fn arch_compiler(target: &str) -> Option<(&'static str, Vec<String>)> {
    if target.starts_with("x86_64") {
        let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
        return Some((Box::leak(cc.into_boxed_str()), vec![]));
    }
    if target.starts_with("i686") || target.starts_with("i586") {
        let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
        return Some((Box::leak(cc.into_boxed_str()), vec!["-m32".to_string()]));
    }
    if target.starts_with("aarch64") || target.starts_with("arm") {
        let cc = env::var("CROSS_CC").unwrap_or_else(|_| "aarch64-linux-gnu-gcc".to_string());
        return Some((Box::leak(cc.into_boxed_str()), vec![]));
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(bnn_train_native)");

    let target = env::var("TARGET").unwrap_or_default();
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let fw = root.join("TrainingFramework");
    let src_dir = fw.join("src");
    let inc_dir = fw.join("include");
    let infer_inc = root.join("InferenceFramework").join("include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", inc_dir.display());
    println!("cargo:rerun-if-changed={}", infer_inc.display());

    if !src_dir.is_dir() {
        warn("未找到 TrainingFramework/src，bnn-train 以桩模式编译");
        return;
    }

    let Some((cc, extra)) = arch_compiler(&target) else {
        warn(&format!("不支持的构建目标 {target}，bnn-train 以桩模式编译"));
        return;
    };

    let mut sources: Vec<PathBuf> = match fs::read_dir(&src_dir) {
        Ok(rd) => rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "c"))
            .collect(),
        Err(e) => {
            warn(&format!("读取 {} 失败: {e}", src_dir.display()));
            return;
        }
    };
    sources.sort();

    if sources.is_empty() {
        warn("TrainingFramework/src 下没有 .c 文件，bnn-train 以桩模式编译");
        return;
    }

    let mut objects: Vec<PathBuf> = Vec::with_capacity(sources.len());
    for src in &sources {
        let stem = src.file_stem().unwrap().to_string_lossy().to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let mut cmd = Command::new(cc);
        cmd.args(&extra)
            .args([
                "-O3",
                "-std=c11",
                "-fPIC",
                "-fvisibility=default",
                "-Wall",
                "-Wextra",
            ])
            .arg(format!("-I{}", inc_dir.display()))
            .arg(format!("-I{}", src_dir.display()))
            .arg(format!("-I{}", infer_inc.display()))
            .arg("-c")
            .arg(src)
            .arg("-o")
            .arg(&obj);
        match cmd.output() {
            Ok(o) if o.status.success() => objects.push(obj),
            Ok(o) => {
                warn(&format!(
                    "编译 {} 失败：{}",
                    src.display(),
                    String::from_utf8_lossy(&o.stderr).trim()
                ));
                return;
            }
            Err(e) => {
                warn(&format!("无法执行编译器 {cc}: {e}；bnn-train 以桩模式编译"));
                return;
            }
        }
    }

    let lib_path = out_dir.join("libbnn_train.a");
    let _ = fs::remove_file(&lib_path);
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let mut ar_cmd = Command::new(&ar);
    ar_cmd.arg("rcs").arg(&lib_path);
    for o in &objects {
        ar_cmd.arg(o);
    }
    match ar_cmd.output() {
        Ok(o) if o.status.success() => {}
        Ok(o) => {
            warn(&format!(
                "打包静态库失败：{}",
                String::from_utf8_lossy(&o.stderr).trim()
            ));
            return;
        }
        Err(e) => {
            warn(&format!("无法执行 {ar}: {e}"));
            return;
        }
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=bnn_train");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-cfg=bnn_train_native");
}
