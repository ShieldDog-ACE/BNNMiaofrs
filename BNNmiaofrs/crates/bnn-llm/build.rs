//! 构建脚本：把 `InferenceFramework/llm/` 的 C 内核编译为静态库并链接进 Rust
//!
//! 与 `bnn-native` 同样的零第三方依赖策略：只用 std 调系统 cc / ar。
//! 缺工具链时退化为一组返回错误的桩（`AVAILABLE == false`），workspace 仍可编译。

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
    println!("cargo:rustc-check-cfg=cfg(bnn_llm_native)");

    let target = env::var("TARGET").unwrap_or_default();
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let root = manifest
        .parent()
        .and_then(Path::parent)
        .expect("workspace root")
        .to_path_buf();
    let fw = root.join("InferenceFramework");
    let llm = fw.join("llm");
    let src_dir = llm.join("src");
    let llm_inc = llm.join("include");
    let core_inc = fw.join("include");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));

    println!("cargo:rerun-if-changed={}", src_dir.display());
    println!("cargo:rerun-if-changed={}", llm_inc.display());
    println!("cargo:rerun-if-changed={}", core_inc.display());

    if !src_dir.is_dir() {
        warn("未找到 InferenceFramework/llm/src，bnn-llm 以桩模式编译");
        return;
    }
    let Some((cc, extra)) = arch_compiler(&target) else {
        warn(&format!("不支持的构建目标 {target}，bnn-llm 以桩模式编译"));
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
        warn("InferenceFramework/llm/src 下没有 .c 文件，bnn-llm 以桩模式编译");
        return;
    }

    let mut objects: Vec<PathBuf> = Vec::with_capacity(sources.len());
    for src in &sources {
        let stem = src.file_stem().unwrap().to_string_lossy().to_string();
        let obj = out_dir.join(format!("llm_{stem}.o"));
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
            .arg(format!("-I{}", llm_inc.display()))
            .arg(format!("-I{}", src_dir.display()))
            .arg(format!("-I{}", core_inc.display()))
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
                warn(&format!("无法执行编译器 {cc}: {e}；bnn-llm 以桩模式编译"));
                return;
            }
        }
    }

    let lib_path = out_dir.join("libbnn_llm.a");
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
    println!("cargo:rustc-link-lib=static=bnn_llm");
    println!("cargo:rustc-link-lib=m");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-cfg=bnn_llm_native");
}
