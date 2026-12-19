//! 路径解析：定位依赖库目录与默认模型 / 数据集路径。
//!
//! 仓库顶层结构（当前）：
//!
//! ```text
//! AI-BNN/
//!   AI-BNN任务书/  —— 需求、设计、评测报告
//!   BNNmiaofrs/    —— 自研 C 内核（InferenceFramework / TrainingFramework）+ Rust 调用层（crates/）
//!   Deps/          —— 第三方库 / 模型 / 数据集
//! ```
//!
//! 历史目录名（`任务书/`、`推理框架/`、`依赖库/`）作为兼容回退仍可识别。
//! 运行期默认路径（模型、数据集）都挂在依赖库下。这里不写死单一相对路径，而是
//! 从当前工作目录逐级向上寻找候选目录名，因此在任意子目录下执行 CLI 都能定位到；
//! 同时支持环境变量 `BNN_DEPS_DIR` 显式覆盖。

use std::path::{Path, PathBuf};

/// 依赖库目录名（当前名字）。
pub const DEPS_DIR_NAME: &str = "Deps";

/// 依赖库目录名候选（新名字优先，历史中文名作为兼容回退）。
pub const DEPS_DIR_CANDIDATES: &[&str] = &[DEPS_DIR_NAME, "依赖库"];

/// 覆盖依赖库根目录的环境变量。
pub const DEPS_DIR_ENV: &str = "BNN_DEPS_DIR";

/// 默认 BitNet 模型在依赖库中的相对路径。
pub const DEFAULT_MODEL_REL: &str = "x86_64/models/bitnet-b1.58-2B-4T";

/// 默认 MNIST 数据集在依赖库中的相对路径。
pub const DEFAULT_DATASET_REL: &str = "x86_64/datasets/mnist";

/// 最多向上查找的层数（AI-BNN → crates → crate → target 这类嵌套足够覆盖）。
const MAX_UP: usize = 6;

/// 定位依赖库根目录。
///
/// 优先级：`BNN_DEPS_DIR` 环境变量 → 从当前目录向上逐级查找候选目录名（新名字优先）
/// → 退回相对路径 `Deps/`。
pub fn deps_root() -> PathBuf {
    if let Ok(v) = std::env::var(DEPS_DIR_ENV) {
        if !v.is_empty() {
            let p = PathBuf::from(v);
            if p.is_dir() {
                return p;
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut dir: &Path = cwd.as_path();
        for _ in 0..MAX_UP {
            // 同一层目录内先试新名字，再试历史名字
            for name in DEPS_DIR_CANDIDATES {
                let cand = dir.join(name);
                if cand.is_dir() {
                    return cand;
                }
            }
            match dir.parent() {
                Some(p) => dir = p,
                None => break,
            }
        }
    }
    PathBuf::from(DEPS_DIR_NAME)
}

/// 默认模型目录（`Deps/x86_64/models/bitnet-b1.58-2B-4T`）。
pub fn default_model_dir() -> String {
    path_str(deps_root().join(DEFAULT_MODEL_REL))
}

/// 默认数据集目录（`Deps/x86_64/datasets/mnist`）。
pub fn default_dataset_dir() -> String {
    path_str(deps_root().join(DEFAULT_DATASET_REL))
}

/// 把路径转成字符串（UTF-8 非法时退回 lossy，不 panic）。
fn path_str(p: PathBuf) -> String {
    p.to_string_lossy().into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deps_root_is_resolvable() {
        let root = deps_root();
        let name = root.file_name().and_then(|s| s.to_str()).unwrap_or("");
        assert!(
            DEPS_DIR_CANDIDATES.contains(&name),
            "依赖库根目录异常: {root:?}"
        );
    }

    #[test]
    fn deps_candidates_cover_new_and_legacy_names() {
        assert!(DEPS_DIR_CANDIDATES.contains(&"Deps"));
        assert!(DEPS_DIR_CANDIDATES.contains(&"依赖库"));
    }

    #[test]
    fn default_paths_have_expected_suffix() {
        assert!(default_model_dir().ends_with("bitnet-b1.58-2B-4T"));
        assert!(default_dataset_dir().ends_with("x86_64/datasets/mnist"));
    }
}
