//! 推理引擎 / Inference engine.
//!
//! 调用层核心：把打包的层权重经内核逐层计算，输出 logits。
//! 与具体内核解耦——由 [`BnnKernel`] 注入，故原生/参考内核通用。

use crate::arch::Arch;
use crate::bits;
use crate::error::{BnnError, Result};
use crate::kernel::{best_kernel, BnnKernel};

/// 一个全连接（或展平后）二值层。
#[derive(Debug, Clone)]
pub struct BinaryLinear {
    pub name: String,
    /// 输入位数（必须是 1 的倍数；建议 64 的整数倍以对齐字边界）。
    pub in_bits: usize,
    /// 输出神经元数。
    pub out_dim: usize,
    /// 行主序打包权重：out_dim * ceil(in_bits/64) 个 u64。
    pub weights: Vec<u64>,
    /// 每输出的偏置（实数值缩放前的整数偏置）。
    pub bias: Vec<i32>,
    /// 激活后缩放系数（BatchNorm 折叠为 scale*dot + bias）。
    pub scale: f32,
    /// 是否对输出做 sign 二值化（隐藏层为 true，最后一层为 false）。
    pub sign_out: bool,
}

impl BinaryLinear {
    /// 构造并校验维度。
    pub fn new(
        name: impl Into<String>,
        in_bits: usize,
        out_dim: usize,
        weights: Vec<u64>,
        bias: Vec<i32>,
        scale: f32,
        sign_out: bool,
    ) -> Result<Self> {
        let need = bits::words_for(in_bits) * out_dim;
        if weights.len() < need {
            return Err(BnnError::DimMismatch {
                expected: need,
                got: weights.len(),
            });
        }
        if !bias.is_empty() && bias.len() != out_dim {
            return Err(BnnError::DimMismatch {
                expected: out_dim,
                got: bias.len(),
            });
        }
        Ok(Self {
            name: name.into(),
            in_bits,
            out_dim,
            weights,
            bias,
            scale,
            sign_out,
        })
    }
}

/// 顺序二值网络。
#[derive(Debug, Clone)]
pub struct BinaryNet {
    pub name: String,
    pub layers: Vec<BinaryLinear>,
}

impl BinaryNet {
    pub fn new(name: impl Into<String>, layers: Vec<BinaryLinear>) -> Self {
        Self {
            name: name.into(),
            layers,
        }
    }

    /// 校验层间维度连续性。
    pub fn validate(&self) -> Result<()> {
        let mut expected_in = None;
        for layer in &self.layers {
            if let Some(e) = expected_in {
                if e != layer.in_bits {
                    return Err(BnnError::DimMismatch {
                        expected: e,
                        got: layer.in_bits,
                    });
                }
            }
            expected_in = Some(layer.out_dim);
        }
        Ok(())
    }
}

/// 推理会话：持有内核与网络。
pub struct InferenceSession {
    net: BinaryNet,
    kernel: Box<dyn BnnKernel + Send + Sync>,
}

impl InferenceSession {
    /// 用最佳可用内核创建会话。
    pub fn new(net: BinaryNet) -> Result<Self> {
        net.validate()?;
        Ok(Self {
            net,
            kernel: best_kernel(),
        })
    }

    /// 用指定内核创建会话。
    pub fn with_kernel(net: BinaryNet, kernel: Box<dyn BnnKernel + Send + Sync>) -> Result<Self> {
        net.validate()?;
        Ok(Self { net, kernel })
    }

    /// 当前内核名称。
    pub fn kernel_name(&self) -> &'static str {
        self.kernel.name()
    }

    /// 当前架构。
    pub fn arch(&self) -> Arch {
        self.kernel.arch()
    }

    /// 引用底层网络。
    pub fn net(&self) -> &BinaryNet {
        &self.net
    }

    /// 对已打包输入执行推理，返回实数 logits。
    ///
    /// 逐层计算：隐藏层 `sign_out=true` 时把结果 sign 二值化后打包送入下一层；
    /// 输出层 `sign_out=false` 时按 `(dot + bias) * scale` 还原为实数 logits。
    pub fn infer_packed(&self, input: &[u64]) -> Result<Vec<f32>> {
        if self.net.layers.is_empty() {
            return Err(BnnError::BadModel("网络没有层".into()));
        }
        let first = &self.net.layers[0];
        let need_words = bits::words_for(first.in_bits);
        if input.len() < need_words {
            return Err(BnnError::DimMismatch {
                expected: need_words,
                got: input.len(),
            });
        }

        let mut cur = input[..need_words].to_vec();

        for (idx, layer) in self.net.layers.iter().enumerate() {
            let dots = self
                .kernel
                .binary_gemm(&cur, &layer.weights, layer.in_bits, layer.out_dim);
            let is_last = idx + 1 == self.net.layers.len();

            if is_last && !layer.sign_out {
                // 输出层：还原为实数 logits
                return Ok(dots
                    .iter()
                    .enumerate()
                    .map(|(o, &d)| {
                        (d as f32 + layer.bias.get(o).copied().unwrap_or(0) as f32) * layer.scale
                    })
                    .collect());
            }

            // 隐藏层：sign 二值化后打包送入下一层
            let values: Vec<i8> = dots
                .iter()
                .enumerate()
                .map(|(o, &d)| {
                    let d = d + layer.bias.get(o).copied().unwrap_or(0);
                    if d >= 0 { 1 } else { -1 }
                })
                .collect();
            cur = self.kernel.pack_signs(&values);
        }

        // 所有层都 sign_out=true：以最后一层 scale 还原
        let last = self.net.layers.last().unwrap();
        Ok(bits::unpack_signs(&cur, last.out_dim)
            .into_iter()
            .map(|v| v as f32 * last.scale)
            .collect())
    }

    /// 对 ±1 符号数组执行推理（便捷入口）。
    pub fn infer(&self, signs: &[i8]) -> Result<Vec<f32>> {
        let first = &self.net.layers[0];
        if signs.len() < first.in_bits {
            return Err(BnnError::DimMismatch {
                expected: first.in_bits,
                got: signs.len(),
            });
        }
        let packed = self.kernel.pack_signs(&signs[..first.in_bits]);
        self.infer_packed(&packed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::ReferenceKernel;

    fn make_net() -> BinaryNet {
        let k = ReferenceKernel;
        // 单层：4 输入 -> 2 输出，每个输出一行(4 bit = 1 word)全 +1 权重
        let row = k.pack_signs(&[1, 1, 1, 1]);
        let mut w = row.clone();
        w.extend_from_slice(&row);
        let layer = BinaryLinear::new("fc", 4, 2, w, vec![0, 0], 0.5, false).unwrap();
        BinaryNet::new("test", vec![layer])
    }

    #[test]
    fn infer_all_positive() {
        let sess = InferenceSession::with_kernel(make_net(), Box::new(ReferenceKernel)).unwrap();
        let out = sess.infer(&[1, 1, 1, 1]).unwrap();
        // dot=4, scale=0.5 -> 2.0
        assert_eq!(out, vec![2.0, 2.0]);
    }

    #[test]
    fn infer_mixed() {
        let sess = InferenceSession::with_kernel(make_net(), Box::new(ReferenceKernel)).unwrap();
        let out = sess.infer(&[1, -1, 1, -1]).unwrap();
        // dot=0 -> 0.0
        assert_eq!(out, vec![0.0, 0.0]);
    }

    #[test]
    fn validate_bad_dims() {
        let w = ReferenceKernel.pack_signs(&[1, 1, 1, 1]);
        let l1 = BinaryLinear::new("a", 4, 1, w.clone(), vec![0], 1.0, true).unwrap();
        let l2 = BinaryLinear::new("b", 8, 1, w, vec![0], 1.0, false).unwrap();
        let net = BinaryNet::new("bad", vec![l1, l2]);
        assert!(net.validate().is_err());
    }
}
