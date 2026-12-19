//! 模型序列化 / Model serialization.
//!
//! 紧凑二进制格式 `.bnn`，供 CLI 加载。全 Rust 实现，无外部依赖。
//! 布局（小端）：
//!   magic "BNN1" | u32 版本 | u32 层数 | 每层{ name_len,u8*name, u32 in_bits,
//!   u32 out_dim, f32 scale, u8 sign_out, u32 bias_len, i32*bias,
//!   u32 weights_len, u64*weights }

use crate::bits;
use crate::engine::{BinaryLinear, BinaryNet};
use crate::error::{BnnError, Result};

const MAGIC: &[u8; 4] = b"BNN1";
const VERSION: u32 = 1;

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_i32(buf: &mut Vec<u8>, v: i32) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}
fn push_f32(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            return Err(BnnError::BadModel("数据意外结束".into()));
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
}

/// 将网络序列化为 `.bnn` 字节。
pub fn to_bytes(net: &BinaryNet) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(MAGIC);
    push_u32(&mut buf, VERSION);
    push_u32(&mut buf, net.layers.len() as u32);
    for layer in &net.layers {
        let nb = layer.name.as_bytes();
        push_u32(&mut buf, nb.len() as u32);
        buf.extend_from_slice(nb);
        push_u32(&mut buf, layer.in_bits as u32);
        push_u32(&mut buf, layer.out_dim as u32);
        push_f32(&mut buf, layer.scale);
        buf.push(if layer.sign_out { 1 } else { 0 });
        push_u32(&mut buf, layer.bias.len() as u32);
        for &b in &layer.bias {
            push_i32(&mut buf, b);
        }
        push_u32(&mut buf, layer.weights.len() as u32);
        for &w in &layer.weights {
            push_u64(&mut buf, w);
        }
    }
    buf
}

/// 从 `.bnn` 字节加载网络。
pub fn from_bytes(data: &[u8]) -> Result<BinaryNet> {
    let mut r = Reader { data, pos: 0 };
    let magic = r.take(4)?;
    if magic != MAGIC {
        return Err(BnnError::BadModel("magic 不匹配（应为 BNN1）".into()));
    }
    let ver = r.u32()?;
    if ver != VERSION {
        return Err(BnnError::BadModel(format!("不支持的版本 {ver}")));
    }
    let n_layers = r.u32()? as usize;
    if n_layers == 0 || n_layers > 1024 {
        return Err(BnnError::BadModel(format!("层数异常 {n_layers}")));
    }

    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let name_len = r.u32()? as usize;
        if name_len > 256 {
            return Err(BnnError::BadModel("层名过长".into()));
        }
        let name = core::str::from_utf8(r.take(name_len)?)
            .map_err(|_| BnnError::BadModel("层名非 UTF-8".into()))?
            .to_string();
        let in_bits = r.u32()? as usize;
        let out_dim = r.u32()? as usize;
        let scale = r.f32()?;
        let sign_out = r.take(1)?[0] != 0;
        let bias_len = r.u32()? as usize;
        let mut bias = Vec::with_capacity(bias_len);
        for _ in 0..bias_len {
            bias.push(r.i32()?);
        }
        let weights_len = r.u32()? as usize;
        let need_w = bits::words_for(in_bits) * out_dim;
        if weights_len < need_w {
            return Err(BnnError::DimMismatch {
                expected: need_w,
                got: weights_len,
            });
        }
        let mut weights = Vec::with_capacity(weights_len);
        for _ in 0..weights_len {
            weights.push(r.u64()?);
        }
        layers.push(BinaryLinear::new(
            name, in_bits, out_dim, weights, bias, scale, sign_out,
        )?);
    }
    let net = BinaryNet::new("loaded", layers);
    net.validate()?;
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::{BnnKernel, ReferenceKernel};

    fn sample_net() -> BinaryNet {
        let k = ReferenceKernel;
        let w1 = k.pack_signs(&[1, -1, 1, -1]);
        let l1 = BinaryLinear::new("fc1", 4, 1, w1, vec![0], 1.0, true).unwrap();
        // 第二层：1 输入 -> 2 输出，2 行 × 每行 1 word = 2 个 u64
        let w2 = vec![1u64, 1u64];
        let l2 = BinaryLinear::new("fc2", 1, 2, w2, vec![0, 0], 0.25, false).unwrap();
        BinaryNet::new("sample", vec![l1, l2])
    }

    #[test]
    fn roundtrip() {
        let net = sample_net();
        let bytes = to_bytes(&net);
        let back = from_bytes(&bytes).unwrap();
        assert_eq!(back.layers.len(), 2);
        assert_eq!(back.layers[0].name, "fc1");
        assert_eq!(back.layers[1].out_dim, 2);
        assert_eq!(back.layers[0].weights, net.layers[0].weights);
    }

    #[test]
    fn bad_magic() {
        let bytes = b"XXXX\x01\0\0\0";
        assert!(from_bytes(bytes).is_err());
    }
}
