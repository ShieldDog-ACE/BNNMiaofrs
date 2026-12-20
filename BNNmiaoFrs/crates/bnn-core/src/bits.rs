//! 位运算原语 / Bit-packing and popcount primitives.
//!
//! BNN 的 +1/-1 用 1 bit 表示（bit=1 表示 +1，bit=0 表示 -1），
//! 多个通道按 64-bit 字（u64）打包。XNOR + popcount 完成二值点积。

/// 一个位打包字的位数。
pub const BITS_PER_WORD: usize = 64;

/// 对 n 个 bit 计算所需的 u64 字数（向上取整）。
#[inline]
pub const fn words_for(bits: usize) -> usize {
    (bits + BITS_PER_WORD - 1) / BITS_PER_WORD
}

/// 将 ±1 符号数组打包为 u64 词序列。
///
/// `values` 中 >0 视为 +1（置 1），其余视为 -1（置 0）。
pub fn pack_signs(values: &[i8]) -> Vec<u64> {
    let mut out = vec![0u64; words_for(values.len())];
    for (i, &v) in values.iter().enumerate() {
        if v > 0 {
            out[i / BITS_PER_WORD] |= 1u64 << (i % BITS_PER_WORD);
        }
    }
    out
}

/// 将打包位解回 ±1 符号数组，长度为 `n`。
pub fn unpack_signs(packed: &[u64], n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let bit = (packed[i / BITS_PER_WORD] >> (i % BITS_PER_WORD)) & 1;
        out.push(if bit == 1 { 1 } else { -1 });
    }
    out
}

/// popcount：统计 u64 中置位数量。
///
/// Rust 编译器在 x64 上映射为 POPCNT 指令，在 arm 上可用 NEON CNT，
/// 在 32 位 x86 上回退到软件实现——由 target 决定，调用方无需关心。
#[inline]
pub fn popcount(x: u64) -> u32 {
    x.count_ones()
}

/// 对一段打包数据求 popcount（只统计前 `bits` 个有效位）。
pub fn popcount_slice(words: &[u64], bits: usize) -> u32 {
    let full_words = bits / BITS_PER_WORD;
    let rem = bits % BITS_PER_WORD;
    let mut total = 0u32;
    for &w in words.iter().take(full_words) {
        total += w.count_ones();
    }
    if rem > 0 {
        let mask = (1u64 << rem) - 1;
        total += (words[full_words] & mask).count_ones();
    }
    total
}

/// 二值点积：XNOR 后统计相同位数。
///
/// 对 ±1 向量 a、b：dot = 2 * popcount(XNOR(a,b)) - bits。
/// 因为 bit=1 表示 +1，XNOR=1 表示两符号相同（乘积为 +1）。
pub fn binary_dot(a: &[u64], b: &[u64], bits: usize) -> i32 {
    let nwords = words_for(bits);
    let full_words = bits / BITS_PER_WORD;
    let rem = bits % BITS_PER_WORD;
    let mut same = 0u32;

    for i in 0..full_words {
        same += (!(a[i] ^ b[i])).count_ones();
    }
    if rem > 0 {
        let mask = (1u64 << rem) - 1;
        same += (!(a[full_words] ^ b[full_words]) & mask).count_ones();
    }
    // 防御：忽略多余词（bits 不是 64 整数倍时的尾部）
    let _ = nwords;

    2 * (same as i32) - (bits as i32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_roundtrip() {
        let v = [1i8, -1, 1, 1, -1, -1, 1, -1, 1];
        let packed = pack_signs(&v);
        let back = unpack_signs(&packed, v.len());
        assert_eq!(back, v);
    }

    #[test]
    fn popcount_basic() {
        assert_eq!(popcount(0), 0);
        assert_eq!(popcount(1), 1);
        assert_eq!(popcount(u64::MAX), 64);
        assert_eq!(popcount(0b1011), 3);
    }

    #[test]
    fn popcount_slice_partial() {
        let words = [0b1011u64, u64::MAX];
        assert_eq!(popcount_slice(&words, 4), 3);
        assert_eq!(popcount_slice(&words, 64 + 4), 3 + 4);
    }

    #[test]
    fn binary_dot_known() {
        // a = [+1,-1,+1,-1], b = [+1,-1,+1,-1] -> dot = 4
        let a = pack_signs(&[1, -1, 1, -1]);
        let b = pack_signs(&[1, -1, 1, -1]);
        assert_eq!(binary_dot(&a, &b, 4), 4);
        // 完全相反 -> dot = -4
        let c = pack_signs(&[-1, 1, -1, 1]);
        assert_eq!(binary_dot(&a, &c, 4), -4);
        // 一半相同 -> dot = 0
        let d = pack_signs(&[1, 1, -1, -1]);
        assert_eq!(binary_dot(&a, &d, 4), 0);
    }

    #[test]
    fn binary_dot_cross_word() {
        // 跨 64 位边界的 130 位测试
        let va: Vec<i8> = (0..130).map(|i| if i % 3 == 0 { 1 } else { -1 }).collect();
        let vb = va.clone();
        let a = pack_signs(&va);
        let b = pack_signs(&vb);
        assert_eq!(binary_dot(&a, &b, 130), 130);
    }
}
