//! LLaMA-3 系 BPE 分词器（按 `tokenizer.json` 自描述文件直接读取）
//!
//! 只实现所需部分，零第三方依赖：
//!   - 极简 JSON 扫描（只解析 model.vocab / model.merges / added_tokens）
//!   - GPT-2 字节级双向映射（byte ↔ unicode char）
//!   - Llama-3 预分词正则的手写扫描（Unicode 类别用 std char 属性近似）
//!   - 秩合并 BPE（符号用词表 id 表示，合并表 key = (left_id, right_id)）

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

pub struct Tokenizer {
    /* token 字符串只保存一份（按 id 索引）；token_id() 查询表按需构建，
     * 避免加载期与常驻期重复保存 128k 个 String 及 HashMap 槽位。 */
    vocab_lookup: OnceLock<HashMap<String, u32>>,
    id_to_token: Vec<String>,
    /* (left_id<<32|right_id) -> (rank<<32|result_id)，紧凑 u64 值 */
    merges: HashMap<u64, u64>,
    byte_to_unicode: [char; 256],
    unicode_to_byte: HashMap<char, u8>,
    byte_token_id: [u32; 256],
    base_vocab: u32,
}

/* ------------------------------------------------------------------ */
/* 极简 JSON 扫描                                                       */
/* ------------------------------------------------------------------ */

struct Json<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Json<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, i: 0 }
    }
    fn ws(&mut self) {
        while let Some(&c) = self.b.get(self.i) {
            if matches!(c, b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            } else {
                break;
            }
        }
    }
    fn peek(&self) -> Option<u8> {
        self.b.get(self.i).copied()
    }
    fn bump(&mut self) -> Option<u8> {
        let c = self.peek();
        if c.is_some() {
            self.i += 1;
        }
        c
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("JSON: 位置 {} 期望 '{}'", self.i, c as char))
        }
    }
    fn hex4(&mut self) -> Result<u16, String> {
        if self.i + 4 > self.b.len() {
            return Err("JSON: \\u 转义截断".into());
        }
        let s = std::str::from_utf8(&self.b[self.i..self.i + 4]).map_err(|e| e.to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|_| "JSON: \\u 十六进制非法".to_string())?;
        self.i += 4;
        Ok(v)
    }
    fn parse_string(&mut self) -> Result<String, String> {
        self.ws();
        if self.bump() != Some(b'"') {
            return Err(format!("JSON: 位置 {} 期望字符串", self.i));
        }
        let mut out: Vec<u8> = Vec::new();
        loop {
            let c = self.bump().ok_or_else(|| "JSON: 字符串截断".to_string())?;
            match c {
                b'"' => break,
                b'\\' => {
                    let e = self.bump().ok_or_else(|| "JSON: 转义截断".to_string())?;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0c),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            let cp: u32 = if (0xD800..=0xDBFF).contains(&u) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err("JSON: 代理对缺失".into());
                                }
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("JSON: 低代理非法".into());
                                }
                                0x10000 + (((u - 0xD800) as u32) << 10) + (lo - 0xDC00) as u32
                            } else if (0xDC00..=0xDFFF).contains(&u) {
                                return Err("JSON: 孤立低代理".into());
                            } else {
                                u as u32
                            };
                            let ch = char::from_u32(cp).ok_or_else(|| "JSON: 码点非法".to_string())?;
                            let mut buf = [0u8; 4];
                            out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                        }
                        _ => return Err(format!("JSON: 未知转义 \\{}", e as char)),
                    }
                }
                _ => out.push(c),
            }
        }
        String::from_utf8(out).map_err(|e| format!("JSON: 字符串非法 UTF-8: {e}"))
    }
    fn parse_u32(&mut self) -> Result<u32, String> {
        self.ws();
        let start = self.i;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.i += 1;
            } else {
                break;
            }
        }
        if self.i == start {
            return Err(format!("JSON: 位置 {} 期望整数", self.i));
        }
        let s = std::str::from_utf8(&self.b[start..self.i]).map_err(|e| e.to_string())?;
        s.parse::<u32>().map_err(|e| format!("JSON 整数: {e}"))
    }
    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > 64 {
            return Err("JSON: 嵌套过深".into());
        }
        self.ws();
        match self.peek().ok_or_else(|| "JSON: 截断".to_string())? {
            b'"' => {
                self.parse_string()?;
                Ok(())
            }
            b'{' => {
                self.i += 1;
                self.ws();
                if self.peek() == Some(b'}') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value(depth + 1)?;
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err(format!("JSON: 对象分隔错误 @{}", self.i)),
                    }
                }
                Ok(())
            }
            b'[' => {
                self.i += 1;
                self.ws();
                if self.peek() == Some(b']') {
                    self.i += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value(depth + 1)?;
                    self.ws();
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            break;
                        }
                        _ => return Err(format!("JSON: 数组分隔错误 @{}", self.i)),
                    }
                }
                Ok(())
            }
            _ => {
                // number / true / false / null
                while let Some(c) = self.peek() {
                    if matches!(c, b',' | b']' | b'}' | b' ' | b'\t' | b'\n' | b'\r') {
                        break;
                    }
                    self.i += 1;
                }
                Ok(())
            }
        }
    }
    fn parse_vocab_object(&mut self, vocab: &mut HashMap<String, u32>) -> Result<(), String> {
        self.expect(b'{')?;
        self.ws();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.ws();
            let k = self.parse_string()?;
            self.expect(b':')?;
            let v = self.parse_u32()?;
            vocab.insert(k, v);
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("JSON: vocab 分隔错误 @{}", self.i)),
            }
        }
        Ok(())
    }
    /// 边解析边解析为 (left_id,right_id)->(rank,result_id)，不保留 28 万对原始
    /// 字符串（旧实现先存 Vec<(String,String)> 再转换，加载峰值多 ~30 MB）。
    fn parse_merges_resolved(
        &mut self,
        vocab: &HashMap<String, u32>,
        out: &mut Vec<(u64, u64)>,
        missing: &mut usize,
        ab: &mut String,
    ) -> Result<(), String> {
        self.expect(b'[')?;
        self.ws();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(());
        }
        loop {
            self.ws();
            let (a, b): (String, String) = match self.peek() {
                Some(b'"') => {
                    let s = self.parse_string()?;
                    let (a, b) = s
                        .split_once(' ')
                        .ok_or_else(|| format!("merges: 非法条目 {s:?}"))?;
                    (a.to_string(), b.to_string())
                }
                Some(b'[') => {
                    self.i += 1;
                    let a = self.parse_string()?;
                    self.ws();
                    if self.peek() == Some(b',') {
                        self.i += 1;
                    }
                    let b = self.parse_string()?;
                    self.expect(b']')?;
                    (a, b)
                }
                _ => return Err(format!("merges: 元素类型非法 @{}", self.i)),
            };
            let rank = out.len() as u32;
            let (Some(&left), Some(&right)) = (vocab.get(a.as_str()), vocab.get(b.as_str())) else {
                *missing += 1;
                self.ws();
                match self.peek() {
                    Some(b',') => {
                        self.i += 1;
                        continue;
                    }
                    Some(b']') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(format!("merges: 分隔错误 @{}", self.i)),
                }
            };
            ab.clear();
            ab.push_str(&a);
            ab.push_str(&b);
            let Some(&res) = vocab.get(ab.as_str()) else {
                *missing += 1;
                self.ws();
                match self.peek() {
                    Some(b',') => {
                        self.i += 1;
                        continue;
                    }
                    Some(b']') => {
                        self.i += 1;
                        break;
                    }
                    _ => return Err(format!("merges: 分隔错误 @{}", self.i)),
                }
            };
            out.push((
                ((left as u64) << 32) | right as u64,
                ((rank as u64) << 32) | res as u64,
            ));
            self.ws();
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    break;
                }
                _ => return Err(format!("merges: 分隔错误 @{}", self.i)),
            }
        }
        Ok(())
    }
}

impl Tokenizer {
    pub fn from_file(path: &str) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| format!("读取 {path} 失败: {e}"))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_dir(dir: &str) -> Result<Self, String> {
        let p = Path::new(dir).join("tokenizer.json");
        Self::from_file(&p.to_string_lossy())
    }

    fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut p = Json::new(bytes);
        let mut vocab: HashMap<String, u32> = HashMap::with_capacity(128_256);
        let mut merge_pairs: Vec<(u64, u64)> = Vec::with_capacity(280_000);
        let mut merge_missing = 0usize;
        let mut merge_ab: String = String::new();
        let mut added: Vec<(u32, String)> = Vec::new();

        p.expect(b'{')?;
        p.ws();
        loop {
            if p.peek() == Some(b'}') {
                break;
            }
            let key = p.parse_string()?;
            p.expect(b':')?;
            match key.as_str() {
                "model" => {
                    p.expect(b'{')?;
                    p.ws();
                    loop {
                        if p.peek() == Some(b'}') {
                            p.i += 1;
                            break;
                        }
                        let k2 = p.parse_string()?;
                        p.expect(b':')?;
                        match k2.as_str() {
                            "vocab" => p.parse_vocab_object(&mut vocab)?,
                            "merges" => p.parse_merges_resolved(
                                &vocab,
                                &mut merge_pairs,
                                &mut merge_missing,
                                &mut merge_ab,
                            )?,
                            _ => p.skip_value(0)?,
                        }
                        p.ws();
                        match p.peek() {
                            Some(b',') => p.i += 1,
                            Some(b'}') => {
                                p.i += 1;
                                break;
                            }
                            _ => return Err(format!("JSON: model 分隔错误 @{}", p.i)),
                        }
                    }
                }
                "added_tokens" => {
                    p.expect(b'[')?;
                    p.ws();
                    if p.peek() == Some(b']') {
                        p.i += 1;
                    } else {
                        loop {
                            p.expect(b'{')?;
                            p.ws();
                            let mut id: Option<u32> = None;
                            let mut content: Option<String> = None;
                            if p.peek() != Some(b'}') {
                                loop {
                                    let k = p.parse_string()?;
                                    p.expect(b':')?;
                                    match k.as_str() {
                                        "id" => id = Some(p.parse_u32()?),
                                        "content" => content = Some(p.parse_string()?),
                                        _ => p.skip_value(0)?,
                                    }
                                    p.ws();
                                    match p.peek() {
                                        Some(b',') => p.i += 1,
                                        Some(b'}') => {
                                            p.i += 1;
                                            break;
                                        }
                                        _ => return Err(format!("JSON: token 对象错误 @{}", p.i)),
                                    }
                                }
                            } else {
                                p.i += 1;
                            }
                            if let (Some(id), Some(content)) = (id, content) {
                                added.push((id, content));
                            }
                            p.ws();
                            match p.peek() {
                                Some(b',') => p.i += 1,
                                Some(b']') => {
                                    p.i += 1;
                                    break;
                                }
                                _ => return Err(format!("JSON: tokens 分隔错误 @{}", p.i)),
                            }
                        }
                    }
                }
                _ => p.skip_value(0)?,
            }
            p.ws();
            match p.peek() {
                Some(b',') => p.i += 1,
                Some(b'}') => {
                    break;
                }
                _ => return Err(format!("JSON: 顶层分隔错误 @{}", p.i)),
            }
        }

        // 字节 ↔ unicode 映射（GPT-2 byte encoder）
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        bs.extend(b'!'..=b'~');
        bs.extend(161u8..=172u8);
        bs.extend(174u8..=255u8);
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u16..=255 {
            let b = b as u8;
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_to_unicode = ['\0'; 256];
        let mut unicode_to_byte: HashMap<char, u8> = HashMap::with_capacity(256);
        for (&b, &c) in bs.iter().zip(cs.iter()) {
            let ch = char::from_u32(c).ok_or_else(|| "字节映射码点非法".to_string())?;
            byte_to_unicode[b as usize] = ch;
            unicode_to_byte.insert(ch, b);
        }

        // 基础词表大小（不含 added special tokens）
        let mut base_vocab: u32 = 0;
        for &v in vocab.values() {
            if v + 1 > base_vocab {
                base_vocab = v + 1;
            }
        }
        // added tokens 也放进 vocab 字典，便于 token_id() 查询（编码路径只用单字节 token）
        for (id, c) in &added {
            vocab.insert(c.clone(), *id);
        }

        let mut id_to_token: Vec<String> = Vec::new();
        let mut max_id: u32 = 0;
        for &v in vocab.values() {
            if v > max_id {
                max_id = v;
            }
        }
        id_to_token.resize((max_id as usize) + 1, String::new());
        for (k, &v) in &vocab {
            id_to_token[v as usize] = k.clone();
        }

        // 合并表（解析时已转成 id 对）；按实际条目数分配，避免 2× 预留
        if merge_missing > 0 {
            return Err(format!(
                "tokenizer.json: {merge_missing} 条 merge 无法映射到词表"
            ));
        }
        let mut merges: HashMap<u64, u64> = HashMap::with_capacity(merge_pairs.len());
        for (k, v) in merge_pairs {
            merges.insert(k, v);
        }

        let mut byte_token_id = [0u32; 256];
        for (b, &ch) in byte_to_unicode.iter().enumerate() {
            let s = ch.to_string();
            let Some(&id) = vocab.get(&s) else {
                return Err(format!("tokenizer.json: 缺少字节 token {ch:?}"));
            };
            byte_token_id[b] = id;
        }
        /* 仅在需要 token_id() 时才从 id_to_token 构建反向表 */
        drop(vocab);

        Ok(Self {
            vocab_lookup: OnceLock::new(),
            id_to_token,
            merges,
            byte_to_unicode,
            unicode_to_byte,
            byte_token_id,
            base_vocab,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn base_vocab_size(&self) -> u32 {
        self.base_vocab
    }

    pub fn merges_len(&self) -> usize {
        self.merges.len()
    }

    pub fn token_str(&self, id: u32) -> &str {
        self.id_to_token
            .get(id as usize)
            .map(|s| s.as_str())
            .unwrap_or("")
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        let map = self.vocab_lookup.get_or_init(|| {
            let mut m = HashMap::with_capacity(self.id_to_token.len());
            for (i, s) in self.id_to_token.iter().enumerate() {
                if !s.is_empty() {
                    m.insert(s.clone(), i as u32);
                }
            }
            m
        });
        map.get(token).copied()
    }

    /* ---------------- 预分词（手写 Llama-3 正则扫描） ---------------- */

    fn pretoken_len(chars: &[char], i: usize) -> usize {
        let n = chars.len();
        let c = chars[i];
        if c == '\'' {
            let l = |k: usize| -> Option<char> {
                chars.get(i + 1 + k).map(|x| x.to_ascii_lowercase())
            };
            if l(0) == Some('r') && l(1) == Some('e') {
                return 3;
            }
            if l(0) == Some('v') && l(1) == Some('e') {
                return 3;
            }
            if l(0) == Some('l') && l(1) == Some('l') {
                return 3;
            }
            if matches!(l(0), Some('s') | Some('t') | Some('m') | Some('d')) {
                return 2;
            }
        }
        let is_letter = |x: char| x.is_alphabetic();
        let is_number = |x: char| x.is_numeric();
        let is_crlf = |x: char| x == '\r' || x == '\n';
        let is_punct = |x: char| !x.is_whitespace() && !x.is_alphabetic() && !x.is_numeric();

        // [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter(c) {
            let mut j = i + 1;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            return j - i;
        }
        if !is_crlf(c) && !is_number(c) && i + 1 < n && is_letter(chars[i + 1]) {
            let mut j = i + 2;
            while j < n && is_letter(chars[j]) {
                j += 1;
            }
            return j - i;
        }
        // \p{N}{1,3}
        if is_number(c) {
            let mut j = i + 1;
            let mut cnt = 1;
            while j < n && cnt < 3 && is_number(chars[j]) {
                j += 1;
                cnt += 1;
            }
            return j - i;
        }
        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        {
            let start = if c == ' ' {
                if i + 1 < n && is_punct(chars[i + 1]) {
                    Some(i + 1)
                } else {
                    None
                }
            } else if is_punct(c) {
                Some(i)
            } else {
                None
            };
            if let Some(mut j) = start {
                while j < n && is_punct(chars[j]) {
                    j += 1;
                }
                while j < n && is_crlf(chars[j]) {
                    j += 1;
                }
                return j - i;
            }
        }
        // \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.is_whitespace() {
            let mut j = i;
            while j < n && chars[j].is_whitespace() {
                j += 1;
            }
            let mut last_crlf: Option<usize> = None;
            for (k, &x) in chars.iter().enumerate().take(j).skip(i) {
                if is_crlf(x) {
                    last_crlf = Some(k);
                }
            }
            if let Some(k) = last_crlf {
                return k + 1 - i;
            }
            if j == n {
                return j - i;
            }
            let run = j - i;
            if run >= 2 {
                return run - 1;
            }
            return 1;
        }
        1
    }

    fn bpe_merge(&self, syms: &mut Vec<u32>) {
        while syms.len() >= 2 {
            let mut best: Option<(u32, usize, u32)> = None;
            for j in 0..syms.len() - 1 {
                let key = ((syms[j] as u64) << 32) | syms[j + 1] as u64;
                if let Some(&rv) = self.merges.get(&key) {
                    let rank = (rv >> 32) as u32;
                    let res = rv as u32;
                    if best.map_or(true, |(br, _, _)| rank < br) {
                        best = Some((rank, j, res));
                    }
                }
            }
            match best {
                None => break,
                Some((_, j, res)) => {
                    syms[j] = res;
                    syms.remove(j + 1);
                }
            }
        }
    }

    /// 编码文本为 token id（不识别文本中的特殊 token 字面量）。
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut out: Vec<u32> = Vec::with_capacity(n / 2 + 4);
        let mut syms: Vec<u32> = Vec::with_capacity(64);
        let mut i = 0;
        while i < n {
            let len = Self::pretoken_len(&chars, i).max(1);
            let len = len.min(n - i);
            syms.clear();
            for &ch in &chars[i..i + len] {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    syms.push(self.byte_token_id[b as usize]);
                }
            }
            self.bpe_merge(&mut syms);
            out.extend_from_slice(&syms);
            i += len;
        }
        out
    }

    /// 解码为原始字节（特殊 token 按字面内容输出）。
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        for &id in ids {
            let tok = self.token_str(id);
            if tok.is_empty() {
                continue;
            }
            if id >= self.base_vocab {
                out.extend_from_slice(tok.as_bytes());
            } else {
                for ch in tok.chars() {
                    if let Some(&b) = self.unicode_to_byte.get(&ch) {
                        out.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// 字节 → unicode 字符（调试/测试用）。
    pub fn byte_char(&self, b: u8) -> char {
        self.byte_to_unicode[b as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model_path() -> String {
        format!(
            "{}/tokenizer.json",
            crate::paths::default_model_dir()
        )
    }

    #[test]
    fn roundtrip_ascii_and_cjk() {
        let path = model_path();
        if !Path::new(&path).exists() {
            eprintln!("跳过：未找到 tokenizer.json");
            return;
        }
        let tk = Tokenizer::from_file(&path).expect("load tokenizer");
        assert_eq!(tk.vocab_size(), 128256);
        assert_eq!(tk.base_vocab_size(), 128000);
        assert_eq!(tk.token_id("<|begin_of_text|>"), Some(128000));
        assert_eq!(tk.token_id("<|eot_id|>"), Some(128009));
        for text in [
            "Hello, world!",
            "User: What is the capital of France?<|eot_id|>Assistant: ",
            "二进制神经网络是纯 CPU 推理框架。",
            "  multiple   spaces\n\nnew lines 12345",
            "don't won't it's I've they're",
            "café résumé naïve",
        ] {
            let ids = tk.encode(text);
            let back = tk.decode(&ids);
            assert_eq!(back, text, "roundtrip failed for {text:?} -> {:?}", ids);
        }
    }

    #[test]
    fn known_llama3_tokens() {
        let path = model_path();
        if !Path::new(&path).exists() {
            return;
        }
        let tk = Tokenizer::from_file(&path).unwrap();
        // Llama-3 词表已知 id（单字符与常见词）
        assert_eq!(tk.token_id("hello"), Some(15339));
        assert_eq!(tk.token_id("Ġhello"), Some(24748));
        assert_eq!(tk.token_id("User"), Some(1502));
        assert_eq!(tk.token_id("Assistant"), Some(72803));
        assert_eq!(tk.token_id("ĠAssistant"), Some(22103));
        // "Hello" 以单字符 H 开始，应编码为单字符 token 225 + "ello"
        let ids = tk.encode("hello");
        assert_eq!(tk.decode(&ids), "hello");
        let ids2 = tk.encode(" hello");
        assert_eq!(tk.decode(&ids2), " hello");
        // 带前导空格的词应与 Ġhello 合并后再拆/直出
        assert!(!ids2.is_empty());
        let all_ids: Vec<u32> = ids.iter().chain(ids2.iter()).copied().collect();
        assert_eq!(tk.decode(&all_ids), "hello hello");
    }
}
