//! bnn-train — 训练框架（`TrainingFramework/`）的 Rust 绑定
//!
//! 分工遵循准则五：**计算全在 C**（STE/BN/Adam/折叠），
//! Rust 负责数据装载、训练循环编排、日志与模型序列化。
//!
//! 构建期由 `build.rs` 用系统 cc/ar 编译 C 内核为 `libbnn_train.a`；
//! 工具链缺失时退化为桩，crate 仍可编译（`AVAILABLE == false`）。

#![deny(unsafe_op_in_unsafe_fn)]

use std::ffi::{c_char, c_int, CStr, CString};

#[cfg(bnn_train_native)]
mod sys {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct BnnDataset {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct BnnTrainer {
        _p: [u8; 0],
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TrainCfg {
        pub n_classes: i32,
        pub hidden: [i32; 4],
        pub n_hidden: i32,
        pub batch: i32,
        pub lr: f32,
        pub weight_decay: f32,
        pub optimizer: i32,
        pub use_bn: i32,
        pub act_mask: i32,
        pub seed: u64,
    }

    extern "C" {
        pub fn bnn_dataset_make(kind: *const c_char, n: i32, seed: u64, err: *mut c_char,
                                errlen: usize) -> *mut BnnDataset;
        pub fn bnn_dataset_from_arrays(x: *const f32, y: *const i32, n: i32, dims: i32,
                                       classes: i32, err: *mut c_char, errlen: usize)
            -> *mut BnnDataset;
        pub fn bnn_dataset_load_idx(images: *const c_char, labels: *const c_char, limit: i32,
                                    err: *mut c_char, errlen: usize) -> *mut BnnDataset;
        pub fn bnn_dataset_free(d: *mut BnnDataset);
        pub fn bnn_dataset_len(d: *const BnnDataset) -> i32;
        pub fn bnn_dataset_dims(d: *const BnnDataset) -> i32;
        pub fn bnn_dataset_classes(d: *const BnnDataset) -> i32;
        pub fn bnn_dataset_x(d: *const BnnDataset) -> *const f32;
        pub fn bnn_dataset_y(d: *const BnnDataset) -> *const i32;

        pub fn bnn_trainer_new(in_dim: i32, cfg: *const TrainCfg, err: *mut c_char,
                               errlen: usize) -> *mut BnnTrainer;
        pub fn bnn_trainer_free(t: *mut BnnTrainer);
        pub fn bnn_trainer_step_epoch(t: *mut BnnTrainer, d: *const BnnDataset) -> f32;
        pub fn bnn_trainer_eval(t: *mut BnnTrainer, d: *const BnnDataset) -> f32;
        pub fn bnn_trainer_loss(t: *mut BnnTrainer, d: *const BnnDataset) -> f32;

        pub fn bnn_export_n_layers(t: *const BnnTrainer) -> i32;
        pub fn bnn_export_in_bits(t: *const BnnTrainer, i: i32) -> i32;
        pub fn bnn_export_out_dim(t: *const BnnTrainer, i: i32) -> i32;
        pub fn bnn_export_sign_out(t: *const BnnTrainer, i: i32) -> i32;
        pub fn bnn_export_scale(t: *const BnnTrainer, i: i32) -> f32;
        pub fn bnn_export_weight_words(t: *const BnnTrainer, i: i32) -> usize;
        pub fn bnn_export_weights(t: *const BnnTrainer, i: i32, out: *mut u64, len: usize) -> i32;
        pub fn bnn_export_bias(t: *const BnnTrainer, i: i32, out: *mut i32, len: usize) -> i32;
        pub fn bnn_export_warnings(t: *const BnnTrainer) -> i32;

        pub fn bnn_text_features(utf8: *const c_char, nbits: i32, out: *mut i8);
    }
}

#[cfg(not(bnn_train_native))]
mod sys {
    use std::ffi::c_char;

    #[repr(C)]
    pub struct BnnDataset {
        _p: [u8; 0],
    }
    #[repr(C)]
    pub struct BnnTrainer {
        _p: [u8; 0],
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct TrainCfg {
        pub n_classes: i32,
        pub hidden: [i32; 4],
        pub n_hidden: i32,
        pub batch: i32,
        pub lr: f32,
        pub weight_decay: f32,
        pub optimizer: i32,
        pub use_bn: i32,
        pub act_mask: i32,
        pub seed: u64,
    }

    macro_rules! stub_ptr {
        ($name:ident($($arg:ident : $ty:ty),*) -> $ret:ty) => {
            pub unsafe fn $name($(_: $ty),*) -> $ret {
                unsafe { std::ptr::null_mut() }
            }
        };
    }

    pub unsafe fn bnn_dataset_make(
        _kind: *const c_char,
        _n: i32,
        _seed: u64,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnDataset {
        std::ptr::null_mut()
    }
    pub unsafe fn bnn_dataset_load_idx(
        _images: *const c_char,
        _labels: *const c_char,
        _limit: i32,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnDataset {
        std::ptr::null_mut()
    }
    pub unsafe fn bnn_dataset_free(_d: *mut BnnDataset) {}
    pub unsafe fn bnn_dataset_len(_d: *const BnnDataset) -> i32 {
        0
    }
    pub unsafe fn bnn_dataset_dims(_d: *const BnnDataset) -> i32 {
        0
    }
    pub unsafe fn bnn_dataset_classes(_d: *const BnnDataset) -> i32 {
        0
    }
    pub unsafe fn bnn_dataset_x(_d: *const BnnDataset) -> *const f32 {
        std::ptr::null()
    }
    pub unsafe fn bnn_dataset_y(_d: *const BnnDataset) -> *const i32 {
        std::ptr::null()
    }
    pub unsafe fn bnn_trainer_new(
        _in_dim: i32,
        _cfg: *const TrainCfg,
        _err: *mut c_char,
        _errlen: usize,
    ) -> *mut BnnTrainer {
        std::ptr::null_mut()
    }
    pub unsafe fn bnn_trainer_free(_t: *mut BnnTrainer) {}
    pub unsafe fn bnn_trainer_step_epoch(_t: *mut BnnTrainer, _d: *const BnnDataset) -> f32 {
        f32::NAN
    }
    pub unsafe fn bnn_trainer_eval(_t: *mut BnnTrainer, _d: *const BnnDataset) -> f32 {
        f32::NAN
    }
    pub unsafe fn bnn_trainer_loss(_t: *mut BnnTrainer, _d: *const BnnDataset) -> f32 {
        f32::NAN
    }
    pub unsafe fn bnn_export_n_layers(_t: *const BnnTrainer) -> i32 {
        0
    }
    pub unsafe fn bnn_export_in_bits(_t: *const BnnTrainer, _i: i32) -> i32 {
        -1
    }
    pub unsafe fn bnn_export_out_dim(_t: *const BnnTrainer, _i: i32) -> i32 {
        -1
    }
    pub unsafe fn bnn_export_sign_out(_t: *const BnnTrainer, _i: i32) -> i32 {
        -1
    }
    pub unsafe fn bnn_export_scale(_t: *const BnnTrainer, _i: i32) -> f32 {
        1.0
    }
    pub unsafe fn bnn_export_weight_words(_t: *const BnnTrainer, _i: i32) -> usize {
        0
    }
    pub unsafe fn bnn_export_weights(
        _t: *const BnnTrainer,
        _i: i32,
        _out: *mut u64,
        _len: usize,
    ) -> i32 {
        -1
    }
    pub unsafe fn bnn_export_bias(
        _t: *const BnnTrainer,
        _i: i32,
        _out: *mut i32,
        _len: usize,
    ) -> i32 {
        -1
    }
    pub unsafe fn bnn_export_warnings(_t: *const BnnTrainer) -> i32 {
        0
    }
    pub unsafe fn bnn_text_features(_utf8: *const c_char, _nbits: i32, _out: *mut i8) {}
}

pub const AVAILABLE: bool = cfg!(bnn_train_native);

fn take_err(buf: &[c_char]) -> String {
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) };
    let t = s.to_string_lossy().trim().to_string();
    if t.is_empty() {
        "未知错误".to_string()
    } else {
        t
    }
}

fn cstring(s: &str) -> Result<CString, String> {
    CString::new(s).map_err(|e| format!("字符串含 NUL: {e}"))
}

// ---------------------------------------------------------------------------
// 数据集
// ---------------------------------------------------------------------------

pub struct Dataset {
    ptr: *mut sys::BnnDataset,
    len: i32,
    dims: i32,
    classes: i32,
}

unsafe impl Send for Dataset {}

impl Dataset {
    pub fn synthetic(kind: &str, n: i32, seed: u64) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-train 未编译（缺少 C 工具链）".to_string());
        }
        let k = cstring(kind)?;
        let mut err = [0 as c_char; 256];
        let ptr = unsafe { sys::bnn_dataset_make(k.as_ptr(), n, seed, err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            return Err(take_err(&err));
        }
        Ok(Self {
            ptr,
            len: unsafe { sys::bnn_dataset_len(ptr) },
            dims: unsafe { sys::bnn_dataset_dims(ptr) },
            classes: unsafe { sys::bnn_dataset_classes(ptr) },
        })
    }

    /// 读取 MNIST 风格 IDX（像素 >127 → +1，其余 → -1）。
    pub fn idx(images: &str, labels: &str, limit: i32) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-train 未编译（缺少 C 工具链）".to_string());
        }
        let ci = cstring(images)?;
        let cl = cstring(labels)?;
        let mut err = [0 as c_char; 256];
        let ptr = unsafe {
            sys::bnn_dataset_load_idx(ci.as_ptr(), cl.as_ptr(), limit, err.as_mut_ptr(), err.len())
        };
        if ptr.is_null() {
            return Err(take_err(&err));
        }
        Ok(Self {
            ptr,
            len: unsafe { sys::bnn_dataset_len(ptr) },
            dims: unsafe { sys::bnn_dataset_dims(ptr) },
            classes: unsafe { sys::bnn_dataset_classes(ptr) },
        })
    }

    pub fn from_arrays(x: &[f32], y: &[i32], n: i32, dims: i32, classes: i32) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-train 未编译".to_string());
        }
        if x.len() < (n as usize) * (dims as usize) || y.len() < n as usize {
            return Err("数组长度不足".to_string());
        }
        let mut err = [0 as c_char; 256];
        let ptr = unsafe {
            sys::bnn_dataset_from_arrays(
                x.as_ptr(),
                y.as_ptr(),
                n,
                dims,
                classes,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if ptr.is_null() {
            return Err(take_err(&err));
        }
        Ok(Self { ptr, len: n, dims, classes })
    }

    pub fn len(&self) -> i32 {
        self.len
    }
    pub fn dims(&self) -> i32 {
        self.dims
    }
    pub fn classes(&self) -> i32 {
        self.classes
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// 特征视图（行主序 n×dims）。
    pub fn x(&self) -> &[f32] {
        if !AVAILABLE || self.len == 0 {
            return &[];
        }
        let p = unsafe { sys::bnn_dataset_x(self.ptr) };
        unsafe { std::slice::from_raw_parts(p, (self.len as usize) * (self.dims as usize)) }
    }

    pub fn y(&self) -> &[i32] {
        if !AVAILABLE || self.len == 0 {
            return &[];
        }
        let p = unsafe { sys::bnn_dataset_y(self.ptr) };
        unsafe { std::slice::from_raw_parts(p, self.len as usize) }
    }
}

impl Drop for Dataset {
    fn drop(&mut self) {
        if AVAILABLE {
            unsafe { sys::bnn_dataset_free(self.ptr) }
        }
    }
}

// ---------------------------------------------------------------------------
// 训练配置
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TrainCfg {
    pub n_classes: i32,
    pub hidden: Vec<i32>,
    pub batch: i32,
    pub lr: f32,
    pub weight_decay: f32,
    pub adam: bool,
    pub use_bn: bool,
    /// STE 掩码：true = |z|≤1 才回传（默认）；false = 恒等直通 dz=da
    pub act_mask: bool,
    pub seed: u64,
}

impl TrainCfg {
    pub fn new(n_classes: i32, hidden: &[i32]) -> Self {
        Self {
            n_classes,
            hidden: hidden.to_vec(),
            batch: 32,
            lr: 0.03,
            weight_decay: 0.0,
            adam: true,
            use_bn: true,
            act_mask: true,
            seed: 0x5EED_BEEF_1234_5678,
        }
    }

    fn to_c(&self) -> Result<sys::TrainCfg, String> {
        if self.hidden.len() > 4 {
            return Err("隐藏层最多 4 层".to_string());
        }
        let mut hidden = [0i32; 4];
        for (i, &h) in self.hidden.iter().enumerate() {
            hidden[i] = h;
        }
        Ok(sys::TrainCfg {
            n_classes: self.n_classes,
            hidden,
            n_hidden: self.hidden.len() as i32,
            batch: self.batch,
            lr: self.lr,
            weight_decay: self.weight_decay,
            optimizer: if self.adam { 1 } else { 0 },
            use_bn: if self.use_bn { 1 } else { 0 },
            act_mask: if self.act_mask { 1 } else { 0 },
            seed: self.seed,
        })
    }
}

// ---------------------------------------------------------------------------
// 训练器
// ---------------------------------------------------------------------------

pub struct Trainer {
    ptr: *mut sys::BnnTrainer,
}

unsafe impl Send for Trainer {}

impl Trainer {
    pub fn new(in_dim: i32, cfg: &TrainCfg) -> Result<Self, String> {
        if !AVAILABLE {
            return Err("bnn-train 未编译".to_string());
        }
        let c = cfg.to_c()?;
        let mut err = [0 as c_char; 256];
        let ptr = unsafe { sys::bnn_trainer_new(in_dim, &c, err.as_mut_ptr(), err.len()) };
        if ptr.is_null() {
            return Err(take_err(&err));
        }
        Ok(Self { ptr })
    }

    /// 训练一个 epoch，返回平均 loss。
    pub fn step_epoch(&mut self, d: &Dataset) -> f32 {
        unsafe { sys::bnn_trainer_step_epoch(self.ptr, d.ptr) }
    }

    pub fn eval(&mut self, d: &Dataset) -> f32 {
        unsafe { sys::bnn_trainer_eval(self.ptr, d.ptr) }
    }

    pub fn loss(&mut self, d: &Dataset) -> f32 {
        unsafe { sys::bnn_trainer_loss(self.ptr, d.ptr) }
    }

    pub fn n_layers(&self) -> usize {
        unsafe { sys::bnn_export_n_layers(self.ptr).max(0) as usize }
    }

    pub fn warnings(&self) -> i32 {
        unsafe { sys::bnn_export_warnings(self.ptr) }
    }

    /// 取出一层折叠后的可部署参数（±1 打包权重 + 整型偏置）。
    pub fn export_layer(&self, i: usize) -> Result<ExportedLayer, String> {
        let idx = i as i32;
        let in_bits = unsafe { sys::bnn_export_in_bits(self.ptr, idx) };
        let out_dim = unsafe { sys::bnn_export_out_dim(self.ptr, idx) };
        if in_bits <= 0 || out_dim <= 0 {
            return Err(format!("层 {i} 不存在"));
        }
        let words = unsafe { sys::bnn_export_weight_words(self.ptr, idx) };
        let mut w = vec![0u64; words];
        let mut b = vec![0i32; out_dim as usize];
        if unsafe { sys::bnn_export_weights(self.ptr, idx, w.as_mut_ptr(), words) } != 0 {
            return Err(format!("层 {i} 权重导出失败"));
        }
        if unsafe { sys::bnn_export_bias(self.ptr, idx, b.as_mut_ptr(), b.len()) } != 0 {
            return Err(format!("层 {i} 偏置导出失败"));
        }
        Ok(ExportedLayer {
            in_bits,
            out_dim,
            sign_out: unsafe { sys::bnn_export_sign_out(self.ptr, idx) } != 0,
            scale: unsafe { sys::bnn_export_scale(self.ptr, idx) },
            weights: w,
            bias: b,
        })
    }

    pub fn export_all(&self) -> Result<Vec<ExportedLayer>, String> {
        (0..self.n_layers()).map(|i| self.export_layer(i)).collect()
    }
}

impl Drop for Trainer {
    fn drop(&mut self) {
        if AVAILABLE {
            unsafe { sys::bnn_trainer_free(self.ptr) }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportedLayer {
    pub in_bits: i32,
    pub out_dim: i32,
    pub sign_out: bool,
    pub scale: f32,
    pub weights: Vec<u64>,
    pub bias: Vec<i32>,
}

// ---------------------------------------------------------------------------
// 文本特征（训练与推理共用同一实现）
// ---------------------------------------------------------------------------

pub fn text_features(text: &str, nbits: usize) -> Vec<i8> {
    let mut out = vec![-1i8; nbits];
    if !AVAILABLE {
        return out;
    }
    let Ok(c) = CString::new(text) else {
        return out;
    };
    unsafe { sys::bnn_text_features(c.as_ptr(), nbits as c_int, out.as_mut_ptr()) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn train_xor_reaches_100() {
        if !AVAILABLE {
            return;
        }
        // 与 tests/test_train.c 一致的确定性种子（同配置下已确认收敛）
        let tr = Dataset::synthetic("xor2", 256, 0x1111).unwrap();
        let te = Dataset::synthetic("xor2", 128, 0x2222).unwrap();
        let mut cfg = TrainCfg::new(2, &[16]);
        cfg.batch = 32;
        cfg.lr = 0.05;
        cfg.seed = 0xABCDEF01;
        let mut t = Trainer::new(2, &cfg).unwrap();
        for _ in 0..200 {
            t.step_epoch(&tr);
        }
        assert_eq!(t.eval(&te), 1.0);
        let layers = t.export_all().unwrap();
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0].in_bits, 2);
        // 第 0 层：2 输入 -> 16 输出，每行 ceil(2/64)=1 个 u64，共 16 个词
        assert_eq!(layers[0].weights.len(), 16);
        assert_eq!(layers[0].bias.len(), 16);
    }

    #[test]
    fn text_features_are_stable() {
        if !AVAILABLE {
            return;
        }
        let a = text_features("你好，介绍一下你自己", 256);
        let b = text_features("你好，介绍一下你自己", 256);
        assert_eq!(a, b);
        assert!(a.iter().any(|&v| v > 0));
    }
}
