/*
 * bnn_train.h — BNN 训练框架（纯 CPU，C11）
 *
 * 设计见 ../../AI-BNN任务书/训练框架设计-v1.md：
 *   - 前向：实数潜权重 W 取 sign(W) ∈ {±1}，隐藏层 BN（可选）+ sign 激活；
 *   - 反向：STE（sign 直通 + |z|≤1 掩码、|W|≤1 掩码）；
 *   - 损失：softmax 交叉熵；优化器 SGD(momentum) / Adam；
 *   - 导出：BN 折叠为「整型偏置 + scale」，权重按 ±1 位打包，供推理框架加载。
 *
 * 约束：纯 CPU；仅 C；兼容 x64/arm/x86；调用与编排由 Rust 负责（准则五）。
 */
#ifndef BNN_TRAIN_H
#define BNN_TRAIN_H

#include "bnn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 隐藏层上限（含输出层最多 MAX+1 层） */
#define BNN_TRAIN_MAX_HIDDEN 4
#define BNN_TRAIN_MAX_LAYERS (BNN_TRAIN_MAX_HIDDEN + 1)

/* ------------------------------------------------------------------ */
/* 数据集                                                              */
/* ------------------------------------------------------------------ */

typedef struct bnn_dataset bnn_dataset;
typedef struct bnn_trainer bnn_trainer;

/* kind: "xor2" | "blobs" | "parity8"（特征均为 ±1，n_classes 均为 2） */
BNN_API bnn_dataset *bnn_dataset_make(const char *kind, int32_t n, uint64_t seed,
                                      char *err, size_t errlen);
/* 从外部数组构造（x 为 n*dims 行主序 ±1，y 为标签 [0,n_classes)）。 */
BNN_API bnn_dataset *bnn_dataset_from_arrays(const float *x, const int32_t *y, int32_t n,
                                             int32_t dims, int32_t n_classes,
                                             char *err, size_t errlen);
/* 读取 MNIST 风格 IDX 文件（uint8 像素 >127 → +1，其余 → -1）。
 * limit > 0 时只取前 limit 个样本。 */
BNN_API bnn_dataset *bnn_dataset_load_idx(const char *images_path, const char *labels_path,
                                         int32_t limit, char *err, size_t errlen);
BNN_API void bnn_dataset_free(bnn_dataset *d);
BNN_API int32_t bnn_dataset_len(const bnn_dataset *d);
BNN_API int32_t bnn_dataset_dims(const bnn_dataset *d);
BNN_API int32_t bnn_dataset_classes(const bnn_dataset *d);
BNN_API const float *bnn_dataset_x(const bnn_dataset *d);
BNN_API const int32_t *bnn_dataset_y(const bnn_dataset *d);

/* ------------------------------------------------------------------ */
/* 训练配置与训练器                                                    */
/* ------------------------------------------------------------------ */

typedef struct bnn_train_cfg {
    int32_t n_classes;
    int32_t hidden[BNN_TRAIN_MAX_HIDDEN];
    int32_t n_hidden;
    int32_t batch;
    float lr;
    float weight_decay;
    int32_t optimizer; /* 0 = SGD+momentum, 1 = Adam */
    int32_t use_bn;    /* 隐藏层是否用 BN */
    int32_t act_mask;  /* 1 = STE 用 |z|≤1 掩码（默认）；0 = 恒等 STE（dz=da） */
    uint64_t seed;
} bnn_train_cfg;

BNN_API void bnn_train_cfg_default(bnn_train_cfg *cfg);

BNN_API bnn_trainer *bnn_trainer_new(int32_t in_dim, const bnn_train_cfg *cfg,
                                     char *err, size_t errlen);
BNN_API void bnn_trainer_free(bnn_trainer *t);

/* 跑一个 epoch（内部乱序、按 batch 处理），返回该轮平均 loss。 */
BNN_API float bnn_trainer_step_epoch(bnn_trainer *t, const bnn_dataset *d);
/* 评估准确率（eval 模式：BN 用 running 统计）。 */
BNN_API float bnn_trainer_eval(bnn_trainer *t, const bnn_dataset *d);
/* 全数据集（训练模式、单 batch）交叉熵，供梯度校验。要求 d.n <= batch。 */
BNN_API float bnn_trainer_loss(bnn_trainer *t, const bnn_dataset *d);

/* ------------------------------------------------------------------ */
/* 导出（BN 已折叠）                                                    */
/* ------------------------------------------------------------------ */

BNN_API int32_t bnn_export_n_layers(const bnn_trainer *t);
BNN_API int32_t bnn_export_in_bits(const bnn_trainer *t, int32_t i);
BNN_API int32_t bnn_export_out_dim(const bnn_trainer *t, int32_t i);
BNN_API int32_t bnn_export_sign_out(const bnn_trainer *t, int32_t i);
BNN_API float bnn_export_scale(const bnn_trainer *t, int32_t i);
BNN_API size_t bnn_export_weight_words(const bnn_trainer *t, int32_t i);
/* 打包 ±1 权重（bit=1 表示 +1），行主序，行内尾位清零。 */
BNN_API int32_t bnn_export_weights(const bnn_trainer *t, int32_t i, uint64_t *out,
                                   size_t out_len);
/* 折叠后的整型偏置。 */
BNN_API int32_t bnn_export_bias(const bnn_trainer *t, int32_t i, int32_t *out, size_t out_len);
/* 折叠期 gamma<0 的告警次数。 */
BNN_API int32_t bnn_export_warnings(const bnn_trainer *t);

/* ------------------------------------------------------------------ */
/* 诊断（测试用：所有权重/梯度读写）                                     */
/* ------------------------------------------------------------------ */

BNN_API int32_t bnn_trainer_set_weights(bnn_trainer *t, int32_t i, const float *w, size_t len);
BNN_API int32_t bnn_trainer_get_weights(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_get_grad_w(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_get_grad_b(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_set_b(bnn_trainer *t, int32_t i, const float *b, size_t len);
BNN_API int32_t bnn_trainer_get_b(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_set_beta(bnn_trainer *t, int32_t i, const float *b, size_t len);
BNN_API int32_t bnn_trainer_set_gamma(bnn_trainer *t, int32_t i, const float *g, size_t len);
BNN_API int32_t bnn_trainer_get_gamma(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_get_grad_gamma(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_get_beta(const bnn_trainer *t, int32_t i, float *out, size_t len);
BNN_API int32_t bnn_trainer_get_grad_beta(const bnn_trainer *t, int32_t i, float *out, size_t len);
/* 全数据集前向+反向（不更新参数、不跑优化器），填好梯度供有限差分比对。 */
BNN_API int32_t bnn_train_debug_backward(bnn_trainer *t, const bnn_dataset *d);

/* 仅供梯度校验：soft 模式（实数权重 + tanh 激活），使损失处处可微。 */
BNN_API void bnn_trainer_set_soft_mode(bnn_trainer *t, int32_t on);

/* ------------------------------------------------------------------ */
/* 文本特征（供对话示例：同一套特征化同时用于训练与推理）                */
/* ------------------------------------------------------------------ */

/* 把 UTF-8 文本映射为 nbits 个 ±1 特征（码点 + 相邻码点二元组，FNV-1a 散列）。 */
BNN_API void bnn_text_features(const char *utf8, int32_t nbits, int8_t *out);

#ifdef __cplusplus
}
#endif

#endif /* BNN_TRAIN_H */
