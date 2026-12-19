/*
 * bnn_infer.h — BNN 推理框架高层 API（C ABI）
 *
 * 设计要点
 *   1. 底层位运算内核（popcount / XNOR 点积 / 位打包 / 二值 GEMM）通过
 *      `bnn_kernel.h` 的 4 个 C ABI 函数暴露，由 Rust 调用层注册使用；
 *      本头文件提供在其之上的「层 → 图 → 模型」能力。
 *   2. 全部计算在 CPU 完成，仅 C/汇编，兼容 x64 / arm / x86。
 *   3. 内存由调用方通过 *_free 释放；所有返回指针失败时为 NULL 并填写 err。
 *
 * 二值化语义
 *   - 激活值在「整数域」计算：acc = Σ binary_dot(...) + bias；
 *   - 若层 sign_out = 1，则把 acc 按 >=0 → +1、<0 → -1 打包成位，送入下一层；
 *   - 末层 sign_out = 0 时输出实数 logits = acc * scale。
 */
#ifndef BNN_INFER_H
#define BNN_INFER_H

#include "bnn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* 运行期信息                                                          */
/* ------------------------------------------------------------------ */

/* 主机架构族。 */
BNN_API bnn_arch_t bnn_arch_host(void);

/* 选中实现名："avx2" / "ssse3" / "sse2" / "popcnt" / "neon" / "scalar"。 */
BNN_API const char *bnn_isa_name(void);

/* 选中实现的位宽（64 / 128 / 256）。 */
BNN_API int bnn_isa_bits(void);

/* 框架 ABI 版本（与 Rust 侧 KernelAbi 对接校验）。 */
BNN_API uint32_t bnn_abi_version(void);

/* ------------------------------------------------------------------ */
/* 层与图                                                              */
/* ------------------------------------------------------------------ */

typedef enum bnn_layer_kind {
    /* 全连接二值层：线性位布局输入 → int32 输出（C=out_dim,H=1,W=1）。 */
    BNN_LAYER_DENSE = 0,
    /* 二值卷积：通道分组位布局输入 → int32 输出（C=out_c,H=out_h,W=out_w）。 */
    BNN_LAYER_CONV2D = 1,
    /* 二值最大池化：通道分组位布局输入 → 通道分组位布局输出（OR 等价于 ±1 取大）。 */
    BNN_LAYER_MAXPOOL = 2,
    /* 二值化：int32 (C,H,W) → 通道分组位布局。 */
    BNN_LAYER_BINARIZE = 3,
    /* 展平：通道分组位布局 (C,H,W) → 线性位布局 (C*H*W,1,1)。 */
    BNN_LAYER_FLATTEN = 4
} bnn_layer_kind;

BNN_API const char *bnn_layer_kind_str(bnn_layer_kind k);

/* 层描述（对调用方只读；由图持有并在 bnn_graph_free 时释放）。 */
typedef struct bnn_layer {
    char name[32];
    bnn_layer_kind kind;
    int sign_out; /* 1: 输出二值化打包；0: 保留 int32 */
    float scale;  /* 输出层还原系数（BN 折叠后的 scale） */

    bnn_shape in;  /* 输入形状 */
    bnn_shape out; /* 输出形状 */

    int32_t bias_len;
    int32_t *bias; /* 长度 = 输出通道数（DENSE 为 out_dim，CONV2D 为 out_c） */

    /* DENSE: [out_dim][words_for(in_bits)]；CONV2D: [out_c][kh][kw][cg]。行主序、位打包。 */
    uint64_t *weights;
    size_t weights_len;

    /* CONV2D 超参 */
    int32_t kh, kw, sh, sw, pad;

    /* MAXPOOL 超参 */
    int32_t pool_k, pool_s;
} bnn_layer;

/* 图（顺序执行，单输入单输出）。 */
typedef struct bnn_graph bnn_graph;

/* 创建图；input 为输入符号张量形状（C,H,W），所有层从该形状起逐层推导。 */
BNN_API bnn_graph *bnn_graph_new(bnn_shape input, char *err, size_t errlen);

/* 释放图及其全部层权重。 */
BNN_API void bnn_graph_free(bnn_graph *g);

BNN_API int bnn_graph_n_layers(const bnn_graph *g);
BNN_API const bnn_layer *bnn_graph_layer(const bnn_graph *g, int idx);
BNN_API bnn_shape bnn_graph_input_shape(const bnn_graph *g);
BNN_API bnn_shape bnn_graph_output_shape(const bnn_graph *g);

/* 输出元素个数（末层 out.c * out.h * out.w）。 */
BNN_API size_t bnn_graph_output_dim(const bnn_graph *g);

/* 添加全连接层。weights 长度必须 >= out_dim * words_for(in_bits)，按行主序打包。
 * 返回 BNN_OK 或错误码；错误信息写入 err。 */
BNN_API bnn_status bnn_graph_add_dense(bnn_graph *g, const char *name,
                                      int32_t in_bits, int32_t out_dim,
                                      const uint64_t *weights, size_t weights_len,
                                      const int32_t *bias, int32_t bias_len,
                                      float scale, int sign_out,
                                      char *err, size_t errlen);

/* 添加二值卷积层。in_c/in_h/in_w 必须与上一层输出形状一致。
 * weights: [out_c][kh][kw][cg] 行主序；cg = words_for(in_c)。
 * out_h = (in_h + 2*pad - kh) / sh + 1，要求整除行为一致（向下取整）。 */
BNN_API bnn_status bnn_graph_add_conv2d(bnn_graph *g, const char *name,
                                       int32_t in_c, int32_t in_h, int32_t in_w,
                                       int32_t out_c, int32_t kh, int32_t kw,
                                       int32_t sh, int32_t sw, int32_t pad,
                                       const uint64_t *weights, size_t weights_len,
                                       const int32_t *bias, int32_t bias_len,
                                       float scale, int sign_out,
                                       char *err, size_t errlen);

/* 添加最大池化层（输入必须为通道分组位布局）。 */
BNN_API bnn_status bnn_graph_add_maxpool(bnn_graph *g, const char *name,
                                        int32_t k, int32_t s,
                                        char *err, size_t errlen);

/* 添加二值化层（输入必须为 int32 激活）。 */
BNN_API bnn_status bnn_graph_add_binarize(bnn_graph *g, const char *name,
                                         char *err, size_t errlen);

/* 添加展平层（输入必须为通道分组位布局）。 */
BNN_API bnn_status bnn_graph_add_flatten(bnn_graph *g, const char *name,
                                        char *err, size_t errlen);

/* 执行推理。input_signs 为 ±1 序列（>0 视为 +1），长度需 >= 输入元素数；
 * out 至少容纳 bnn_graph_output_dim(g) 个 float。 */
BNN_API bnn_status bnn_graph_run(const bnn_graph *g,
                                const int8_t *input_signs, size_t n_in,
                                float *out, size_t n_out,
                                char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* 模型文件                                                            */
/* ------------------------------------------------------------------ */

/*
 * BNN1：与 Rust 侧 ../crates/bnn-core/src/model.rs 完全兼容，仅 DENSE 层。
 * BNN2：本框架自有容器，支持全部层类型；首部含输入形状。
 */

BNN_API bnn_graph *bnn_model_load(const char *path, char *err, size_t errlen);
BNN_API bnn_graph *bnn_model_load_mem(const void *data, size_t len, char *err, size_t errlen);

/* version 传 1 或 2。v1 要求图中只有 DENSE 层（否则 BNN_ERR_UNSUPPORTED）。 */
BNN_API bnn_status bnn_model_save(const bnn_graph *g, const char *path, int version,
                                 char *err, size_t errlen);

/* 便捷入口：加载文件并执行推理。 */
BNN_API bnn_status bnn_model_run_file(const char *path,
                                     const int8_t *input_signs, size_t n_in,
                                     float *out, size_t n_out,
                                     char *err, size_t errlen);

/* 生成人类可读的模型摘要（BNN1 / BNN2 均可），写入 buf 并保证 NUL 结尾。
 * 缓冲不足时内容被截断（仍 NUL 结尾）并返回 BNN_ERR_OVERFLOW。 */
BNN_API bnn_status bnn_model_summary(const char *path, char *buf, size_t buflen,
                                    char *err, size_t errlen);

/* ------------------------------------------------------------------ */
/* 直接调用内核（供 Rust FFI 与基准使用，与 bnn_kernel.h 同语义）        */
/* ------------------------------------------------------------------ */

BNN_API void bnn_kernel_init_cpu(void); /* 幂等；通常由库构造器自动调用 */

#ifdef __cplusplus
}
#endif

#endif /* BNN_INFER_H */
