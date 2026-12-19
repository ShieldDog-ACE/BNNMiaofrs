/*
 * internal.h — 推理框架内部接口（不对外导出）
 *
 * 划分：
 *   bits_*.c     各架构位运算实现（scalar / sse2 / ssse3 / avx2 / neon）
 *   cpu.c        运行期特性探测与实现选择，导出 g_bnn_bits
 *   kernel_api.c bnn_kernel.h 的 4 个 C ABI 函数，转调 g_bnn_bits
 *   layers.c     层算子（binarize / dense / conv2d / maxpool / flatten）
 *   graph.c      图构建、形状与布局校验、顺序执行
 *   model_io.c   BNN1 / BNN2 模型容器读写
 */
#ifndef BNN_INTERNAL_H
#define BNN_INTERNAL_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "bnn_infer.h"
#include "bnn_types.h"

/* 位运算实现的一组成员函数。全部纯 CPU、无全局可变状态。 */
typedef struct bnn_bits_impl {
    const char *name; /* 展示名 */
    bnn_isa_t isa;
    int width; /* 64 / 128 / 256 */

    /* 统计前 bits 个有效位的置位数量（尾部位按掩码忽略）。 */
    uint64_t (*popcount)(const uint64_t *words, size_t bits);
    /* XNOR 点积：2 * popcount(~(a^b)) - bits，支持任意非 64 倍数位宽。 */
    int (*dot)(const uint64_t *a, const uint64_t *b, size_t bits);
    /* ±1 打包（>0 为 +1）。 */
    void (*pack)(const int8_t *signs, uint64_t *out, size_t n);
} bnn_bits_impl;

/* 当前选中的实现（cpu.c 初始化后只读）。 */
extern bnn_bits_impl g_bnn_bits;

/* 幂等初始化：按 CPU 特性把 g_bnn_bits 升级为最优实现。 */
void bnn_bits_init(void);

/* 各实现实例 */
extern const bnn_bits_impl bnn_bits_scalar;

#if defined(__x86_64__) || defined(_M_X64)
extern const bnn_bits_impl bnn_bits_popcnt; /* 仅 POPCNT，无 SIMD */
extern const bnn_bits_impl bnn_bits_ssse3;
extern const bnn_bits_impl bnn_bits_avx2;
#endif

#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
extern const bnn_bits_impl bnn_bits_neon;
#endif

#if defined(__i386__) || defined(_M_IX86)
extern const bnn_bits_impl bnn_bits_sse2_32; /* 32 位 SSE2 SWAR 路径 */
#endif

/* 图结构（对调用方不透明，框架内部可见；定义放此处供 graph.c / model_io.c 共用）。 */
typedef enum { BNN_ST_BITS = 1, BNN_ST_I32 = 2 } bnn_state_t;

struct bnn_graph {
    bnn_shape input;

    bnn_layer *layers;
    int n_layers;
    int cap;

    /* 构造期的「当前输出状态」 */
    bnn_shape cur;
    bnn_state_t cur_state;
    int cur_layout; /* -1 表示输入尚未定向 */

    /* 最终输出描述 */
    bnn_shape out;
    int out_binary;
    int out_layout;
};

/* ---- 通用工具（可用于任意实现） ---- */
static inline size_t bnn_words(size_t bits) { return (bits + 63u) >> 6; }

/* SWAR 64 位 popcount：任意位宽、任意架构均正确。 */
static inline uint64_t bnn_swar_popcount64(uint64_t x)
{
    x = x - ((x >> 1) & 0x5555555555555555ull);
    x = (x & 0x3333333333333333ull) + ((x >> 2) & 0x3333333333333333ull);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0Full;
    return (x * 0x0101010101010101ull) >> 56;
}

/* 参考打包实现（bits_portable.c），供各 SIMD 实现复用。 */
void bnn_pack_signs_ref(const int8_t *signs, uint64_t *out, size_t n);

/* 把 int32 激活按 sign 打包为线性位布局（第 i 位对应 i）。 */
void bnn_pack_i32_linear(const int32_t *in, size_t n, uint64_t *out);

/* 把 int32 (C,H,W) 激活打包为通道分组布局。 */
void bnn_pack_i32_chw(const int32_t *in, int32_t c, int32_t h, int32_t w, uint64_t *out);

/* 把 ±1 符号按通道分组布局打包。 */
void bnn_pack_signs_chw(const int8_t *signs, int32_t c, int32_t h, int32_t w, uint64_t *out);

/* ---- 层算子（layers.c） ---- */

/* 全连接：输入线性位布局，weights 行主序 [out_dim][words_for(in_bits)]。 */
void bnn_dense_bin(const uint64_t *input, const uint64_t *weights,
                   const int32_t *bias, int32_t bias_len,
                   int32_t in_bits, int32_t out_dim, int32_t *out);

/* 二值卷积：输入通道分组布局 [H*W][CG]，weights [out_c][kh][kw][CG]。
 * zero_words 为长度 CG 的全零词（padding 用，等价于 -1）。 */
void bnn_conv2d_bin(const uint64_t *input, int32_t in_c, int32_t in_h, int32_t in_w,
                    const uint64_t *weights, const int32_t *bias, int32_t bias_len,
                    int32_t out_c, int32_t kh, int32_t kw,
                    int32_t sh, int32_t sw, int32_t pad,
                    const uint64_t *zero_words, int32_t *out);

/* 最大池化：通道分组布局，OR 等价于 ±1 取大。 */
void bnn_maxpool_bin(const uint64_t *input, int32_t c, int32_t in_h, int32_t in_w,
                     int32_t k, int32_t s, int32_t *out_h, int32_t *out_w,
                     uint64_t *out);

/* 展平：通道分组布局 (C,H,W) → 线性布局 (C*H*W)。 */
void bnn_flatten_bin(const uint64_t *input, int32_t c, int32_t h, int32_t w, uint64_t *out);

/* 错误信息写入（err 可为 NULL）。 */
void bnn_set_err(char *err, size_t errlen, const char *fmt, ...);

#endif /* BNN_INTERNAL_H */
