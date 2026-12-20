/*
 * bnn_kernel.h — 底层 BNN 内核 C ABI 契约
 *
 * 由 Rust 调用层 (../crates/bnn-core/src/ffi.rs) 定义。
 * 底层用 C / C++ / 汇编实现这些函数并注册到 Rust 函数表。
 * 约束：纯 CPU，不使用 GPU/CUDA；仅 C/C++/汇编实现。
 * 兼容架构：x64 (x86_64)、arm (aarch64/armv7)、x86 (i686)。
 *
 * 位约定：bit=1 表示 +1，bit=0 表示 -1；每 64 位一个 uint64_t 词。
 */
#ifndef BNN_KERNEL_H
#define BNN_KERNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 统计 nbits 个有效位中的置位数量 */
int bnn_popcount(const uint64_t *words, size_t nbits);

/* 二值点积：返回 2*same - nbits，其中 same = popcount(XNOR(a,b)) */
int bnn_binary_dot(const uint64_t *a, const uint64_t *b, size_t nbits);

/* 位打包：signs 长度 n，>0 视为 +1；写入 ceil(n/64) 个 uint64_t */
void bnn_pack_signs(const int8_t *signs, uint64_t *out, size_t n);

/* 二值 GEMM：out[o] = bnn_binary_dot(input, weights + o*W, in_bits) */
void bnn_binary_gemm(const uint64_t *input,
                     const uint64_t *weights,
                     int32_t *out,
                     size_t in_bits,
                     size_t out_dim);

#ifdef __cplusplus
}
#endif

#endif /* BNN_KERNEL_H */
