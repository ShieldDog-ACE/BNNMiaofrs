/*
 * bnn_ternary.h — 三值（1.58-bit / BitNet b1.58）权重与激活
 *
 * 为什么需要它
 *   BNN 是 ±1（1 bit）；BitNet b1.58 的权重是 {-1, 0, +1}（log2(3)≈1.58 bit）。
 *   本项目要「用我们自己的推理框架」跑这类模型，第一步就是把三值表示与点积
 *   做进内核层，而不是依赖 llama.cpp。
 *
 * 表示（双位平面，便于位运算与 SIMD）
 *   +1 → pos=1, neg=0
 *   -1 → pos=0, neg=1
 *    0 → pos=0, neg=0
 *   每个平面按 64 位一个 uint64_t 词，位序与 BNN 一致（第 i 位在 word[i/64] 的 i%64）。
 *
 * 点积恒等式
 *   dot = popcount((ap & bp) | (an & bn)) − popcount((ap & bn) | (an & bp))
 *   同一位置的两个乘积集合互斥，可直接用 OR 合并后各做一次 popcount。
 *
 * 纯 CPU、仅 C/汇编；x64 走 AVX2 半字节查表，其余架构走标量 SWAR。
 */
#ifndef BNN_TERNARY_H
#define BNN_TERNARY_H

#include "bnn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* 打包 int8 三值序列（-1/0/+1）到双位平面。pos/neg 各需 words_for(n) 个 u64。 */
BNN_API void bnn_ternary_pack(const int8_t *v, size_t n, uint64_t *pos, uint64_t *neg);

/* BitNet b1.58 量化：scale = mean(|w|)，q_i = clamp(round(w_i/scale), -1, 1)。
 * 返回 scale（若全 0 则返回 1.0）。q 长度 n。 */
BNN_API float bnn_ternary_quantize(const float *w, size_t n, int8_t *q);

/* 三值点积：Σ a_i·b_i，返回整数（范围 [-nbits, nbits]）。 */
BNN_API int32_t bnn_ternary_dot(const uint64_t *ap, const uint64_t *an,
                               const uint64_t *bp, const uint64_t *bn, size_t nbits);

/* 三值 GEMM：out[o] = dot(x, W[o])，W 行主序、每行 words_for(nbits) 个词。 */
BNN_API void bnn_ternary_gemm(const uint64_t *xp, const uint64_t *xn,
                              const uint64_t *wp, const uint64_t *wn,
                              int32_t *out, size_t nbits, size_t out_dim);

/* 当前选用的三值内核名："avx2" / "scalar"。 */
BNN_API const char *bnn_ternary_isa(void);

#ifdef __cplusplus
}
#endif

#endif /* BNN_TERNARY_H */
