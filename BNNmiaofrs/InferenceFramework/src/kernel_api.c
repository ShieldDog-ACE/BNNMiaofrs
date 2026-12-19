/*
 * kernel_api.c — bnn_kernel.h 中 4 个 C ABI 函数的落地实现
 *
 * 这 4 个函数是推理框架对 Rust 调用层的唯一契约面：
 * Rust 侧 crates/bnn-core/src/ffi.rs 通过函数指针表把它们注册进 KernelAbi，
 * 之后 RandomKernel/NativeKernel 的 binary_dot / binary_gemm / pack_signs 全部落到这里。
 *
 * 语义严格对齐 bnn_kernel.h：
 *   bit = 1 → +1，bit = 0 → -1；binary_dot 返回 2*same - nbits。
 */
#include "bnn_kernel.h"

#include "internal.h"

/* 统计 nbits 个有效位中的置位数量（尾部不足 64 位的部分按掩码忽略）。 */
int bnn_popcount(const uint64_t *words, size_t nbits)
{
    if (words == NULL || nbits == 0) {
        return 0;
    }
    bnn_bits_init();
    return (int)g_bnn_bits.popcount(words, nbits);
}

/* 二值点积：2 * popcount(XNOR(a,b)) - nbits。 */
int bnn_binary_dot(const uint64_t *a, const uint64_t *b, size_t nbits)
{
    if (a == NULL || b == NULL || nbits == 0) {
        return 0;
    }
    bnn_bits_init();
    return g_bnn_bits.dot(a, b, nbits);
}

/* 位打包：signs 中 >0 → +1（置 1），其余 → -1（置 0）。 */
void bnn_pack_signs(const int8_t *signs, uint64_t *out, size_t n)
{
    if (signs == NULL || out == NULL || n == 0) {
        return;
    }
    bnn_bits_init();
    g_bnn_bits.pack(signs, out, n);
}

/*
 * 二值 GEMM：out[o] = bnn_binary_dot(input, weights + o*words, in_bits)。
 * 行主序权重，每行 words = ceil(in_bits/64) 个 u64。
 */
void bnn_binary_gemm(const uint64_t *input, const uint64_t *weights, int32_t *out,
                     size_t in_bits, size_t out_dim)
{
    if (input == NULL || weights == NULL || out == NULL || in_bits == 0) {
        return;
    }
    bnn_bits_init();

    const size_t wper = bnn_words(in_bits);
    for (size_t o = 0; o < out_dim; ++o) {
        out[o] = g_bnn_bits.dot(input, weights + o * wper, in_bits);
    }
}
