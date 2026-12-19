/*
 * bits_portable.c — 可移植标量位运算内核（三架构兜底）
 *
 * 全部用 64 位 SWAR 实现，不依赖任何 SIMD/外部库；
 * 作为 g_bnn_bits 的初始值，任何架构在任何编译选项下都能正确运行。
 */
#include "internal.h"

void bnn_pack_signs_ref(const int8_t *signs, uint64_t *out, size_t n)
{
    size_t words = bnn_words(n);
    memset(out, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        if (signs[i] > 0) {
            out[i >> 6] |= 1ull << (i & 63u);
        }
    }
}

static uint64_t scalar_popcount(const uint64_t *words, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint64_t acc = 0;

    for (size_t i = 0; i < full; ++i) {
        acc += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        acc += bnn_swar_popcount64(words[full] & mask);
    }
    return acc;
}

static int scalar_dot(const uint64_t *a, const uint64_t *b, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint64_t same = 0;

    for (size_t i = 0; i < full; ++i) {
        same += bnn_swar_popcount64(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += bnn_swar_popcount64((~(a[full] ^ b[full])) & mask);
    }
    /* dot = 2 * same - bits：符号相同贡献 +1，相反贡献 -1。 */
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_scalar = {
    "scalar",
    BNN_ISA_SCALAR,
    64,
    scalar_popcount,
    scalar_dot,
    bnn_pack_signs_ref,
};
