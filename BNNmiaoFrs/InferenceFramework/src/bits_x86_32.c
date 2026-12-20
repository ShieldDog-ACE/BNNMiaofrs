/*
 * bits_x86_32.c — 32 位 x86（i686）位运算内核
 *
 * 该架构没有 POPCNT（除非 -mpopcnt 且 CPU 支持），也没有 pshufb 常见的 SSSE3 保证，
 * 因此采用 SSE2 SWAR：把 128 位寄存器视为 4 个 32 位 lane，用移位掩码法并行计数。
 * 若构建时未开启 SSE2（-mno-sse2），自动退回 64 位标量 SWAR。
 */
#if defined(__i386__) || defined(_M_IX86)

#include "internal.h"

#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
#include <emmintrin.h>

/* 4 个 32 位 lane 并行 popcount，每 lane 结果 ≤ 32 */
static inline __m128i popcnt_epi32(__m128i v)
{
    const __m128i m1 = _mm_set1_epi32(0x55555555);
    const __m128i m2 = _mm_set1_epi32(0x33333333);
    const __m128i m4 = _mm_set1_epi32(0x0F0F0F0F);

    v = _mm_sub_epi32(v, _mm_and_si128(_mm_srli_epi32(v, 1), m1));
    v = _mm_add_epi32(_mm_and_si128(v, m2), _mm_and_si128(_mm_srli_epi32(v, 2), m2));
    v = _mm_and_si128(_mm_add_epi32(v, _mm_srli_epi32(v, 4)), m4);
    v = _mm_add_epi32(v, _mm_srli_epi32(v, 8));
    v = _mm_add_epi32(v, _mm_srli_epi32(v, 16));
    return v;
}

static inline uint64_t hsum_epi32(__m128i v)
{
    uint32_t lanes[4];
    _mm_storeu_si128((__m128i *)(void *)lanes, v);
    return (uint64_t)lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

static uint64_t sse2_popcount32(const uint64_t *words, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    __m128i acc = _mm_setzero_si128();
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(words + i));
        acc = _mm_add_epi32(acc, popcnt_epi32(v));
    }
    uint64_t total = hsum_epi32(acc);

    for (; i < full; ++i) {
        total += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        total += bnn_swar_popcount64(words[full] & mask);
    }
    return total;
}

static int sse2_dot32(const uint64_t *a, const uint64_t *b, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    const __m128i ones = _mm_set1_epi32(-1);
    __m128i acc = _mm_setzero_si128();
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        __m128i eq = _mm_andnot_si128(_mm_xor_si128(va, vb), ones);
        acc = _mm_add_epi32(acc, popcnt_epi32(eq));
    }
    uint64_t same = hsum_epi32(acc);

    for (; i < full; ++i) {
        same += bnn_swar_popcount64(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += bnn_swar_popcount64((~(a[full] ^ b[full])) & mask);
    }
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_sse2_32 = {
    "sse2-32",
    BNN_ISA_SSE2,
    128,
    sse2_popcount32,
    sse2_dot32,
    bnn_pack_signs_ref,
};

#else /* 无 SSE2：退回 64 位标量 SWAR，仅改名以便运行期日志区分 */

static uint64_t scalar32_popcount(const uint64_t *words, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint64_t acc = 0;

    for (size_t i = 0; i < full; ++i) {
        acc += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        acc += bnn_swar_popcount64(words[full] & ((1ull << rem) - 1ull));
    }
    return acc;
}

static int scalar32_dot(const uint64_t *a, const uint64_t *b, size_t bits)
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
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_sse2_32 = {
    "scalar-32",
    BNN_ISA_SCALAR,
    64,
    scalar32_popcount,
    scalar32_dot,
    bnn_pack_signs_ref,
};

#endif

#else
typedef int bnn_unused_x86_32_t;
#endif /* __i386__ */
