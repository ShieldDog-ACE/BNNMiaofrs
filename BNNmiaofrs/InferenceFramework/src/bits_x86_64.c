/*
 * bits_x86_64.c — x86_64 位运算内核
 *
 * 三条路径，运行期由 cpu.c 依 CPUID 选择：
 *   popcnt  : 仅用 POPCNT 指令，无 SIMD（老 CPU / 关闭 AVX 时）
 *   ssse3   : 128 位 XNOR + pshufb 半字节查表 popcount + psadbw 累加
 *   avx2    : 256 位同上（一次处理 4 个 u64）
 *
 * 用 __attribute__((target("..."))) 逐函数开启指令集：
 *   - 二进制可在未开启 -mavx2 的情况下编译；
 *   - 只有运行期探测通过的 CPU 才会走到这些函数，避免非法指令。
 */
#if defined(__x86_64__) || defined(_M_X64)

#include <immintrin.h>

#include "internal.h"

/* ------------------------------------------------------------------ */
/* POPCNT 路径                                                         */
/* ------------------------------------------------------------------ */

__attribute__((target("popcnt"))) static uint64_t popcnt_popcount(const uint64_t *words,
                                                                 size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint64_t acc = 0;

    for (size_t i = 0; i < full; ++i) {
        acc += (uint64_t)__builtin_popcountll(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        acc += (uint64_t)__builtin_popcountll(words[full] & mask);
    }
    return acc;
}

__attribute__((target("popcnt"))) static int popcnt_dot(const uint64_t *a, const uint64_t *b,
                                                        size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint64_t same = 0;

    for (size_t i = 0; i < full; ++i) {
        same += (uint64_t)__builtin_popcountll(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += (uint64_t)__builtin_popcountll((~(a[full] ^ b[full])) & mask);
    }
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_popcnt = {
    "popcnt",
    BNN_ISA_SSE2,
    64,
    popcnt_popcount,
    popcnt_dot,
    bnn_pack_signs_ref,
};

/* ------------------------------------------------------------------ */
/* SSSE3 路径                                                          */
/* ------------------------------------------------------------------ */

#define BNN_NIBBLE_LUT                                                                 \
    _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4)

__attribute__((target("ssse3"))) static inline __m128i ssse3_popcount_bytes(__m128i v)
{
    const __m128i lut = BNN_NIBBLE_LUT;
    const __m128i low = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(v, low);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(v, 4), low);
    return _mm_add_epi8(_mm_shuffle_epi8(lut, lo), _mm_shuffle_epi8(lut, hi));
}

__attribute__((target("ssse3"))) static uint64_t ssse3_popcount(const uint64_t *words,
                                                                size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    __m128i acc = _mm_setzero_si128();
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        __m128i v = _mm_loadu_si128((const __m128i *)(const void *)(words + i));
        __m128i pc = ssse3_popcount_bytes(v);
        acc = _mm_add_epi64(acc, _mm_sad_epu8(pc, _mm_setzero_si128()));
    }
    acc = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
    uint64_t total = (uint64_t)_mm_cvtsi128_si64(acc);

    for (; i < full; ++i) {
        total += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        total += bnn_swar_popcount64(words[full] & mask);
    }
    return total;
}

__attribute__((target("ssse3"))) static int ssse3_dot(const uint64_t *a, const uint64_t *b,
                                                      size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    const __m128i ones = _mm_set1_epi8((char)0xFF);
    __m128i acc = _mm_setzero_si128();
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        __m128i va = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
        __m128i vb = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
        /* 逐位相等：~(a ^ b)，按字节掩成 0xFF/0x00 后统计置位数 */
        __m128i eq = _mm_andnot_si128(_mm_xor_si128(va, vb), ones);
        __m128i pc = ssse3_popcount_bytes(eq);
        acc = _mm_add_epi64(acc, _mm_sad_epu8(pc, _mm_setzero_si128()));
    }
    acc = _mm_add_epi64(acc, _mm_unpackhi_epi64(acc, acc));
    uint64_t same = (uint64_t)_mm_cvtsi128_si64(acc);

    for (; i < full; ++i) {
        same += bnn_swar_popcount64(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += bnn_swar_popcount64((~(a[full] ^ b[full])) & mask);
    }
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_ssse3 = {
    "ssse3",
    BNN_ISA_SSSE3,
    128,
    ssse3_popcount,
    ssse3_dot,
    bnn_pack_signs_ref,
};

/* ------------------------------------------------------------------ */
/* AVX2 路径                                                           */
/* ------------------------------------------------------------------ */

__attribute__((target("avx2"))) static inline __m256i avx2_popcount_bytes(__m256i v)
{
    /* pshufb 在 256 位下按 128 位 lane 独立工作，故 LUT 需复制到两个 lane */
    const __m256i lut = _mm256_broadcastsi128_si256(BNN_NIBBLE_LUT);
    const __m256i low = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, low);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}

__attribute__((target("avx2"))) static inline uint64_t avx2_hsum(__m256i acc)
{
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}

__attribute__((target("avx2"))) static uint64_t avx2_popcount(const uint64_t *words,
                                                              size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 4 <= full; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(const void *)(words + i));
        __m256i pc = avx2_popcount_bytes(v);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(pc, _mm256_setzero_si256()));
    }
    uint64_t total = avx2_hsum(acc);

    for (; i < full; ++i) {
        total += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        total += bnn_swar_popcount64(words[full] & mask);
    }
    return total;
}

__attribute__((target("avx2"))) static int avx2_dot(const uint64_t *a, const uint64_t *b,
                                                    size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    const __m256i ones = _mm256_set1_epi8((char)0xFF);
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 4 <= full; i += 4) {
        __m256i va = _mm256_loadu_si256((const __m256i *)(const void *)(a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *)(const void *)(b + i));
        __m256i eq = _mm256_andnot_si256(_mm256_xor_si256(va, vb), ones);
        __m256i pc = avx2_popcount_bytes(eq);
        acc = _mm256_add_epi64(acc, _mm256_sad_epu8(pc, _mm256_setzero_si256()));
    }
    uint64_t same = avx2_hsum(acc);

    for (; i < full; ++i) {
        same += bnn_swar_popcount64(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += bnn_swar_popcount64((~(a[full] ^ b[full])) & mask);
    }
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_avx2 = {
    "avx2",
    BNN_ISA_AVX2,
    256,
    avx2_popcount,
    avx2_dot,
    bnn_pack_signs_ref,
};

#else
/* 非 x86_64 平台：保持翻译单元非空，避免 -Wpedantic 空单元告警 */
typedef int bnn_unused_x86_64_t;
#endif /* __x86_64__ */
