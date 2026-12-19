/*
 * ternary.c — 三值（{-1,0,+1}）点积内核
 *
 * 双位平面 + popcount 恒等式：
 *   dot = popcount((ap&bp)|(an&bn)) − popcount((ap&bn)|(an&bp))
 *
 * 与二值内核的关系：二值只需 1 个 popcount（XNOR），三值需要 2 个（正负各一），
 * 但共享同一套半字节查表 / SWAR 技术。
 *
 * 路径：
 *   x64 + AVX2 → 256 位一次 4 词
 *   其余        → 64 位标量 SWAR（三架构均可用）
 */
#include "internal.h"
#include "bnn_ternary.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

/* ------------------------------------------------------------------ */
/* 打包与量化                                                          */
/* ------------------------------------------------------------------ */

void bnn_ternary_pack(const int8_t *v, size_t n, uint64_t *pos, uint64_t *neg)
{
    const size_t words = bnn_words(n);
    memset(pos, 0, words * sizeof(uint64_t));
    memset(neg, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        if (v[i] > 0) {
            pos[i >> 6] |= 1ull << (i & 63u);
        } else if (v[i] < 0) {
            neg[i >> 6] |= 1ull << (i & 63u);
        }
    }
}

float bnn_ternary_quantize(const float *w, size_t n, int8_t *q)
{
    if (w == NULL || q == NULL || n == 0) {
        return 1.0f;
    }
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum += (double)(w[i] < 0.0f ? -w[i] : w[i]);
    }
    float scale = (float)(sum / (double)n);
    if (!(scale > 0.0f)) {
        for (size_t i = 0; i < n; ++i) {
            q[i] = 0;
        }
        return 1.0f;
    }
    const float inv = 1.0f / scale;
    for (size_t i = 0; i < n; ++i) {
        float t = w[i] * inv;
        /* round-half-away-from-zero，与 BitNet 参考实现一致 */
        int r = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
        if (r > 1) {
            r = 1;
        } else if (r < -1) {
            r = -1;
        }
        q[i] = (int8_t)r;
    }
    return scale;
}

/* ------------------------------------------------------------------ */
/* 标量点积                                                            */
/* ------------------------------------------------------------------ */

static inline uint64_t popc(uint64_t x) { return bnn_swar_popcount64(x); }

static int32_t ternary_dot_scalar(const uint64_t *ap, const uint64_t *an,
                                  const uint64_t *bp, const uint64_t *bn, size_t nbits)
{
    const size_t full = nbits >> 6;
    const size_t rem = nbits & 63u;
    int32_t acc = 0;

    for (size_t i = 0; i < full; ++i) {
        const uint64_t p = (ap[i] & bp[i]) | (an[i] & bn[i]);
        const uint64_t q = (ap[i] & bn[i]) | (an[i] & bp[i]);
        acc += (int32_t)popc(p) - (int32_t)popc(q);
    }
    if (rem != 0) {
        const uint64_t m = (1ull << rem) - 1ull;
        const uint64_t p = ((ap[full] & bp[full]) | (an[full] & bn[full])) & m;
        const uint64_t q = ((ap[full] & bn[full]) | (an[full] & bp[full])) & m;
        acc += (int32_t)popc(p) - (int32_t)popc(q);
    }
    return acc;
}

/* ------------------------------------------------------------------ */
/* AVX2 点积（半字节查表 popcount）                                     */
/* ------------------------------------------------------------------ */

#if defined(__x86_64__) || defined(_M_X64)

__attribute__((target("avx2"))) static inline __m256i nibble_popcnt(__m256i v)
{
    const __m256i lut = _mm256_broadcastsi128_si256(
        _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
    const __m256i low = _mm256_set1_epi8(0x0F);
    __m256i lo = _mm256_and_si256(v, low);
    __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), low);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, lo), _mm256_shuffle_epi8(lut, hi));
}

__attribute__((target("avx2"))) static inline uint64_t hsum256(__m256i acc)
{
    __m128i s = _mm_add_epi64(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_add_epi64(s, _mm_unpackhi_epi64(s, s));
    return (uint64_t)_mm_cvtsi128_si64(s);
}

__attribute__((target("avx2"))) static int32_t ternary_dot_avx2(const uint64_t *ap,
                                                               const uint64_t *an,
                                                               const uint64_t *bp,
                                                               const uint64_t *bn, size_t nbits)
{
    const size_t full = nbits >> 6;
    const size_t rem = nbits & 63u;
    __m256i accp = _mm256_setzero_si256();
    __m256i accn = _mm256_setzero_si256();
    size_t i = 0;

    for (; i + 4 <= full; i += 4) {
        const __m256i AP = _mm256_loadu_si256((const __m256i *)(const void *)(ap + i));
        const __m256i AN = _mm256_loadu_si256((const __m256i *)(const void *)(an + i));
        const __m256i BP = _mm256_loadu_si256((const __m256i *)(const void *)(bp + i));
        const __m256i BN = _mm256_loadu_si256((const __m256i *)(const void *)(bn + i));

        const __m256i P = _mm256_or_si256(_mm256_and_si256(AP, BP), _mm256_and_si256(AN, BN));
        const __m256i N = _mm256_or_si256(_mm256_and_si256(AP, BN), _mm256_and_si256(AN, BP));

        accp = _mm256_add_epi64(accp, _mm256_sad_epu8(nibble_popcnt(P), _mm256_setzero_si256()));
        accn = _mm256_add_epi64(accn, _mm256_sad_epu8(nibble_popcnt(N), _mm256_setzero_si256()));
    }

    int32_t acc = (int32_t)hsum256(accp) - (int32_t)hsum256(accn);
    if (i < full) {
        acc += ternary_dot_scalar(ap + i, an + i, bp + i, bn + i, (full - i) * 64);
    }
    if (rem != 0) {
        acc += ternary_dot_scalar(ap + full, an + full, bp + full, bn + full, rem);
    }
    return acc;
}

static int avx2_usable(void)
{
    static int cached = -1;
    if (cached < 0) {
#if defined(__GNUC__) || defined(__clang__)
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
        cached = 0;
#endif
    }
    return cached;
}

#endif /* __x86_64__ */

const char *bnn_ternary_isa(void)
{
#if defined(__x86_64__) || defined(_M_X64)
    return avx2_usable() ? "avx2" : "scalar";
#else
    return "scalar";
#endif
}

/* ------------------------------------------------------------------ */
/* 对外入口                                                            */
/* ------------------------------------------------------------------ */

int32_t bnn_ternary_dot(const uint64_t *ap, const uint64_t *an,
                        const uint64_t *bp, const uint64_t *bn, size_t nbits)
{
    if (ap == NULL || an == NULL || bp == NULL || bn == NULL || nbits == 0) {
        return 0;
    }
#if defined(__x86_64__) || defined(_M_X64)
    if (avx2_usable()) {
        return ternary_dot_avx2(ap, an, bp, bn, nbits);
    }
#endif
    return ternary_dot_scalar(ap, an, bp, bn, nbits);
}

void bnn_ternary_gemm(const uint64_t *xp, const uint64_t *xn,
                      const uint64_t *wp, const uint64_t *wn,
                      int32_t *out, size_t nbits, size_t out_dim)
{
    if (xp == NULL || xn == NULL || wp == NULL || wn == NULL || out == NULL) {
        return;
    }
    const size_t wper = bnn_words(nbits);
    /* 权重按行存两块平面：[out][wper] 的 pos 与 neg 各自连续 */
    for (size_t o = 0; o < out_dim; ++o) {
        out[o] = bnn_ternary_dot(xp, xn, wp + o * wper, wn + o * wper, nbits);
    }
}
