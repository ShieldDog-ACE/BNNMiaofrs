/*
 * ops.c — BitNet Transformer 的小算子
 *   RMSNorm、RoPE（rotate-half，预计算表）、GQA 单 token 因果注意力、relu2。
 */
#include "llm_internal.h"

#include <math.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LLM_OPS_X86 1
#else
#define LLM_OPS_X86 0
#endif

#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static inline float hsum256_ps(__m256 v)
{
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    return _mm_cvtss_f32(lo);
}

__attribute__((target("avx2")))
static void rmsnorm_avx2(float *out, const float *x, const float *w, int n, float eps)
{
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(v, v));
    }
    float ss = hsum256_ps(acc);
    for (; i < n; ++i) {
        ss += x[i] * x[i];
    }
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(x + i);
        const __m256 wv = _mm256_loadu_ps(w + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(xv, vinv), wv));
    }
    for (; i < n; ++i) {
        out[i] = x[i] * inv * w[i];
    }
}

#endif /* LLM_OPS_X86 */

void llm_rmsnorm(float *out, const float *x, const float *w, int n, float eps)
{
#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2()) {
        rmsnorm_avx2(out, x, w, n, eps);
        return;
    }
#endif
    {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) {
            const double v = (double)x[i];
            ss += v * v;
        }
        const double mean = ss / (double)n;
        const float inv = (float)(1.0 / sqrt(mean + (double)eps));
        for (int i = 0; i < n; ++i) {
            out[i] = x[i] * inv * w[i];
        }
    }
}

void llm_rope_build(float *cos_tab, float *sin_tab, int half, int max_pos, float theta)
{
    for (int i = 0; i < half; ++i) {
        const double freq = 1.0 / pow((double)theta, (double)i / (double)half);
        for (int p = 0; p < max_pos; ++p) {
            const double ang = (double)p * freq;
            const size_t idx = (size_t)p * (size_t)half + (size_t)i;
            cos_tab[idx] = (float)cos(ang);
            sin_tab[idx] = (float)sin(ang);
        }
    }
}

void llm_rope_apply(float *v, int n_heads, int head_dim, int pos, const float *cos_tab,
                    const float *sin_tab)
{
    const int half = head_dim / 2;
    const float *ct = cos_tab + (size_t)pos * (size_t)half;
    const float *st = sin_tab + (size_t)pos * (size_t)half;
    for (int h = 0; h < n_heads; ++h) {
        float *p = v + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; ++i) {
            const float a = p[i];
            const float b = p[i + half];
            const float c = ct[i];
            const float s = st[i];
            p[i] = a * c - b * s;
            p[i + half] = b * c + a * s;
        }
    }
}

#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static void attention_avx2(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                           int pos, int t_start, int ctx, const float *k_cache,
                           const float *v_cache, float *scores)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int group = n_heads / n_kv;
    const size_t kv_stride = (size_t)ctx * (size_t)head_dim;
    const int n = pos - t_start + 1;
    for (int h = 0; h < n_heads; ++h) {
        const float *qh = q + (size_t)h * (size_t)head_dim;
        const int kv = h / group;
        const float *kc = k_cache + (size_t)kv * kv_stride;
        const float *vc = v_cache + (size_t)kv * kv_stride;

        float maxs = -1e30f;
        int slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const float *kt = kc + (size_t)slot * (size_t)head_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_loadu_ps(qh + d),
                                                     _mm256_loadu_ps(kt + d)));
                a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_loadu_ps(qh + d + 8),
                                                     _mm256_loadu_ps(kt + d + 8)));
            }
            float dot = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; d < head_dim; ++d) {
                dot += qh[d] * kt[d];
            }
            const float sc = dot * scale;
            scores[i] = sc;
            if (sc > maxs) {
                maxs = sc;
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float e = expf(scores[i] - maxs);
            scores[i] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        float *oh = out + (size_t)h * (size_t)head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const float p = scores[i] * inv;
            const __m256 vp = _mm256_set1_ps(p);
            const float *vt = vc + (size_t)slot * (size_t)head_dim;
            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m256 o0 = _mm256_loadu_ps(oh + d);
                __m256 o1 = _mm256_loadu_ps(oh + d + 8);
                o0 = _mm256_add_ps(o0, _mm256_mul_ps(vp, _mm256_loadu_ps(vt + d)));
                o1 = _mm256_add_ps(o1, _mm256_mul_ps(vp, _mm256_loadu_ps(vt + d + 8)));
                _mm256_storeu_ps(oh + d, o0);
                _mm256_storeu_ps(oh + d + 8, o1);
            }
            for (; d < head_dim; ++d) {
                oh[d] += p * vt[d];
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
    }
}

#endif /* LLM_OPS_X86 */

static void attention_scalar(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                             int pos, int t_start, int ctx, const float *k_cache,
                             const float *v_cache, float *scores)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int group = n_heads / n_kv;
    const size_t kv_stride = (size_t)ctx * (size_t)head_dim;
    const int n = pos - t_start + 1;
    for (int h = 0; h < n_heads; ++h) {
        const float *qh = q + (size_t)h * (size_t)head_dim;
        const int kv = h / group;
        const float *kc = k_cache + (size_t)kv * kv_stride;
        const float *vc = v_cache + (size_t)kv * kv_stride;

        float maxs = -1e30f;
        int slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const float *kt = kc + (size_t)slot * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += qh[d] * kt[d];
            }
            const float sc = dot * scale;
            scores[i] = sc;
            if (sc > maxs) {
                maxs = sc;
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float e = expf(scores[i] - maxs);
            scores[i] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        float *oh = out + (size_t)h * (size_t)head_dim;
        memset(oh, 0, (size_t)head_dim * sizeof(float));
        slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const float p = scores[i] * inv;
            const float *vt = vc + (size_t)slot * (size_t)head_dim;
            for (int d = 0; d < head_dim; ++d) {
                oh[d] += p * vt[d];
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
    }
}

void llm_attention(float *out, const float *q, int n_heads, int n_kv, int head_dim, int pos,
                   int t_start, int ctx, const float *k_cache, const float *v_cache,
                   float *scores)
{
#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2()) {
        attention_avx2(out, q, n_heads, n_kv, head_dim, pos, t_start, ctx, k_cache, v_cache,
                       scores);
        return;
    }
#endif
    attention_scalar(out, q, n_heads, n_kv, head_dim, pos, t_start, ctx, k_cache, v_cache,
                     scores);
}

void llm_relu2_mul(float *out, const float *gate, const float *up, int n)
{
    for (int i = 0; i < n; ++i) {
        const float g = gate[i] > 0.0f ? gate[i] : 0.0f;
        out[i] = g * g * up[i];
    }
}

/* ---------------------------------------------------------------- */
/* f16 KV cache 支持（P2-B）：f32↔f16 转换 + f16 注意力内核            */
/* ---------------------------------------------------------------- */

static inline float llm_half_to_f32_scalar(uint16_t h)
{
    const uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (man == 0) {
            out = sign;
        } else {
            /* 次正规数：规格化 */
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                exp--;
            }
            man &= 0x3FFu;
            out = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (man ? 0x400000u : 0u);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &out, sizeof f);
    return f;
}

static inline uint16_t llm_f32_to_half_scalar(float f)
{
    uint32_t x;
    memcpy(&x, &f, sizeof x);
    const uint16_t sign = (uint16_t)((x >> 16) & 0x8000u);
    const int32_t exp = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t man = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        uint32_t m = (man | 0x800000u) >> (14 - exp);
        const uint32_t remmask = (1u << (14 - exp)) - 1u;
        const uint32_t rem = (man | 0x800000u) & remmask;
        const uint32_t half = 1u << (13 - exp);
        if (rem > half || (rem == half && (m & 1u))) {
            m++;
        }
        return (uint16_t)(sign | m);
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u | (man ? 0x200u : 0u));
    }
    uint32_t m = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        m++;
        if (m == 0x400u) {
            m = 0;
            if (exp + 1 >= 31) {
                return (uint16_t)(sign | 0x7C00u);
            }
            return (uint16_t)(sign | ((uint16_t)(exp + 1) << 10));
        }
    }
    return (uint16_t)(sign | ((uint16_t)exp << 10) | (uint16_t)m);
}

#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))

static int llm_has_f16c(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("f16c") ? 1 : 0;
    }
    return cached;
}

static int llm_has_fma3(void)
{
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("fma") ? 1 : 0;
    }
    return cached;
}

__attribute__((target("avx2,f16c")))
static void kv_store_f16_avx2(uint16_t *dst, const float *src, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h = _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128((__m128i *)(void *)(dst + i), h);
    }
    for (; i < n; ++i) {
        dst[i] = llm_f32_to_half_scalar(src[i]);
    }
}

__attribute__((target("avx2,f16c,fma")))
static void attention_f16_avx2(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                               int h0, int h1, int pos, int t_start, int ctx,
                               const uint16_t *k_cache, const uint16_t *v_cache, float *scores)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int group = n_heads / n_kv;
    const size_t kv_stride = (size_t)ctx * (size_t)head_dim;
    const int n = pos - t_start + 1;
    for (int h = h0; h < h1; ++h) {
        const float *qh = q + (size_t)h * (size_t)head_dim;
        const int kv = h / group;
        const uint16_t *kc = k_cache + (size_t)kv * kv_stride;
        const uint16_t *vc = v_cache + (size_t)kv * kv_stride;

        float maxs = -1e30f;
        int slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const uint16_t *kt = kc + (size_t)slot * (size_t)head_dim;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                const __m256 k0 =
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(kt + d)));
                const __m256 k1 =
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(kt + d + 8)));
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d), k0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh + d + 8), k1, a1);
            }
            float dot = hsum256_ps(_mm256_add_ps(a0, a1));
            for (; d < head_dim; ++d) {
                dot += qh[d] * llm_half_to_f32_scalar(kt[d]);
            }
            const float sc = dot * scale;
            scores[i] = sc;
            if (sc > maxs) {
                maxs = sc;
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float e = expf(scores[i] - maxs);
            scores[i] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        float *oh = out + (size_t)h * (size_t)head_dim;
        int d = 0;
        for (; d + 16 <= head_dim; d += 16) {
            __m256 o0 = _mm256_setzero_ps();
            __m256 o1 = _mm256_setzero_ps();
            slot = t_start % ctx;
            for (int i = 0; i < n; ++i) {
                const __m256 vp = _mm256_set1_ps(scores[i] * inv);
                const uint16_t *vt = vc + (size_t)slot * (size_t)head_dim + d;
                const __m256 v0 =
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)vt));
                const __m256 v1 =
                    _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(const void *)(vt + 8)));
                o0 = _mm256_fmadd_ps(vp, v0, o0);
                o1 = _mm256_fmadd_ps(vp, v1, o1);
                if (++slot == ctx) {
                    slot = 0;
                }
            }
            _mm256_storeu_ps(oh + d, o0);
            _mm256_storeu_ps(oh + d + 8, o1);
        }
        for (; d < head_dim; ++d) {
            float acc = 0.0f;
            slot = t_start % ctx;
            for (int i = 0; i < n; ++i) {
                acc += (scores[i] * inv) *
                       llm_half_to_f32_scalar(vc[(size_t)slot * (size_t)head_dim + (size_t)d]);
                if (++slot == ctx) {
                    slot = 0;
                }
            }
            oh[d] = acc;
        }
    }
}

#endif /* LLM_OPS_X86 */

static void attention_f16_scalar(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                                 int h0, int h1, int pos, int t_start, int ctx,
                                 const uint16_t *k_cache, const uint16_t *v_cache, float *scores)
{
    const float scale = 1.0f / sqrtf((float)head_dim);
    const int group = n_heads / n_kv;
    const size_t kv_stride = (size_t)ctx * (size_t)head_dim;
    const int n = pos - t_start + 1;
    for (int h = h0; h < h1; ++h) {
        const float *qh = q + (size_t)h * (size_t)head_dim;
        const int kv = h / group;
        const uint16_t *kc = k_cache + (size_t)kv * kv_stride;
        const uint16_t *vc = v_cache + (size_t)kv * kv_stride;
        float maxs = -1e30f;
        int slot = t_start % ctx;
        for (int i = 0; i < n; ++i) {
            const uint16_t *kt = kc + (size_t)slot * (size_t)head_dim;
            float dot = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                dot += qh[d] * llm_half_to_f32_scalar(kt[d]);
            }
            const float sc = dot * scale;
            scores[i] = sc;
            if (sc > maxs) {
                maxs = sc;
            }
            if (++slot == ctx) {
                slot = 0;
            }
        }
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            const float e = expf(scores[i] - maxs);
            scores[i] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        float *oh = out + (size_t)h * (size_t)head_dim;
        for (int d = 0; d < head_dim; ++d) {
            float acc = 0.0f;
            slot = t_start % ctx;
            for (int i = 0; i < n; ++i) {
                acc += (scores[i] * inv) *
                       llm_half_to_f32_scalar(vc[(size_t)slot * (size_t)head_dim + (size_t)d]);
                if (++slot == ctx) {
                    slot = 0;
                }
            }
            oh[d] = acc;
        }
    }
}

void llm_kv_store_f16(uint16_t *dst, const float *src, int n)
{
#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_f16c()) {
        kv_store_f16_avx2(dst, src, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        dst[i] = llm_f32_to_half_scalar(src[i]);
    }
}

void llm_attention_f16_slice(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                             int h0, int h1, int pos, int t_start, int ctx,
                             const uint16_t *k_cache, const uint16_t *v_cache, float *scores)
{
#if LLM_OPS_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2() && llm_has_f16c() && llm_has_fma3()) {
        attention_f16_avx2(out, q, n_heads, n_kv, head_dim, h0, h1, pos, t_start, ctx, k_cache,
                           v_cache, scores);
        return;
    }
#endif
    attention_f16_scalar(out, q, n_heads, n_kv, head_dim, h0, h1, pos, t_start, ctx, k_cache,
                         v_cache, scores);
}
