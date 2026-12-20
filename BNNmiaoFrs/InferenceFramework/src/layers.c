/*
 * layers.c — BNN 层算子（纯 CPU，C + 位运算）
 *
 * 位布局
 *   LINEAR           : 第 i 位对应线性下标 i，词下标 i/64                 （DENSE）
 *   CHANNEL_GROUPED  : 词下标 (h*W + w)*CG + cg，位 j → 通道 cg*64 + j    （CONV/POOL/FLATTEN）
 *
 * 数值语义
 *   acc = Σ dot(...) + bias，dot 为 XNOR+popcount 的 ±1 内积；
 *   sign_out = 1 时按 acc >= 0 → +1 重新打包，否则保留 int32（供还原 logits）。
 */
#include <stdarg.h>
#include <stdio.h>

#include "internal.h"

void bnn_set_err(char *err, size_t errlen, const char *fmt, ...)
{
    if (err == NULL || errlen == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    (void)vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------ */
/* 打包辅助                                                            */
/* ------------------------------------------------------------------ */

void bnn_pack_i32_linear(const int32_t *in, size_t n, uint64_t *out)
{
    const size_t words = bnn_words(n);
    memset(out, 0, words * sizeof(uint64_t));
    for (size_t i = 0; i < n; ++i) {
        if (in[i] >= 0) {
            out[i >> 6] |= 1ull << (i & 63u);
        }
    }
}

void bnn_pack_i32_chw(const int32_t *in, int32_t c, int32_t h, int32_t w, uint64_t *out)
{
    const int32_t cg = (c + 63) / 64;
    const size_t words = (size_t)h * (size_t)w * (size_t)cg;
    memset(out, 0, words * sizeof(uint64_t));

    for (int32_t ch = 0; ch < h; ++ch) {
        for (int32_t cw = 0; cw < w; ++cw) {
            const size_t spatial = (size_t)ch * (size_t)w + (size_t)cw;
            for (int32_t c0 = 0; c0 < c; ++c0) {
                const int32_t v = in[((size_t)c0 * (size_t)h + (size_t)ch) * (size_t)w + (size_t)cw];
                if (v >= 0) {
                    out[spatial * (size_t)cg + (size_t)(c0 >> 6)] |= 1ull << (c0 & 63);
                }
            }
        }
    }
}

void bnn_pack_signs_chw(const int8_t *signs, int32_t c, int32_t h, int32_t w, uint64_t *out)
{
    const int32_t cg = (c + 63) / 64;
    const size_t words = (size_t)h * (size_t)w * (size_t)cg;
    memset(out, 0, words * sizeof(uint64_t));

    for (int32_t ch = 0; ch < h; ++ch) {
        for (int32_t cw = 0; cw < w; ++cw) {
            const size_t spatial = (size_t)ch * (size_t)w + (size_t)cw;
            for (int32_t c0 = 0; c0 < c; ++c0) {
                if (signs[((size_t)c0 * (size_t)h + (size_t)ch) * (size_t)w + (size_t)cw] > 0) {
                    out[spatial * (size_t)cg + (size_t)(c0 >> 6)] |= 1ull << (c0 & 63);
                }
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* 全连接                                                              */
/* ------------------------------------------------------------------ */

void bnn_dense_bin(const uint64_t *input, const uint64_t *weights,
                   const int32_t *bias, int32_t bias_len,
                   int32_t in_bits, int32_t out_dim, int32_t *out)
{
    bnn_bits_init();
    const size_t wper = bnn_words((size_t)in_bits);

    for (int32_t o = 0; o < out_dim; ++o) {
        int acc = g_bnn_bits.dot(input, weights + (size_t)o * wper, (size_t)in_bits);
        if (bias != NULL && o < bias_len) {
            acc += bias[o];
        }
        out[o] = acc;
    }
}

/* ------------------------------------------------------------------ */
/* 二值卷积                                                            */
/* ------------------------------------------------------------------ */

void bnn_conv2d_bin(const uint64_t *input, int32_t in_c, int32_t in_h, int32_t in_w,
                    const uint64_t *weights, const int32_t *bias, int32_t bias_len,
                    int32_t out_c, int32_t kh, int32_t kw,
                    int32_t sh, int32_t sw, int32_t pad,
                    const uint64_t *zero_words, int32_t *out)
{
    bnn_bits_init();
    const int32_t cg = (in_c + 63) / 64;
    const int32_t oh = (in_h + 2 * pad - kh) / sh + 1;
    const int32_t ow = (in_w + 2 * pad - kw) / sw + 1;
    const size_t bits = (size_t)cg * 64u;
    /* 尾部位（in_c 之后）在输入与权重中恒为 0，每次点积会多计 +1，需按核面积扣除 */
    const int phantom = (int)(bits - (size_t)in_c);
    const int correction = phantom * kh * kw;

    for (int32_t oc = 0; oc < out_c; ++oc) {
        const int32_t b = (bias != NULL && oc < bias_len) ? bias[oc] : 0;
        const uint64_t *wbase =
            weights + (size_t)oc * (size_t)kh * (size_t)kw * (size_t)cg;

        for (int32_t oy = 0; oy < oh; ++oy) {
            for (int32_t ox = 0; ox < ow; ++ox) {
                int acc = b - correction;
                for (int32_t ky = 0; ky < kh; ++ky) {
                    const int32_t iy = oy * sh - pad + ky;
                    const int row_ok = (iy >= 0 && iy < in_h);
                    for (int32_t kx = 0; kx < kw; ++kx) {
                        const int32_t ix = ox * sw - pad + kx;
                        const int ok = row_ok && (ix >= 0 && ix < in_w);
                        const uint64_t *wp = wbase + ((size_t)ky * (size_t)kw + (size_t)kx) * (size_t)cg;
                        /* 越界位置按 -1 处理（BNN 中零填充等价于全 0 位） */
                        const uint64_t *ip =
                            ok ? input + ((size_t)iy * (size_t)in_w + (size_t)ix) * (size_t)cg
                               : zero_words;
                        acc += g_bnn_bits.dot(ip, wp, bits);
                    }
                }
                out[((size_t)oc * (size_t)oh + (size_t)oy) * (size_t)ow + (size_t)ox] = acc;
            }
        }
    }
}

/* ------------------------------------------------------------------ */
/* 最大池化（±1 域：OR 等价于取大）                                     */
/* ------------------------------------------------------------------ */

void bnn_maxpool_bin(const uint64_t *input, int32_t c, int32_t in_h, int32_t in_w,
                     int32_t k, int32_t s, int32_t *out_h, int32_t *out_w, uint64_t *out)
{
    const int32_t cg = (c + 63) / 64;
    const int32_t oh = (in_h - k) / s + 1;
    const int32_t ow = (in_w - k) / s + 1;
    const size_t words = (size_t)oh * (size_t)ow * (size_t)cg;

    memset(out, 0, words * sizeof(uint64_t));

    for (int32_t oy = 0; oy < oh; ++oy) {
        for (int32_t ox = 0; ox < ow; ++ox) {
            uint64_t *dst = out + ((size_t)oy * (size_t)ow + (size_t)ox) * (size_t)cg;
            for (int32_t ky = 0; ky < k; ++ky) {
                for (int32_t kx = 0; kx < k; ++kx) {
                    const uint64_t *src =
                        input + (((size_t)(oy * s + ky) * (size_t)in_w) +
                                 (size_t)(ox * s + kx)) * (size_t)cg;
                    for (int32_t g = 0; g < cg; ++g) {
                        dst[g] |= src[g];
                    }
                }
            }
        }
    }
    if (out_h != NULL) {
        *out_h = oh;
    }
    if (out_w != NULL) {
        *out_w = ow;
    }
}

/* ------------------------------------------------------------------ */
/* 展平：通道分组布局 → 线性布局                                        */
/* ------------------------------------------------------------------ */

void bnn_flatten_bin(const uint64_t *input, int32_t c, int32_t h, int32_t w, uint64_t *out)
{
    const int32_t cg = (c + 63) / 64;
    const size_t total_bits = (size_t)c * (size_t)h * (size_t)w;
    memset(out, 0, bnn_words(total_bits) * sizeof(uint64_t));

    for (int32_t ch = 0; ch < h; ++ch) {
        for (int32_t cw = 0; cw < w; ++cw) {
            const size_t spatial = (size_t)ch * (size_t)w + (size_t)cw;
            for (int32_t g = 0; g < cg; ++g) {
                uint64_t word = input[spatial * (size_t)cg + (size_t)g];
                while (word != 0) {
#if defined(__GNUC__) || defined(__clang__)
                    const int j = __builtin_ctzll(word);
#else
                    int j = 0;
                    while (((word >> j) & 1ull) == 0) {
                        ++j;
                    }
#endif
                    const int32_t c0 = g * 64 + j;
                    if (c0 < c) {
                        /* 线性下标 = (c0 * H + ch) * W + cw */
                        const size_t idx = (size_t)c0 * (size_t)h * (size_t)w + spatial;
                        out[idx >> 6] |= 1ull << (idx & 63u);
                    }
                    word &= word - 1ull;
                }
            }
        }
    }
}
