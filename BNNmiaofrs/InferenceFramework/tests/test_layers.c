/*
 * test_layers.c — 层算子与图执行为测试
 *
 * 对照参考：全部用「±1 数组 + 三重循环」的最朴素实现，与位运算实现逐步比对。
 * 覆盖：dense、conv2d（含 in_c 非 64 倍数、padding）、maxpool、flatten、图串联。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "internal.h"
#include "tinytest.h"

static uint64_t g_seed = 0x9E3779B97F4A7C15ull;
static uint64_t next_rand(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed ^ (g_seed >> 31);
}

static int8_t rand_sign(void) { return (next_rand() & 1ull) ? 1 : -1; }

static int get_bit(const uint64_t *w, size_t i) { return (int)((w[i >> 6] >> (i & 63u)) & 1ll); }

/* ---- 朴素参考：通道分组布局打包 ---- */
static void ref_pack_chw(const int8_t *s, int32_t c, int32_t h, int32_t w, uint64_t *out)
{
    const int32_t cg = (c + 63) / 64;
    memset(out, 0, (size_t)h * w * cg * sizeof(uint64_t));
    for (int32_t ch = 0; ch < h; ++ch) {
        for (int32_t cw = 0; cw < w; ++cw) {
            for (int32_t c0 = 0; c0 < c; ++c0) {
                if (s[((size_t)c0 * h + ch) * w + cw] > 0) {
                    out[((size_t)ch * w + cw) * cg + (c0 >> 6)] |= 1ull << (c0 & 63);
                }
            }
        }
    }
}

/* ---- 朴素卷积（零填充等价 -1） ---- */
static int32_t ref_conv_at(const int8_t *in, int32_t c, int32_t h, int32_t w,
                           const int8_t *ker, int32_t kh, int32_t kw, int32_t sh, int32_t sw,
                           int32_t pad, int32_t oc, int32_t oy, int32_t ox)
{
    int32_t acc = 0;
    for (int32_t ky = 0; ky < kh; ++ky) {
        for (int32_t kx = 0; kx < kw; ++kx) {
            const int32_t iy = oy * sh - pad + ky;
            const int32_t ix = ox * sw - pad + kx;
            for (int32_t c0 = 0; c0 < c; ++c0) {
                const int32_t iv =
                    (iy >= 0 && iy < h && ix >= 0 && ix < w) ? in[((size_t)c0 * h + iy) * w + ix] : -1;
                const int32_t kv = ker[((((size_t)oc * kh + ky) * kw + kx) * c) + c0];
                acc += iv * kv;
            }
        }
    }
    return acc;
}

/* ---- 1. dense ---- */
static void test_dense(void)
{
    enum { IN = 200, OUT = 7 };
    int8_t in[IN];
    uint64_t packed_in[4] = {0};
    uint64_t w[(OUT * 4)];
    int32_t bias[OUT];
    int32_t out[OUT];
    int8_t signs[IN];

    for (int i = 0; i < IN; ++i) {
        signs[i] = rand_sign();
        if (signs[i] > 0) {
            packed_in[i >> 6] |= 1ull << (i & 63);
        }
    }
    memset(w, 0, sizeof(w));
    for (int o = 0; o < OUT; ++o) {
        for (int i = 0; i < IN; ++i) {
            if (rand_sign() > 0) {
                w[(size_t)o * 4 + (size_t)(i >> 6)] |= 1ull << (i & 63);
            }
        }
        bias[o] = (int32_t)(next_rand() % 11) - 5;
    }

    bnn_dense_bin(packed_in, w, bias, OUT, IN, OUT, out);

    for (int o = 0; o < OUT; ++o) {
        int32_t expect = bias[o];
        for (int i = 0; i < IN; ++i) {
            const int wsign = get_bit(w + (size_t)o * 4, (size_t)i) ? 1 : -1;
            expect += signs[i] * wsign;
        }
        CHECK_EQ_I(out[o], expect);
    }
    (void)in;
}

/* ---- 2. conv2d（含 in_c=8 与 in_c=70） ---- */
static void conv_case(int32_t c, int32_t h, int32_t w, int32_t oc, int32_t kh, int32_t kw,
                      int32_t pad, int32_t stride)
{
    const int32_t oh = (h + 2 * pad - kh) / stride + 1;
    const int32_t ow = (w + 2 * pad - kw) / stride + 1;
    const int32_t cg = (c + 63) / 64;

    int8_t *in = (int8_t *)malloc((size_t)c * h * w);
    int8_t *ker = (int8_t *)malloc((size_t)oc * kh * kw * c);
    uint64_t *pin = (uint64_t *)calloc((size_t)h * w * cg, sizeof(uint64_t));
    uint64_t *pw = (uint64_t *)calloc((size_t)oc * kh * kw * cg, sizeof(uint64_t));
    int32_t *out = (int32_t *)calloc((size_t)oc * oh * ow, sizeof(int32_t));
    uint64_t *zeros = (uint64_t *)calloc((size_t)cg, sizeof(uint64_t));

    CHECK(in && ker && pin && pw && out && zeros);
    if (!(in && ker && pin && pw && out && zeros)) {
        free(in);
        free(ker);
        free(pin);
        free(pw);
        free(out);
        free(zeros);
        return;
    }

    for (int32_t i = 0; i < c * h * w; ++i) {
        in[i] = rand_sign();
    }
    for (size_t i = 0; i < (size_t)oc * kh * kw * c; ++i) {
        ker[i] = rand_sign();
    }
    ref_pack_chw(in, c, h, w, pin);
    for (int32_t o = 0; o < oc; ++o) {
        for (int32_t ky = 0; ky < kh; ++ky) {
            for (int32_t kx = 0; kx < kw; ++kx) {
                for (int32_t c0 = 0; c0 < c; ++c0) {
                    if (ker[((((size_t)o * kh + ky) * kw + kx) * c) + c0] > 0) {
                        pw[((((size_t)o * kh + ky) * kw + kx) * cg) + (c0 >> 6)] |= 1ull << (c0 & 63);
                    }
                }
            }
        }
    }

    bnn_conv2d_bin(pin, c, h, w, pw, NULL, 0, oc, kh, kw, stride, stride, pad, zeros, out);

    for (int32_t o = 0; o < oc; ++o) {
        for (int32_t oy = 0; oy < oh; ++oy) {
            for (int32_t ox = 0; ox < ow; ++ox) {
                const int32_t expect =
                    ref_conv_at(in, c, h, w, ker, kh, kw, stride, stride, pad, o, oy, ox);
                CHECK_EQ_I(out[((size_t)o * oh + oy) * ow + ox], expect);
            }
        }
    }

    free(in);
    free(ker);
    free(pin);
    free(pw);
    free(out);
    free(zeros);
}

/* ---- 3. maxpool ---- */
static void test_maxpool(void)
{
    enum { C = 8, H = 6, W = 6, K = 2, S = 2 };
    int8_t in[C * H * W];
    int8_t expect[C * H * W];
    uint64_t pin[H * W];
    uint64_t pout[(H / S) * (W / S)];
    int32_t oh = 0, ow = 0;

    for (int i = 0; i < C * H * W; ++i) {
        in[i] = rand_sign();
    }
    ref_pack_chw(in, C, H, W, pin);
    bnn_maxpool_bin(pin, C, H, W, K, S, &oh, &ow, pout);

    CHECK_EQ_I(oh, H / S);
    CHECK_EQ_I(ow, W / S);

    /* 参考：窗口内任一 +1 则 +1 */
    for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
            for (int c0 = 0; c0 < C; ++c0) {
                int any = 0;
                for (int ky = 0; ky < K; ++ky) {
                    for (int kx = 0; kx < K; ++kx) {
                        if (in[((size_t)c0 * H + oy * S + ky) * W + ox * S + kx] > 0) {
                            any = 1;
                        }
                    }
                }
                const int got = get_bit(pout, ((size_t)oy * ow + ox) * 64 + (size_t)c0);
                CHECK_EQ_I(got, any);
            }
        }
    }
    (void)expect;
}

/* ---- 4. flatten ---- */
static void test_flatten(void)
{
    enum { C = 8, H = 3, W = 4 };
    int8_t in[C * H * W];
    uint64_t pin[H * W];
    uint64_t flat[2]; /* 8*3*4 = 96 bit -> 2 words */
    int8_t linear[C * H * W];

    for (int i = 0; i < C * H * W; ++i) {
        in[i] = rand_sign();
    }
    ref_pack_chw(in, C, H, W, pin);
    bnn_flatten_bin(pin, C, H, W, flat);

    for (int c0 = 0; c0 < C; ++c0) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                linear[((size_t)c0 * H + h) * W + w] = in[((size_t)c0 * H + h) * W + w];
            }
        }
    }
    for (int i = 0; i < C * H * W; ++i) {
        CHECK_EQ_I(get_bit(flat, (size_t)i), linear[i] > 0 ? 1 : 0);
    }
}

/* ---- 5. 图：dense 单层（与 Rust 侧 selftest 同参数） ---- */
static void test_graph_dense(void)
{
    char err[256] = {0};
    uint64_t w0 = 0, w1 = 0;
    const int8_t signs[4] = {1, -1, 1, -1};
    float out[2] = {0, 0};

    /* 权重全 +1：4 位都置 1 */
    for (int i = 0; i < 4; ++i) {
        w0 |= 1ull << i;
        w1 |= 1ull << i;
    }
    const uint64_t weights[2] = {w0, w1};
    const int32_t bias[2] = {0, 0};

    bnn_shape in_shape = {4, 1, 1};
    bnn_graph *g = bnn_graph_new(in_shape, err, sizeof(err));
    CHECK(g != NULL);
    if (g == NULL) {
        return;
    }
    CHECK_EQ_I(bnn_graph_add_dense(g, "fc", 4, 2, weights, 2, bias, 2, 0.5f, 0, err,
                                   sizeof(err)),
               BNN_OK);
    CHECK_EQ_I(bnn_graph_output_dim(g), 2);

    CHECK_EQ_I(bnn_graph_run(g, signs, 4, out, 2, err, sizeof(err)), BNN_OK);
    /* 输入 [+1,-1,+1,-1] 与全 +1 权重点积 = 0 → logits 0 */
    CHECK_NEAR(out[0], 0.0);
    CHECK_NEAR(out[1], 0.0);

    const int8_t all_pos[4] = {1, 1, 1, 1};
    CHECK_EQ_I(bnn_graph_run(g, all_pos, 4, out, 2, err, sizeof(err)), BNN_OK);
    CHECK_NEAR(out[0], 2.0); /* dot=4, scale=0.5 */
    CHECK_NEAR(out[1], 2.0);

    const int8_t all_neg[4] = {-1, -1, -1, -1};
    CHECK_EQ_I(bnn_graph_run(g, all_neg, 4, out, 2, err, sizeof(err)), BNN_OK);
    CHECK_NEAR(out[0], -2.0);

    bnn_graph_free(g);
}

/* ---- 6. 图：conv → flatten → dense 全链路 ---- */
static void test_graph_conv_chain(void)
{
    enum { C = 4, H = 5, W = 5, OC = 8, KH = 3, KW = 3, OUT = 2 };
    const int32_t oh = H, ow = W; /* pad=1, stride=1 */

    char err[256] = {0};
    int8_t in[C * H * W];
    int8_t ker[OC * KH * KW * C];
    uint64_t pin[H * W];
    uint64_t pw[OC * KH * KW];

    for (int i = 0; i < C * H * W; ++i) {
        in[i] = rand_sign();
    }
    for (size_t i = 0; i < sizeof(ker); ++i) {
        ker[i] = rand_sign();
    }
    ref_pack_chw(in, C, H, W, pin);
    memset(pw, 0, sizeof(pw));
    for (int oc = 0; oc < OC; ++oc) {
        for (int ky = 0; ky < KH; ++ky) {
            for (int kx = 0; kx < KW; ++kx) {
                uint64_t word = 0;
                for (int c0 = 0; c0 < C; ++c0) {
                    if (ker[(((size_t)oc * KH + ky) * KW + kx) * C + c0] > 0) {
                        word |= 1ull << c0;
                    }
                }
                pw[((size_t)oc * KH + ky) * KW + kx] = word;
            }
        }
    }

    bnn_shape in_shape = {C, H, W};
    bnn_graph *g = bnn_graph_new(in_shape, err, sizeof(err));
    CHECK(g != NULL);
    if (g == NULL) {
        return;
    }
    CHECK_EQ_I(bnn_graph_add_conv2d(g, "conv1", C, H, W, OC, KH, KW, 1, 1, 1, pw, OC * KH * KW,
                                   NULL, 0, 1.0f, 1, err, sizeof(err)),
               BNN_OK);
    CHECK_EQ_I(bnn_graph_add_flatten(g, "flatten", err, sizeof(err)), BNN_OK);

    /* dense：OC*oh*ow 输入，全 +1 权重，scale 0.5 */
    const int32_t in_bits = OC * oh * ow;
    const size_t wper = bnn_words((size_t)in_bits);
    uint64_t *dw = (uint64_t *)malloc((size_t)OUT * wper * sizeof(uint64_t));
    CHECK(dw != NULL);
    if (dw == NULL) {
        bnn_graph_free(g);
        return;
    }
    for (size_t i = 0; i < (size_t)OUT * wper; ++i) {
        dw[i] = ~0ull;
    }
    /* 尾部位清零，避免超出 in_bits 的位参与点积 */
    const size_t rem = (size_t)in_bits & 63u;
    if (rem != 0) {
        for (int o = 0; o < OUT; ++o) {
            dw[(size_t)o * wper + (wper - 1)] &= (1ull << rem) - 1ull;
        }
    }
    const int32_t dbias[OUT] = {0, 0};
    CHECK_EQ_I(
        bnn_graph_add_dense(g, "fc", in_bits, OUT, dw, (size_t)OUT * wper, dbias, OUT, 0.5f, 0,
                            err, sizeof(err)),
        BNN_OK);

    float out[OUT] = {0, 0};
    CHECK_EQ_I(bnn_graph_run(g, in, (size_t)C * H * W, out, OUT, err, sizeof(err)), BNN_OK);

    /* 参考：朴素卷积取符号 → 求和 */
    int expect_sum = 0;
    for (int oc = 0; oc < OC; ++oc) {
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                const int32_t acc = ref_conv_at(in, C, H, W, ker, KH, KW, 1, 1, 1, oc, y, x);
                expect_sum += (acc >= 0) ? 1 : -1;
            }
        }
    }
    CHECK_NEAR(out[0], 0.5 * expect_sum);
    CHECK_NEAR(out[1], 0.5 * expect_sum);

    free(dw);
    bnn_graph_free(g);
}

int main(void)
{
    printf("[test_layers]\n");
    test_dense();
    conv_case(8, 5, 5, 3, 3, 3, 1, 1);
    conv_case(8, 5, 5, 2, 3, 3, 0, 1);
    conv_case(70, 4, 4, 2, 3, 3, 1, 1); /* in_c 非 64 倍数：幻影位校正 */
    conv_case(128, 4, 4, 2, 1, 1, 0, 1);
    test_maxpool();
    test_flatten();
    test_graph_dense();
    test_graph_conv_chain();
    TT_REPORT("test_layers");
}
