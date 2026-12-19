/*
 * test_ternary.c — 三值（BitNet b1.58）内核测试
 *
 * 覆盖：打包、已知点积、随机点积 vs 三重循环朴素实现（跨字/尾位）、
 *       BitNet 量化规则与重构误差、GEMM 行主序语义。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_ternary.h"
#include "internal.h"
#include "tinytest.h"

static uint64_t g_seed = 0x0123456789ABCDEFull;
static uint64_t next_rand(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed ^ (g_seed >> 33);
}

/* 随机三值：0 / +1 / -1 各约 1/3 */
static int8_t rand_ternary(void)
{
    const uint64_t r = next_rand() % 3;
    return r == 0 ? 1 : (r == 1 ? -1 : 0);
}

static int32_t naive_dot(const int8_t *a, const int8_t *b, size_t n)
{
    int32_t acc = 0;
    for (size_t i = 0; i < n; ++i) {
        acc += (int32_t)a[i] * (int32_t)b[i];
    }
    return acc;
}

static int bit_at(const uint64_t *w, size_t i) { return (int)((w[i >> 6] >> (i & 63u)) & 1ull); }

/* ---- 1. 打包 ---- */
static void test_pack(void)
{
    const int8_t v[5] = {1, -1, 0, 1, -1};
    uint64_t pos[1] = {0}, neg[1] = {0};
    bnn_ternary_pack(v, 5, pos, neg);

    CHECK_EQ_I(bit_at(pos, 0), 1); /* +1 */
    CHECK_EQ_I(bit_at(neg, 0), 0);
    CHECK_EQ_I(bit_at(pos, 1), 0); /* -1 */
    CHECK_EQ_I(bit_at(neg, 1), 1);
    CHECK_EQ_I(bit_at(pos, 2), 0); /* 0 */
    CHECK_EQ_I(bit_at(neg, 2), 0);
    CHECK_EQ_I(bit_at(pos, 3), 1);
    CHECK_EQ_I(bit_at(neg, 4), 1);

    /* 0 与 +1 不能同时置位 */
    CHECK_EQ_I((int)(pos[0] & neg[0]), 0);
}

/* ---- 2. 已知点积 ---- */
static void test_dot_known(void)
{
    const int8_t a[3] = {1, 0, -1};
    const int8_t b[3] = {-1, 1, 1};
    uint64_t ap[1], an[1], bp[1], bn[1];

    bnn_ternary_pack(a, 3, ap, an);
    bnn_ternary_pack(b, 3, bp, bn);
    /* (-1) + 0 + (-1) = -2 */
    CHECK_EQ_I(bnn_ternary_dot(ap, an, bp, bn, 3), -2);

    bnn_ternary_pack(a, 3, bp, bn);
    /* 自点积 = 1 + 0 + 1 = 2（0 权重不贡献） */
    CHECK_EQ_I(bnn_ternary_dot(ap, an, bp, bn, 3), 2);

    /* 1 位边界 */
    const int8_t one[1] = {-1};
    const int8_t one_pos[1] = {1};
    bnn_ternary_pack(one, 1, ap, an);
    bnn_ternary_pack(one_pos, 1, bp, bn);
    CHECK_EQ_I(bnn_ternary_dot(ap, an, bp, bn, 1), -1);
}

/* ---- 3. 随机点积 vs 朴素实现 ---- */
static void test_dot_random(void)
{
    static const size_t cases[] = {1, 7, 63, 64, 65, 130, 1000, 4096};
    const size_t maxn = 4096;
    const size_t maxw = bnn_words(maxn);

    int8_t *a = (int8_t *)malloc(maxn);
    int8_t *b = (int8_t *)malloc(maxn);
    uint64_t *ap = (uint64_t *)calloc(maxw, 8), *an = (uint64_t *)calloc(maxw, 8);
    uint64_t *bp = (uint64_t *)calloc(maxw, 8), *bn = (uint64_t *)calloc(maxw, 8);
    CHECK(a && b && ap && an && bp && bn);
    if (!(a && b && ap && an && bp && bn)) {
        free(a);
        free(b);
        free(ap);
        free(an);
        free(bp);
        free(bn);
        return;
    }

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const size_t n = cases[c];
        for (size_t i = 0; i < n; ++i) {
            a[i] = rand_ternary();
            b[i] = rand_ternary();
        }
        bnn_ternary_pack(a, n, ap, an);
        bnn_ternary_pack(b, n, bp, bn);
        CHECK_EQ_I(bnn_ternary_dot(ap, an, bp, bn, n), naive_dot(a, b, n));
    }

    free(a);
    free(b);
    free(ap);
    free(an);
    free(bp);
    free(bn);
}

/* ---- 4. BitNet 量化 ---- */
static void test_quantize(void)
{
    const float w[8] = {0.90f, -0.10f, 0.35f, -0.62f, 0.05f, 0.48f, -0.02f, 0.23f};
    int8_t q[8];
    const float scale = bnn_ternary_quantize(w, 8, q);

    double mean_abs = 0.0;
    for (int i = 0; i < 8; ++i) {
        mean_abs += fabs((double)w[i]);
    }
    mean_abs /= 8.0;
    CHECK_NEAR(scale, mean_abs);

    for (int i = 0; i < 8; ++i) {
        CHECK(q[i] >= -1 && q[i] <= 1);
        /* 独立复算 BitNet 规则：clamp(round(w/scale), -1, 1) */
        const float t = w[i] / scale;
        int expect = (int)(t >= 0.0f ? (t + 0.5f) : (t - 0.5f));
        expect = expect > 1 ? 1 : (expect < -1 ? -1 : expect);
        CHECK_EQ_I(q[i], expect);
        /* 未被裁剪（|w| <= 1.5*scale）时，重构误差不超过半个量化步长 */
        if (fabs((double)w[i]) <= 1.5 * (double)scale) {
            CHECK(fabs((double)w[i] - (double)q[i] * scale) <= 0.5 * scale + 1e-6);
        }
    }
    /* 已量化权重（±scale 与 0）应原样通过 */
    const float t[3] = {2.0f, -2.0f, 0.0f};
    int8_t tq[3];
    const float ts = bnn_ternary_quantize(t, 3, tq);
    CHECK_NEAR(ts, 4.0f / 3.0f);
    CHECK_EQ_I(tq[0], 1);
    CHECK_EQ_I(tq[1], -1);
    CHECK_EQ_I(tq[2], 0);

    /* 全零返回 scale=1、q 全 0 */
    const float z[4] = {0, 0, 0, 0};
    int8_t zq[4] = {9, 9, 9, 9};
    CHECK_NEAR(bnn_ternary_quantize(z, 4, zq), 1.0);
    for (int i = 0; i < 4; ++i) {
        CHECK_EQ_I(zq[i], 0);
    }
}

/* ---- 5. GEMM ---- */
static void test_gemm(void)
{
    enum { IN = 130, OUT = 3 };
    const size_t wper = bnn_words(IN);
    int8_t x[IN];
    int8_t w[OUT][IN];
    uint64_t xp[3], xn[3];
    uint64_t *wp = (uint64_t *)calloc((size_t)OUT * wper, 8);
    uint64_t *wn = (uint64_t *)calloc((size_t)OUT * wper, 8);
    int32_t out[OUT] = {0, 0, 0};

    CHECK(wp && wn);
    if (!(wp && wn)) {
        free(wp);
        free(wn);
        return;
    }
    for (int i = 0; i < IN; ++i) {
        x[i] = rand_ternary();
    }
    bnn_ternary_pack(x, IN, xp, xn);

    for (int o = 0; o < OUT; ++o) {
        for (int i = 0; i < IN; ++i) {
            w[o][i] = rand_ternary();
        }
        bnn_ternary_pack(w[o], IN, wp + (size_t)o * wper, wn + (size_t)o * wper);
    }

    bnn_ternary_gemm(xp, xn, wp, wn, out, IN, OUT);
    for (int o = 0; o < OUT; ++o) {
        CHECK_EQ_I(out[o], naive_dot(x, w[o], IN));
    }

    free(wp);
    free(wn);
}

static void test_isa(void)
{
    printf("  三值内核: %s\n", bnn_ternary_isa());
    CHECK(strcmp(bnn_ternary_isa(), "avx2") == 0 || strcmp(bnn_ternary_isa(), "scalar") == 0);
}

int main(void)
{
    printf("[test_ternary]\n");
    test_isa();
    test_pack();
    test_dot_known();
    test_dot_random();
    test_quantize();
    test_gemm();
    TT_REPORT("test_ternary");
}
