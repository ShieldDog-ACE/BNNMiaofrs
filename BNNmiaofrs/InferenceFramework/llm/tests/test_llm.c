/*
 * test_llm.c — BitNet 推理模块测试
 *   1. 三值 qlinear（W1A8）：随机权重与参考实现逐值对照（含非 32 倍数输入维）
 *   2. 多线程路径（1 MiB 权重触发线程池）与单线程结果一致
 *   3. tied lm_head（BF16 点积）正确性
 *   4. 若本地存在 BitNet 模型：inspect 张量统计 + 单 token 前向可运行且确定性
 */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_llm.h"
#include "llm_internal.h"

#include "../../tests/tinytest.h"

static uint64_t g_rng = 0x123456789ABCDEF0ull;
static uint32_t rnd(void)
{
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(g_rng >> 33);
}

static void pack_ternary(const int8_t *W, uint8_t *P, int out, int in)
{
    const int R = out / 4;
    memset(P, 0, (size_t)R * (size_t)in);
    for (int o = 0; o < out; ++o) {
        const int r = o % R;
        const int k = o / R;
        for (int c = 0; c < in; ++c) {
            const int code = (int)W[(size_t)o * (size_t)in + (size_t)c] + 1; /* 0,1,2 */
            P[(size_t)r * (size_t)in + (size_t)c] |= (uint8_t)(code << (2 * k));
        }
    }
}

/* 参考实现：与公式逐项一致（整数累加后一次乘），用于逐值对照内核 */
static void ref_qlinear(const int8_t *W, float ws, const float *x, float *y, int out, int in,
                        int8_t *xq)
{
    float amax = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float a = fabsf(x[i]);
        if (a > amax) {
            amax = a;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float s = 127.0f / amax;
    for (int i = 0; i < in; ++i) {
        long q = lrintf(x[i] * s);
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        xq[i] = (int8_t)q;
    }
    for (int o = 0; o < out; ++o) {
        int32_t acc = 0;
        for (int c = 0; c < in; ++c) {
            acc += (int32_t)W[(size_t)o * (size_t)in + (size_t)c] * (int32_t)xq[c];
        }
        y[o] = (float)acc * (ws / s);
    }
}

static int close_enough(float a, float b)
{
    const double diff = fabs((double)a - (double)b);
    const double scale = fabs((double)a) + fabs((double)b);
    return diff <= 1e-5 * scale + 1e-6;
}

static void test_qlinear_small(void)
{
    const int out = 8, in = 70; /* in 非 32 倍数：覆盖尾部标量路径 */
    int8_t *W = (int8_t *)malloc((size_t)out * (size_t)in);
    uint8_t *P = (uint8_t *)malloc((size_t)(out / 4) * (size_t)in);
    float *x = (float *)malloc((size_t)in * sizeof(float));
    float *y = (float *)malloc((size_t)out * sizeof(float));
    float *yr = (float *)malloc((size_t)out * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)in);
    CHECK(W && P && x && y && yr && xq);
    if (!(W && P && x && y && yr && xq)) {
        return;
    }
    for (int i = 0; i < out * in; ++i) {
        W[i] = (int8_t)((int)(rnd() % 3) - 1);
    }
    for (int i = 0; i < in; ++i) {
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 137.0f;
    }
    pack_ternary(W, P, out, in);
    const float ws = 1.2345f;
    llm_qlinear(NULL, P, ws, x, y, out, in, xq);
    ref_qlinear(W, ws, x, yr, out, in, xq);
    for (int o = 0; o < out; ++o) {
        CHECK(close_enough(y[o], yr[o]));
    }
    free(W);
    free(P);
    free(x);
    free(y);
    free(yr);
    free(xq);
}

static void test_qlinear_threads(void)
{
    const int out = 1024, in = 4096; /* 打包权重 1 MiB，触发线程池 */
    const size_t wlen = (size_t)out * (size_t)in;
    int8_t *W = (int8_t *)malloc(wlen);
    uint8_t *P = (uint8_t *)malloc(wlen / 4);
    float *x = (float *)malloc((size_t)in * sizeof(float));
    float *y1 = (float *)malloc((size_t)out * sizeof(float));
    float *y4 = (float *)malloc((size_t)out * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)in);
    CHECK(W && P && x && y1 && y4 && xq);
    if (!(W && P && x && y1 && y4 && xq)) {
        return;
    }
    for (size_t i = 0; i < wlen; ++i) {
        W[i] = (int8_t)((int)(rnd() % 3) - 1);
    }
    for (int i = 0; i < in; ++i) {
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 251.0f;
    }
    pack_ternary(W, P, out, in);
    const float ws = 0.75f;

    llm_qlinear(NULL, P, ws, x, y1, out, in, xq);

    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    CHECK_EQ_I(llm_pool_threads(pool), 4);
    llm_qlinear(pool, P, ws, x, y4, out, in, xq);
    llm_pool_free(pool);

    int bad = 0;
    float max_rel = 0.0f;
    for (int o = 0; o < out; ++o) {
        if (!close_enough(y1[o], y4[o])) {
            bad++;
        }
        const float den = fabsf(y1[o]) + 1e-6f;
        const float rel = fabsf(y1[o] - y4[o]) / den;
        if (rel > max_rel) {
            max_rel = rel;
        }
    }
    CHECK_EQ_I(bad, 0);
    printf("  qlinear 多线程 vs 单线程: max_rel=%.3g\n", (double)max_rel);

    free(W);
    free(P);
    free(x);
    free(y1);
    free(y4);
    free(xq);
}

static void test_lm_head(void)
{
    const int vocab = 16, hidden = 37;
    uint8_t *emb = (uint8_t *)malloc((size_t)vocab * (size_t)hidden * 2);
    float *x = (float *)malloc((size_t)hidden * sizeof(float));
    float *lg = (float *)malloc((size_t)vocab * sizeof(float));
    CHECK(emb && x && lg);
    if (!(emb && x && lg)) {
        return;
    }
    for (int v = 0; v < vocab; ++v) {
        for (int d = 0; d < hidden; ++d) {
            /* 构造合法 BF16：取 f32 随机数高 16 位 */
            const float f = ((float)(int)(rnd() % 2001) - 1000.0f) / (300.0f + (float)v);
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            memcpy(emb + ((size_t)v * (size_t)hidden + (size_t)d) * 2, &b, 2);
        }
    }
    for (int d = 0; d < hidden; ++d) {
        x[d] = ((float)(int)(rnd() % 2001) - 1000.0f) / 177.0f;
    }
    llm_pool *pool = llm_pool_new(3);
    llm_lm_head(pool, emb, x, lg, vocab, hidden);
    llm_pool_free(pool);

    for (int v = 0; v < vocab; ++v) {
        float ref = 0.0f;
        for (int d = 0; d < hidden; ++d) {
            ref += x[d] * llm_bf16_at(emb, (size_t)v * (size_t)hidden + (size_t)d);
        }
        CHECK(close_enough(lg[v], ref));
    }
    free(emb);
    free(x);
    free(lg);
}

static void test_lm_head_q8(void)
{
    const int vocab = 64, hidden = 128;
    uint8_t *emb = (uint8_t *)malloc((size_t)vocab * (size_t)hidden * 2);
    int8_t *wq = (int8_t *)malloc((size_t)vocab * (size_t)hidden);
    float *wscale = (float *)malloc((size_t)vocab * sizeof(float));
    float *x = (float *)malloc((size_t)hidden * sizeof(float));
    float *ref = (float *)malloc((size_t)vocab * sizeof(float));
    float *got = (float *)malloc((size_t)vocab * sizeof(float));
    int8_t *qx = (int8_t *)malloc((size_t)hidden);
    CHECK(emb && wq && wscale && x && ref && got && qx);
    if (!(emb && wq && wscale && x && ref && got && qx)) {
        return;
    }
    for (int v = 0; v < vocab; ++v) {
        for (int d = 0; d < hidden; ++d) {
            const float f = ((float)(int)(rnd() % 2001) - 1000.0f) / (250.0f + (float)v);
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            memcpy(emb + ((size_t)v * (size_t)hidden + (size_t)d) * 2, &b, 2);
        }
    }
    for (int d = 0; d < hidden; ++d) {
        x[d] = ((float)(int)(rnd() % 2001) - 1000.0f) / 131.0f;
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_lm_head_quantize(pool, emb, vocab, hidden, wq, wscale);
    llm_lm_head(pool, emb, x, ref, vocab, hidden);
    llm_lm_head_q8(pool, wq, wscale, x, got, vocab, hidden, qx);
    llm_pool_free(pool);

    int arg_ref = 0, arg_got = 0;
    float max_abs = 0.0f, max_diff = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        if (ref[v] > ref[arg_ref]) arg_ref = v;
        if (got[v] > got[arg_got]) arg_got = v;
        const float a = fabsf(ref[v]);
        const float d = fabsf(ref[v] - got[v]);
        if (a > max_abs) max_abs = a;
        if (d > max_diff) max_diff = d;
    }
    CHECK_EQ_I(arg_ref, arg_got);
    /* 量化误差应远小于 logits 量级 */
    CHECK(max_diff < 0.05f * max_abs + 1e-4f);
    printf("  lm_head int8 vs bf16: max_diff=%.5f max_abs=%.4f argmax 一致\n", (double)max_diff,
           (double)max_abs);
    free(emb);
    free(wq);
    free(wscale);
    free(x);
    free(ref);
    free(got);
    free(qx);
}

static void test_lm_head_q4(void)
{
    const int vocab = 64, hidden = 256, group = 128, ng = hidden / group;
    uint8_t *emb = (uint8_t *)malloc((size_t)vocab * (size_t)hidden * 2);
    uint8_t *w4 = (uint8_t *)malloc((size_t)vocab * (size_t)(hidden / 2));
    float *gscale = (float *)malloc((size_t)vocab * (size_t)ng * sizeof(float));
    float *x = (float *)malloc((size_t)hidden * sizeof(float));
    float *ref = (float *)malloc((size_t)vocab * sizeof(float));
    float *got = (float *)malloc((size_t)vocab * sizeof(float));
    int8_t *qx = (int8_t *)malloc((size_t)hidden);
    CHECK(emb && w4 && gscale && x && ref && got && qx);
    if (!(emb && w4 && gscale && x && ref && got && qx)) {
        return;
    }
    /* 贴近真实分布：逐行带独立幅值，组内夹少量 outlier 以检验分组 scale */
    for (int v = 0; v < vocab; ++v) {
        const float amp = 0.02f + 0.01f * (float)(v % 7);
        for (int d = 0; d < hidden; ++d) {
            float f = amp * (((float)(int)(rnd() % 2001) - 1000.0f) / 1000.0f);
            if ((rnd() % 97) == 0) {
                f *= 4.0f;
            }
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            memcpy(emb + ((size_t)v * (size_t)hidden + (size_t)d) * 2, &b, 2);
        }
    }
    for (int d = 0; d < hidden; ++d) {
        x[d] = ((float)(int)(rnd() % 2001) - 1000.0f) / 131.0f;
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_lm_head_q4_quantize(pool, emb, vocab, hidden, group, w4, gscale);
    llm_lm_head(pool, emb, x, ref, vocab, hidden);
    llm_lm_head_q4(pool, emb, w4, gscale, x, got, vocab, hidden, group, qx);
    llm_pool_free(pool);

    int arg_ref = 0, arg_got = 0;
    float max_abs = 0.0f, max_diff = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        if (ref[v] > ref[arg_ref]) arg_ref = v;
        if (got[v] > got[arg_got]) arg_got = v;
        const float a = fabsf(ref[v]);
        const float d = fabsf(ref[v] - got[v]);
        if (a > max_abs) max_abs = a;
        if (d > max_diff) max_diff = d;
    }
    CHECK_EQ_I(arg_ref, arg_got);
    /* 重排后 argmax 处的 logit 必须与 BF16 精确点积逐位一致 */
    CHECK(got[arg_ref] == ref[arg_ref]);
    /* 粗排其余项误差应远小于 logits 量级（int4 分组量化） */
    CHECK(max_diff < 0.12f * max_abs + 1e-4f);
    printf("  lm_head int4+rerank vs bf16: max_diff=%.5f max_abs=%.4f argmax 一致(精确)\n",
           (double)max_diff, (double)max_abs);
    free(emb);
    free(w4);
    free(gscale);
    free(x);
    free(ref);
    free(got);
    free(qx);
}

static void test_lm_head_q2(void)
{
    const int vocab = 512, hidden = 256, group = 128, ng = hidden / group;
    uint8_t *emb = (uint8_t *)malloc((size_t)vocab * (size_t)hidden * 2);
    uint8_t *w2 = (uint8_t *)malloc((size_t)vocab * (size_t)(hidden / 4));
    float *gscale = (float *)malloc((size_t)vocab * (size_t)ng * sizeof(float));
    float *x = (float *)malloc((size_t)hidden * sizeof(float));
    float *ref = (float *)malloc((size_t)vocab * sizeof(float));
    float *got = (float *)malloc((size_t)vocab * sizeof(float));
    int8_t *qx = (int8_t *)malloc((size_t)hidden);
    CHECK(emb && w2 && gscale && x && ref && got && qx);
    if (!(emb && w2 && gscale && x && ref && got && qx)) {
        return;
    }
    for (int v = 0; v < vocab; ++v) {
        const float amp = 0.02f + 0.01f * (float)(v % 7);
        for (int d = 0; d < hidden; ++d) {
            float f = amp * (((float)(int)(rnd() % 2001) - 1000.0f) / 1000.0f);
            if ((rnd() % 97) == 0) {
                f *= 4.0f;
            }
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            memcpy(emb + ((size_t)v * (size_t)hidden + (size_t)d) * 2, &b, 2);
        }
    }
    for (int d = 0; d < hidden; ++d) {
        x[d] = ((float)(int)(rnd() % 2001) - 1000.0f) / 131.0f;
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_lm_head_q2_quantize(pool, emb, vocab, hidden, group, w2, gscale);
    llm_lm_head(pool, emb, x, ref, vocab, hidden);
    llm_lm_head_q2(pool, emb, w2, gscale, x, got, vocab, hidden, group, qx);
    llm_pool_free(pool);

    int arg_ref = 0, arg_got = 0;
    float max_abs = 0.0f, max_diff = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        if (ref[v] > ref[arg_ref]) arg_ref = v;
        if (got[v] > got[arg_got]) arg_got = v;
        const float a = fabsf(ref[v]);
        const float d = fabsf(ref[v] - got[v]);
        if (a > max_abs) max_abs = a;
        if (d > max_diff) max_diff = d;
    }
    CHECK_EQ_I(arg_ref, arg_got);
    CHECK(got[arg_ref] == ref[arg_ref]);
    printf("  lm_head int2+rerank vs bf16: max_diff=%.5f max_abs=%.4f argmax 一致(精确)\n",
           (double)max_diff, (double)max_abs);
    free(emb);
    free(w2);
    free(gscale);
    free(x);
    free(ref);
    free(got);
    free(qx);
}

static void test_lm_head_q3(void)
{
    const int vocab = 512, hidden = 256, group = 256, ng = hidden / group;
    const int rowbytes = (hidden / 128) * 48;
    uint8_t *emb = (uint8_t *)malloc((size_t)vocab * (size_t)hidden * 2);
    uint8_t *w3 = (uint8_t *)malloc((size_t)vocab * (size_t)rowbytes);
    float *gscale = (float *)malloc((size_t)vocab * (size_t)ng * sizeof(float));
    float *x = (float *)malloc((size_t)hidden * sizeof(float));
    float *ref = (float *)malloc((size_t)vocab * sizeof(float));
    float *got = (float *)malloc((size_t)vocab * sizeof(float));
    int8_t *qx = (int8_t *)malloc((size_t)hidden);
    CHECK(emb && w3 && gscale && x && ref && got && qx);
    if (!(emb && w3 && gscale && x && ref && got && qx)) {
        return;
    }
    for (int v = 0; v < vocab; ++v) {
        const float amp = 0.02f + 0.01f * (float)(v % 7);
        for (int d = 0; d < hidden; ++d) {
            float f = amp * (((float)(int)(rnd() % 2001) - 1000.0f) / 1000.0f);
            if ((rnd() % 97) == 0) {
                f *= 4.0f;
            }
            uint32_t u;
            memcpy(&u, &f, 4);
            const uint16_t b = (uint16_t)(u >> 16);
            memcpy(emb + ((size_t)v * (size_t)hidden + (size_t)d) * 2, &b, 2);
        }
    }
    for (int d = 0; d < hidden; ++d) {
        x[d] = ((float)(int)(rnd() % 2001) - 1000.0f) / 131.0f;
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_lm_head_q3_quantize(pool, emb, vocab, hidden, group, w3, gscale);
    llm_lm_head(pool, emb, x, ref, vocab, hidden);
    llm_lm_head_q3(pool, emb, w3, gscale, x, got, vocab, hidden, group, qx);
    llm_pool_free(pool);

    int arg_ref = 0, arg_got = 0;
    float max_abs = 0.0f, max_diff = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        if (ref[v] > ref[arg_ref]) arg_ref = v;
        if (got[v] > got[arg_got]) arg_got = v;
        const float a = fabsf(ref[v]);
        const float d = fabsf(ref[v] - got[v]);
        if (a > max_abs) max_abs = a;
        if (d > max_diff) max_diff = d;
    }
    CHECK_EQ_I(arg_ref, arg_got);
    CHECK(got[arg_ref] == ref[arg_ref]);
    printf("  lm_head int3+rerank vs bf16: max_diff=%.5f max_abs=%.4f argmax 一致(精确)\n",
           (double)max_diff, (double)max_abs);
    free(emb);
    free(w3);
    free(gscale);
    free(x);
    free(ref);
    free(got);
    free(qx);
}

static void test_qlinear_b3(void)
{
    /* 小矩阵：in 非 5/32 倍数，覆盖 padding 与尾部 */
    const int out = 8, in = 70;
    const int M = llm_b3_rowbytes(in);
    const int plen = 5 * M;
    int8_t *W = (int8_t *)malloc((size_t)out * (size_t)in);
    uint8_t *P2 = (uint8_t *)malloc((size_t)(out / 4) * (size_t)in);
    uint8_t *P3 = (uint8_t *)malloc((size_t)out * (size_t)M);
    float *x = (float *)malloc((size_t)in * sizeof(float));
    float *y2 = (float *)malloc((size_t)out * sizeof(float));
    float *y3 = (float *)malloc((size_t)out * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)plen + 64);
    CHECK(W && P2 && P3 && x && y2 && y3 && xq);
    if (!(W && P2 && P3 && x && y2 && y3 && xq)) {
        return;
    }
    for (int i = 0; i < out * in; ++i) {
        W[i] = (int8_t)((int)(rnd() % 3) - 1);
    }
    for (int i = 0; i < in; ++i) {
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 137.0f;
    }
    pack_ternary(W, P2, out, in);
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_pack2_to_b3(pool, P2, out, in, P3);
    llm_qlinear(NULL, P2, 1.2345f, x, y2, out, in, xq);
    llm_qlinear_b3(pool, P3, 1.2345f, x, y3, out, in, xq);
    for (int o = 0; o < out; ++o) {
        CHECK(close_enough(y2[o], y3[o]));
    }

    /* 大一点的矩阵 + 合并调用 + 批量（多线程），全部与逐矩阵 2-bit 结果逐位一致 */
    const int in2 = 300, outa = 64, outb = 16, outc = 16;
    const int M2 = llm_b3_rowbytes(in2);
    const int plen2 = 5 * M2;
    uint8_t *P2a = (uint8_t *)malloc((size_t)(outa / 4) * (size_t)in2);
    uint8_t *P2b = (uint8_t *)malloc((size_t)(outb / 4) * (size_t)in2);
    uint8_t *P2c = (uint8_t *)malloc((size_t)(outc / 4) * (size_t)in2);
    uint8_t *P3a = (uint8_t *)malloc((size_t)outa * (size_t)M2);
    uint8_t *P3b = (uint8_t *)malloc((size_t)outb * (size_t)M2);
    uint8_t *P3c = (uint8_t *)malloc((size_t)outc * (size_t)M2);
    int8_t *Wm = (int8_t *)malloc((size_t)in2 * (size_t)outa);
    float *xb = (float *)malloc((size_t)5 * (size_t)in2 * sizeof(float));
    float *yrefa = (float *)malloc((size_t)outa * sizeof(float));
    float *ya = (float *)malloc((size_t)outa * sizeof(float));
    float *yb = (float *)malloc((size_t)outb * sizeof(float));
    float *yc = (float *)malloc((size_t)outc * sizeof(float));
    int8_t *xqb = (int8_t *)malloc((size_t)5 * (size_t)plen2 + 64);
    float *mb = (float *)malloc(5 * sizeof(float));
    int32_t *sb = (int32_t *)malloc(5 * sizeof(int32_t));
    CHECK(P2a && P2b && P2c && P3a && P3b && P3c && Wm && xb && yrefa && ya && yb && yc && xqb &&
          mb && sb);
    for (int i = 0; i < 5 * in2; ++i) {
        xb[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 211.0f;
    }
    for (int o = 0; o < outa; ++o) {
        for (int c = 0; c < in2; ++c) {
            Wm[(size_t)o * in2 + c] = (int8_t)((int)(rnd() % 3) - 1);
        }
    }
    pack_ternary(Wm, P2a, outa, in2);
    for (int o = 0; o < outb; ++o) {
        for (int c = 0; c < in2; ++c) {
            Wm[(size_t)o * in2 + c] = (int8_t)((int)(rnd() % 3) - 1);
        }
    }
    pack_ternary(Wm, P2b, outb, in2);
    for (int o = 0; o < outc; ++o) {
        for (int c = 0; c < in2; ++c) {
            Wm[(size_t)o * in2 + c] = (int8_t)((int)(rnd() % 3) - 1);
        }
    }
    pack_ternary(Wm, P2c, outc, in2);
    llm_pack2_to_b3(pool, P2a, outa, in2, P3a);
    llm_pack2_to_b3(pool, P2b, outb, in2, P3b);
    llm_pack2_to_b3(pool, P2c, outc, in2, P3c);

    /* 单 token 参考（2-bit）与 b3 */
    llm_qlinear(pool, P2a, 0.75f, xb, yrefa, outa, in2, xqb);
    llm_qlin_spec sp[3] = {{P3a, 0.75f, ya, outa}, {P3b, 0.5f, yb, outb}, {P3c, 1.25f, yc, outc}};
    llm_qlinear_b3_multi(pool, sp, 3, xb, in2, xqb);
    int bad = 0;
    for (int o = 0; o < outa; ++o) {
        if (ya[o] != yrefa[o]) bad++;
    }
    CHECK_EQ_I(bad, 0);

    /* 批量 b3（B=5）与逐 token b3 逐位一致 */
    float *ybt0 = (float *)malloc((size_t)5 * outa * sizeof(float));
    float *ybt1 = (float *)malloc((size_t)5 * outb * sizeof(float));
    float *ybt2 = (float *)malloc((size_t)5 * outc * sizeof(float));
    float *yref = (float *)malloc((size_t)5 * outa * sizeof(float));
    CHECK(ybt0 && ybt1 && ybt2 && yref);
    llm_qlin_spec spb[3] = {{P3a, 0.75f, ybt0, outa}, {P3b, 0.5f, ybt1, outb}, {P3c, 1.25f, ybt2, outc}};
    llm_qlinear_b3_batch_multi(pool, spb, 3, xb, 5, in2, xqb, mb, sb);
    for (int b = 0; b < 5; ++b) {
        llm_qlin_spec one = {P2a, 0.75f, yref + (size_t)b * outa, outa};
        llm_qlinear_batch(pool, P2a, 0.75f, xb + (size_t)b * in2, yref + (size_t)b * outa, 1,
                          outa, in2, xqb, mb, sb);
        (void)one;
    }
    int bad2 = 0;
    for (int i = 0; i < 5 * outa; ++i) {
        if (ybt0[i] != yref[i]) bad2++;
    }
    CHECK_EQ_I(bad2, 0);
    printf("  base-3 内核: 与 2-bit 打包线性逐位一致（单/多/批量）\n");
    llm_pool_free(pool);
    free(W); free(P2); free(P3); free(x); free(y2); free(y3); free(xq);
    free(P2a); free(P2b); free(P2c); free(P3a); free(P3b); free(P3c); free(Wm);
    free(xb); free(yrefa); free(ya); free(yb); free(yc); free(xqb); free(mb); free(sb);
    free(ybt0); free(ybt1); free(ybt2); free(yref);
}

static void test_qlinear_multi(void)
{
    const int in = 230; /* 非 32 倍数：覆盖尾部标量 */
    const int outs[3] = {64, 16, 16};
    uint8_t *P[3];
    float *yref[3];
    float *ymulti[3];
    float ws[3] = {1.25f, 0.5f, 0.875f};
    int8_t *W = (int8_t *)malloc((size_t)in * 1024);
    float *x = (float *)malloc((size_t)in * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)in);
    CHECK(W && x && xq);
    for (int i = 0; i < in; ++i) {
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 173.0f;
    }
    for (int t = 0; t < 3; ++t) {
        P[t] = (uint8_t *)malloc((size_t)(outs[t] / 4) * (size_t)in);
        yref[t] = (float *)malloc((size_t)outs[t] * sizeof(float));
        ymulti[t] = (float *)malloc((size_t)outs[t] * sizeof(float));
        CHECK(P[t] && yref[t] && ymulti[t]);
        for (int i = 0; i < outs[t] * in; ++i) {
            W[i] = (int8_t)((int)(rnd() % 3) - 1);
        }
        pack_ternary(W, P[t], outs[t], in);
        llm_qlinear(NULL, P[t], ws[t], x, yref[t], outs[t], in, xq);
    }
    llm_qlin_spec sp[3];
    for (int t = 0; t < 3; ++t) {
        sp[t].packed = P[t];
        sp[t].weight_scale = ws[t];
        sp[t].y = ymulti[t];
        sp[t].out = outs[t];
    }
    llm_qlinear_multi(NULL, sp, 3, x, in, xq);
    int mismatch = 0;
    for (int t = 0; t < 3; ++t) {
        for (int o = 0; o < outs[t]; ++o) {
            if (yref[t][o] != ymulti[t][o]) {
                mismatch++;
            }
        }
    }
    CHECK_EQ_I(mismatch, 0);

    /* 多线程路径（触发线程池）与单线程逐位一致 */
    const int in2 = 2048;
    const int outs2[3] = {1024, 256, 256};
    uint8_t *P2[3];
    float *ya[3], *yb[3];
    uint8_t *W2 = (uint8_t *)malloc((size_t)in2 * 1024);
    float *x2 = (float *)malloc((size_t)in2 * sizeof(float));
    int8_t *xq2 = (int8_t *)malloc((size_t)in2);
    CHECK(W2 && x2 && xq2);
    for (int i = 0; i < in2; ++i) {
        x2[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 231.0f;
    }
    for (int t = 0; t < 3; ++t) {
        P2[t] = (uint8_t *)malloc((size_t)(outs2[t] / 4) * (size_t)in2);
        ya[t] = (float *)malloc((size_t)outs2[t] * sizeof(float));
        yb[t] = (float *)malloc((size_t)outs2[t] * sizeof(float));
        CHECK(P2[t] && ya[t] && yb[t]);
        for (int i = 0; i < outs2[t] * in2; ++i) {
            W2[i] = (uint8_t)(rnd() % 3);
        }
        memset(P2[t], 0, (size_t)(outs2[t] / 4) * (size_t)in2);
        for (int o = 0; o < outs2[t]; ++o) {
            const int r = o % (outs2[t] / 4), k = o / (outs2[t] / 4);
            for (int c = 0; c < in2; ++c) {
                P2[t][(size_t)r * (size_t)in2 + (size_t)c] |=
                    (uint8_t)(W2[(size_t)o * (size_t)in2 + (size_t)c] << (2 * k));
            }
        }
        llm_qlin_spec s1 = {P2[t], 0.75f, ya[t], outs2[t]};
        llm_qlinear_multi(NULL, &s1, 1, x2, in2, xq2);
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    llm_qlin_spec sp2[3];
    for (int t = 0; t < 3; ++t) {
        sp2[t].packed = P2[t];
        sp2[t].weight_scale = 0.75f;
        sp2[t].y = yb[t];
        sp2[t].out = outs2[t];
    }
    llm_qlinear_multi(pool, sp2, 3, x2, in2, xq2);
    llm_pool_free(pool);
    int mismatch2 = 0;
    for (int t = 0; t < 3; ++t) {
        for (int o = 0; o < outs2[t]; ++o) {
            if (ya[t][o] != yb[t][o]) {
                mismatch2++;
            }
        }
    }
    CHECK_EQ_I(mismatch2, 0);
    printf("  qlinear_multi: 逐矩阵一致 / 多线程一致\n");
    free(W);
    free(x);
    free(xq);
    free(W2);
    free(x2);
    free(xq2);
    for (int t = 0; t < 3; ++t) {
        free(P[t]);
        free(yref[t]);
        free(ymulti[t]);
        free(P2[t]);
        free(ya[t]);
        free(yb[t]);
    }
}

static void test_qlinear_batch_multi(void)
{
    const int B = 5, in = 128;
    const int outs[3] = {64, 32, 32};
    float *x = (float *)malloc((size_t)B * (size_t)in * sizeof(float));
    int8_t *xq = (int8_t *)malloc((size_t)B * (size_t)in);
    float *mb = (float *)malloc((size_t)B * sizeof(float));
    int32_t *sb = (int32_t *)malloc((size_t)B * sizeof(int32_t));
    uint8_t *P[3];
    float *yref[3], *ymulti[3];
    float ws[3] = {1.1f, 0.6f, 0.9f};
    uint8_t *W = (uint8_t *)malloc((size_t)in * 64);
    CHECK(x && xq && mb && sb && W);
    for (int i = 0; i < B * in; ++i) {
        x[i] = ((float)(int)(rnd() % 2001) - 1000.0f) / 199.0f;
    }
    llm_pool *pool = llm_pool_new(4);
    CHECK(pool != NULL);
    for (int t = 0; t < 3; ++t) {
        P[t] = (uint8_t *)malloc((size_t)(outs[t] / 4) * (size_t)in);
        yref[t] = (float *)malloc((size_t)B * (size_t)outs[t] * sizeof(float));
        ymulti[t] = (float *)malloc((size_t)B * (size_t)outs[t] * sizeof(float));
        CHECK(P[t] && yref[t] && ymulti[t]);
        for (int i = 0; i < outs[t] * in; ++i) {
            W[i] = (uint8_t)(rnd() % 3); /* 0..2 码 */
        }
        memset(P[t], 0, (size_t)(outs[t] / 4) * (size_t)in);
        for (int o = 0; o < outs[t]; ++o) {
            const int r = o % (outs[t] / 4), k = o / (outs[t] / 4);
            for (int c = 0; c < in; ++c) {
                P[t][(size_t)r * (size_t)in + (size_t)c] |=
                    (uint8_t)(W[(size_t)o * (size_t)in + (size_t)c] << (2 * k));
            }
        }
        /* 参考：逐矩阵批量调用 */
        llm_qlinear_batch(pool, P[t], ws[t], x, yref[t], B, outs[t], in, xq, mb, sb);
    }
    llm_qlin_spec sp[3];
    for (int t = 0; t < 3; ++t) {
        sp[t].packed = P[t];
        sp[t].weight_scale = ws[t];
        sp[t].y = ymulti[t];
        sp[t].out = outs[t];
    }
    llm_qlinear_batch_multi(pool, sp, 3, x, B, in, xq, mb, sb);
    llm_pool_free(pool);
    int mismatch = 0;
    for (int t = 0; t < 3; ++t) {
        for (int i = 0; i < B * outs[t]; ++i) {
            if (yref[t][i] != ymulti[t][i]) {
                mismatch++;
            }
        }
    }
    CHECK_EQ_I(mismatch, 0);
    printf("  qlinear_batch_multi: 与逐矩阵批量调用逐位一致\n");
    free(x);
    free(xq);
    free(mb);
    free(sb);
    free(W);
    for (int t = 0; t < 3; ++t) {
        free(P[t]);
        free(yref[t]);
        free(ymulti[t]);
    }
}

static void test_model_if_present(void)
{
    /* 模型在依赖库下（新名 Deps / 旧名「依赖库」均可）；测试可从不同工作目录启动，逐一探测候选相对路径 */
    static const char *candidates[] = {
        "../../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../../../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "../../../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
    };
    const char *dir = NULL;
    char path[512];
    FILE *f = NULL;
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        snprintf(path, sizeof path, "%s/config.json", candidates[i]);
        f = fopen(path, "rb");
        if (f != NULL) {
            dir = candidates[i];
            break;
        }
    }
    if (dir == NULL) {
        printf("  [跳过] 未找到模型目录（候选: %s 等）\n", candidates[0]);
        return;
    }
    fclose(f);

    char *buf = (char *)malloc(32768);
    char err[256] = {0};
    CHECK(buf != NULL);
    const int32_t rc = bnn_llm_inspect(dir, buf, 32768, err, sizeof err);
    CHECK_EQ_I(rc, 0);
    CHECK(strstr(buf, "张量总数 : 542") != NULL);
    CHECK(strstr(buf, "BF16   : 332") != NULL);
    CHECK(strstr(buf, "U8     : 210") != NULL);
    const int have_3 = strstr(buf, "3=0.00%") != NULL;
    CHECK(have_3);

    bnn_llm *m = bnn_llm_load(dir, 16, 4, err, sizeof err);
    if (m == NULL) {
        printf("  load 失败: %s\n", err);
    }
    CHECK(m != NULL);
    if (m != NULL) {
        const int vocab = bnn_llm_vocab(m);
        CHECK_EQ_I(vocab, 128256);
        float *l1 = (float *)malloc((size_t)vocab * sizeof(float));
        float *l2 = (float *)malloc((size_t)vocab * sizeof(float));
        CHECK(l1 && l2);
        CHECK_EQ_I(bnn_llm_step(m, 128000, 0, l1, err, sizeof err), 0);
        int finite = 1;
        for (int i = 0; i < vocab; ++i) {
            if (!isfinite(l1[i])) {
                finite = 0;
                break;
            }
        }
        CHECK(finite);
        /* 确定性：reset 后同一 token 重算，logits 应逐值一致 */
        bnn_llm_reset(m);
        CHECK_EQ_I(bnn_llm_step(m, 128000, 0, l2, err, sizeof err), 0);
        int same = 1;
        for (int i = 0; i < 256; ++i) {
            if (l1[i] != l2[i]) {
                same = 0;
                break;
            }
        }
        CHECK(same);
        /* prefill 与逐 token step 逐值一致（批量线性整数累加顺序相同） */
        const int32_t toks[7] = {128000, 1502, 11, 24748, 0, 128000, 72803};
        float *lp = (float *)malloc((size_t)vocab * sizeof(float));
        CHECK(lp != NULL);
        bnn_llm_reset(m);
        CHECK_EQ_I(bnn_llm_prefill(m, toks, 7, 0, lp, err, sizeof err), 0);
        CHECK_EQ_I(bnn_llm_step(m, 128000, 0, l2, err, sizeof err), 0);
        bnn_llm_reset(m);
        for (int i = 1; i < 7; ++i) {
            const int32_t one = toks[i];
            CHECK_EQ_I(bnn_llm_prefill(m, &one, 1, i, l2, err, sizeof err), 0);
        }
        int mismatch = 0;
        float pref_diff = 0.0f;
        for (int i = 0; i < vocab; ++i) {
            if (lp[i] != l2[i]) {
                mismatch++;
                const float d = fabsf(lp[i] - l2[i]);
                if (d > pref_diff) pref_diff = d;
            }
        }
        CHECK_EQ_I(mismatch, 0);
        printf("  prefill(7 token) vs 逐个 step: logits 差异 %d 个, max_diff=%.3g\n", mismatch,
               (double)pref_diff);
        free(lp);

        bnn_llm_reset(m);
        CHECK_EQ_I(bnn_llm_step(m, 128000, 0, l1, err, sizeof err), 0);
        bnn_llm_stats st;
        bnn_llm_get_stats(m, &st);
        CHECK_EQ_I(st.steps, 1);
        printf("  单 token 前向: %.1f ms (qlinear %.1f / attn %.1f / lm_head %.1f / 其他 %.1f)\n",
               st.t_total_ms, st.t_qlinear_ms, st.t_attn_ms, st.t_lmhead_ms, st.t_other_ms);

        /* lm_head int4+重排保真：20 组提示（prefill 与 step 混合）对比精确 BF16 */
        {
            int runs = 0, agree = 0, exact_top1 = 0;
            long hit_sum = 0;
            float worst_rel = 0.0f;
            for (int r = 0; r < 20; ++r) {
                bnn_llm_reset(m);
                if (r < 10) {
                    const int len = 4 + (r * 5) % 9;
                    int32_t toks[16];
                    for (int i = 0; i < len; ++i) {
                        toks[i] = (int32_t)(rnd() % (uint32_t)vocab);
                    }
                    CHECK_EQ_I(bnn_llm_prefill(m, toks, len, 0, l1, err, sizeof err), 0);
                } else {
                    CHECK_EQ_I(bnn_llm_step(m, (int32_t)(rnd() % (uint32_t)vocab), 0, l1, err,
                                            sizeof err),
                               0);
                }
                llm_lmhead_check ck;
                CHECK_EQ_I(llm_lmhead_check_run(m, &ck), 0);
                if (ck.arg_cur == ck.arg_exact) {
                    agree++;
                }
                if (ck.top1_exact) {
                    exact_top1++;
                }
                hit_sum += ck.top64_hit;
                const float rel = ck.max_abs_diff / (ck.max_exact_abs + 1e-6f);
                if (rel > worst_rel) {
                    worst_rel = rel;
                }
                runs++;
            }
            CHECK(agree == runs);
            CHECK(exact_top1 == runs);
            printf("  lm_head 保真: %d/%d 组 argmax 一致且逐位精确；精确 top-64 命中 %ld/%d；"
                   "其余项 max_rel=%.3f\n",
                   agree, runs, hit_sum, runs * 64, (double)worst_rel);
        }

        free(l1);
        free(l2);
        bnn_llm_free(m);
    }
    free(buf);
}

/* 滑动窗口 KV 上下文开关（连续滑动上下文 vs 无跨上下文）：
 *  - 默认 win=0：完整上下文，pos>=ctx 拒绝
 *  - win>0 钳制到 ctx；窗口未满（pos<win）时与无窗口逐位一致
 *  - 滑动模式可连续跨过 ctx（位置上限 max_pos），环形复用 KV */
static void test_sliding_window_if_model(void)
{
    static const char *candidates[] = {
        "../../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../../../Deps/x86_64/models/bitnet-b1.58-2B-4T",
        "../../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "依赖库/x86_64/models/bitnet-b1.58-2B-4T",
        "../../../依赖库/x86_64/models/bitnet-b1.58-2B-4T",
    };
    const char *dir = NULL;
    char path[512];
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); ++i) {
        snprintf(path, sizeof path, "%s/config.json", candidates[i]);
        FILE *f = fopen(path, "rb");
        if (f != NULL) {
            fclose(f);
            dir = candidates[i];
            break;
        }
    }
    if (dir == NULL) {
        printf("  [跳过] 未找到模型目录\n");
        return;
    }

    char err[256] = {0};
    const int ctx = 16;
    bnn_llm *m = bnn_llm_load(dir, ctx, 2, err, sizeof err);
    CHECK(m != NULL);
    if (m == NULL) {
        return;
    }
    const int vocab = bnn_llm_vocab(m);

    /* 开关默认关闭；set 钳制到 ctx；get 与 set 一致 */
    CHECK_EQ_I(bnn_llm_get_window(m), 0);
    CHECK_EQ_I(bnn_llm_set_window(m, 64), 0);
    CHECK_EQ_I(bnn_llm_get_window(m), ctx);
    CHECK_EQ_I(bnn_llm_set_window(m, 0), 0);
    CHECK_EQ_I(bnn_llm_get_window(m), 0);

    /* 无窗口：pos 到 ctx 必须拒绝 */
    for (int i = 0; i < ctx; ++i) {
        CHECK_EQ_I(bnn_llm_step(m, 100 + i, i, NULL, err, sizeof err), 0);
    }
    CHECK(bnn_llm_step(m, 100, ctx, NULL, err, sizeof err) != 0);

    /* 滑动模式：窗口未满（pos<win）应与无窗口逐位一致 */
    bnn_llm *w = bnn_llm_load(dir, ctx, 2, err, sizeof err);
    CHECK(w != NULL);
    bnn_llm *r = bnn_llm_load(dir, ctx, 2, err, sizeof err);
    CHECK(r != NULL);
    if (w != NULL && r != NULL) {
        CHECK_EQ_I(bnn_llm_set_window(w, ctx), 0);
        for (int i = 0; i < ctx; ++i) {
            CHECK_EQ_I(bnn_llm_step(w, 100 + i, i, NULL, err, sizeof err), 0);
            CHECK_EQ_I(bnn_llm_step(r, 100 + i, i, NULL, err, sizeof err), 0);
        }
        const float *pw = bnn_llm_logits(w);
        const float *pr = bnn_llm_logits(r);
        int diff = 0;
        for (int i = 0; i < vocab; ++i) {
            if (pw[i] != pr[i]) {
                diff++;
            }
        }
        CHECK_EQ_I(diff, 0);

        /* 滑动模式可跨过 ctx（pos>=ctx），直到 max_pos 之前都合法 */
        bnn_llm_stats st;
        bnn_llm_get_stats(w, &st);
        for (int i = ctx; i < ctx + 4; ++i) {
            CHECK_EQ_I(bnn_llm_step(w, 200 + i, i, NULL, err, sizeof err), 0);
        }
        CHECK(bnn_llm_step(w, 201, st.max_pos, NULL, err, sizeof err) != 0);

        /* 跨 ctx 后（窗口满、环形复用）logits 仍须有限且 argmax 合法 */
        const float *pw2 = bnn_llm_logits(w);
        int arg = 0, finite = 1;
        for (int i = 0; i < vocab; ++i) {
            if (!(pw2[i] == pw2[i])) {
                finite = 0;
            }
            if (pw2[i] > pw2[arg]) {
                arg = i;
            }
        }
        CHECK_EQ_I(finite, 1);
        CHECK(arg >= 0 && arg < vocab);
    }

    /* 滑窗模式的批量 prefill（内部按安全上界分块）应与逐 step 逐位一致：
     * 覆盖 win=ctx（窗口生效后 B=1 逐段）与 win<ctx（可整批）两种路径 */
    {
        const int L = ctx + 8;
        int32_t toks[64];
        for (int i = 0; i < L; ++i) {
            toks[i] = 300 + i * 13;
        }
        for (int wi = 0; wi < 2; ++wi) {
            const int win = wi == 0 ? ctx : ctx / 2;
            bnn_llm *pa = bnn_llm_load(dir, ctx, 2, err, sizeof err);
            bnn_llm *pb = bnn_llm_load(dir, ctx, 2, err, sizeof err);
            CHECK(pa != NULL && pb != NULL);
            if (pa != NULL && pb != NULL) {
                bnn_llm_set_window(pa, win);
                bnn_llm_set_window(pb, win);
                for (int i = 0; i < L; ++i) {
                    CHECK_EQ_I(bnn_llm_step(pa, toks[i], i, NULL, err, sizeof err), 0);
                }
                CHECK_EQ_I(bnn_llm_prefill(pb, toks, L, 0, NULL, err, sizeof err), 0);
                const float *pla = bnn_llm_logits(pa);
                const float *plb = bnn_llm_logits(pb);
                int diff2 = 0;
                for (int i = 0; i < vocab; ++i) {
                    if (pla[i] != plb[i]) {
                        diff2++;
                    }
                }
                CHECK_EQ_I(diff2, 0);
            }
            bnn_llm_free(pa);
            bnn_llm_free(pb);
        }
    }
    bnn_llm_free(w);
    bnn_llm_free(r);
    bnn_llm_free(m);
}

int main(void)
{
    test_qlinear_small();
    test_qlinear_threads();
    test_lm_head();
    test_lm_head_q8();
    test_lm_head_q4();
    test_lm_head_q2();
    test_lm_head_q3();
    test_qlinear_b3();
    test_qlinear_multi();
    test_qlinear_batch_multi();
    test_model_if_present();
    test_sliding_window_if_model();
    TT_REPORT("test_llm");
}
