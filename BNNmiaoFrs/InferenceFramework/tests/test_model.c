/*
 * test_model.c — 模型容器测试
 *
 * 覆盖：
 *   1. BNN1（与 Rust 侧兼容）保存 → 加载 → 推理一致
 *   2. BNN1 拒绝非 DENSE 图
 *   3. BNN2 保存 → 加载 → 层类型 / 形状 / 推理一致
 *   4. 截断数据、错误魔数被拒绝
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_infer.h"
#include "tinytest.h"

static char g_err[256];

static bnn_graph *make_dense_graph(void)
{
    uint64_t w[2] = {~0ull & 0xFull, ~0ull & 0xFull}; /* 4 位全 +1 */
    const int32_t bias[2] = {0, 0};
    bnn_shape in_shape = {4, 1, 1};
    bnn_graph *g = bnn_graph_new(in_shape, g_err, sizeof(g_err));
    if (g == NULL) {
        return NULL;
    }
    if (bnn_graph_add_dense(g, "fc", 4, 2, w, 2, bias, 2, 0.5f, 0, g_err, sizeof(g_err)) !=
        BNN_OK) {
        bnn_graph_free(g);
        return NULL;
    }
    return g;
}

static bnn_graph *make_conv_graph(void)
{
    enum { C = 4, H = 5, W = 5, OC = 8, KH = 3, KW = 3 };
    bnn_shape in_shape = {C, H, W};
    bnn_graph *g = bnn_graph_new(in_shape, g_err, sizeof(g_err));
    if (g == NULL) {
        return NULL;
    }
    uint64_t pw[OC * KH * KW];
    for (size_t i = 0; i < sizeof(pw) / sizeof(pw[0]); ++i) {
        pw[i] = 0x0Full; /* 4 个通道全 +1 */
    }
    if (bnn_graph_add_conv2d(g, "conv1", C, H, W, OC, KH, KW, 1, 1, 1, pw,
                             sizeof(pw) / sizeof(pw[0]), NULL, 0, 1.0f, 1, g_err,
                             sizeof(g_err)) != BNN_OK) {
        bnn_graph_free(g);
        return NULL;
    }
    if (bnn_graph_add_flatten(g, "flatten", g_err, sizeof(g_err)) != BNN_OK) {
        bnn_graph_free(g);
        return NULL;
    }
    const int32_t in_bits = OC * H * W; /* 200 */
    const size_t wper = bnn_words_for((size_t)in_bits);
    uint64_t dw[2 * 4];
    for (size_t i = 0; i < 2 * wper; ++i) {
        dw[i] = ~0ull;
    }
    dw[wper - 1] &= (1ull << (in_bits & 63)) - 1ull;
    dw[2 * wper - 1] &= (1ull << (in_bits & 63)) - 1ull;
    const int32_t bias[2] = {0, 0};
    if (bnn_graph_add_dense(g, "fc", in_bits, 2, dw, 2 * wper, bias, 2, 0.5f, 0, g_err,
                            sizeof(g_err)) != BNN_OK) {
        bnn_graph_free(g);
        return NULL;
    }
    return g;
}

static void fill_signs(int8_t *s, size_t n)
{
    uint64_t x = 0xDEADBEEFCAFEBABEull;
    for (size_t i = 0; i < n; ++i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        s[i] = ((x >> 40) & 1ull) ? 1 : -1;
    }
}

static void test_bnn1_roundtrip(void)
{
    bnn_graph *g = make_dense_graph();
    CHECK(g != NULL);
    if (g == NULL) {
        return;
    }
    const char *path = "/tmp/bnn_test_bnn1.bnn";
    CHECK_EQ_I(bnn_model_save(g, path, 1, g_err, sizeof(g_err)), BNN_OK);

    FILE *f = fopen(path, "rb");
    CHECK(f != NULL);
    if (f != NULL) {
        char magic[4] = {0};
        CHECK_EQ_I((int)fread(magic, 1, 4, f), 4);
        CHECK(memcmp(magic, "BNN1", 4) == 0);
        fclose(f);
    }

    bnn_graph *back = bnn_model_load(path, g_err, sizeof(g_err));
    CHECK(back != NULL);
    if (back != NULL) {
        CHECK_EQ_I(bnn_graph_n_layers(back), 1);
        const bnn_layer *L = bnn_graph_layer(back, 0);
        CHECK(L != NULL && L->kind == BNN_LAYER_DENSE);

        const int8_t pos[4] = {1, 1, 1, 1};
        float a[2] = {0, 0}, b[2] = {0, 0};
        CHECK_EQ_I(bnn_graph_run(g, pos, 4, a, 2, g_err, sizeof(g_err)), BNN_OK);
        CHECK_EQ_I(bnn_graph_run(back, pos, 4, b, 2, g_err, sizeof(g_err)), BNN_OK);
        CHECK_NEAR(a[0], 2.0);
        CHECK_NEAR(a[0], b[0]);
        CHECK_NEAR(a[1], b[1]);
        bnn_graph_free(back);
    }
    bnn_graph_free(g);
    remove(path);
}

static void test_bnn1_rejects_conv(void)
{
    bnn_graph *g = make_conv_graph();
    CHECK(g != NULL);
    if (g == NULL) {
        return;
    }
    const char *path = "/tmp/bnn_test_bnn1_bad.bnn";
    CHECK_EQ_I(bnn_model_save(g, path, 1, g_err, sizeof(g_err)), BNN_ERR_UNSUPPORTED);
    bnn_graph_free(g);
    remove(path);
}

static void test_bnn2_roundtrip(void)
{
    bnn_graph *g = make_conv_graph();
    CHECK(g != NULL);
    if (g == NULL) {
        return;
    }
    const char *path = "/tmp/bnn_test_bnn2.bnn";
    CHECK_EQ_I(bnn_model_save(g, path, 2, g_err, sizeof(g_err)), BNN_OK);

    bnn_graph *back = bnn_model_load(path, g_err, sizeof(g_err));
    CHECK(back != NULL);
    if (back != NULL) {
        CHECK_EQ_I(bnn_graph_n_layers(back), bnn_graph_n_layers(g));
        CHECK_EQ_I(bnn_graph_n_layers(back), 3);
        for (int i = 0; i < bnn_graph_n_layers(g); ++i) {
            const bnn_layer *a = bnn_graph_layer(g, i);
            const bnn_layer *b = bnn_graph_layer(back, i);
            CHECK(a != NULL && b != NULL);
            if (a != NULL && b != NULL) {
                CHECK_EQ_I((int)a->kind, (int)b->kind);
                CHECK_EQ_I(a->out.c, b->out.c);
                CHECK_EQ_I(a->out.h, b->out.h);
                CHECK_EQ_I(a->out.w, b->out.w);
                CHECK_EQ_I(a->sign_out, b->sign_out);
                CHECK_EQ_I((long long)a->weights_len, (long long)b->weights_len);
                if (a->weights_len > 0 && a->weights != NULL && b->weights != NULL) {
                    CHECK(memcmp(a->weights, b->weights,
                                 a->weights_len * sizeof(uint64_t)) == 0);
                } else {
                    CHECK(a->weights_len == 0);
                }
            }
        }

        const size_t n_in = (size_t)4 * 5 * 5;
        int8_t *signs = (int8_t *)malloc(n_in);
        CHECK(signs != NULL);
        if (signs != NULL) {
            fill_signs(signs, n_in);
            float a[2] = {0, 0}, b[2] = {0, 0};
            CHECK_EQ_I(bnn_graph_run(g, signs, n_in, a, 2, g_err, sizeof(g_err)), BNN_OK);
            CHECK_EQ_I(bnn_graph_run(back, signs, n_in, b, 2, g_err, sizeof(g_err)), BNN_OK);
            CHECK_NEAR(a[0], b[0]);
            CHECK_NEAR(a[1], b[1]);
            free(signs);
        }
        bnn_graph_free(back);
    }
    bnn_graph_free(g);
    remove(path);
}

static void test_bad_inputs(void)
{
    const uint8_t junk[16] = {'B', 'N', 'N', 'X', 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    CHECK(bnn_model_load_mem(junk, sizeof(junk), g_err, sizeof(g_err)) == NULL);

    /* 截断的 BNN1 */
    uint8_t hdr[12] = {'B', 'N', 'N', '1', 1, 0, 0, 0, 2, 0, 0, 0};
    CHECK(bnn_model_load_mem(hdr, sizeof(hdr), g_err, sizeof(g_err)) == NULL);

    CHECK(bnn_model_load("/nonexistent/nope.bnn", g_err, sizeof(g_err)) == NULL);
}

int main(void)
{
    printf("[test_model]\n");
    test_bnn1_roundtrip();
    test_bnn1_rejects_conv();
    test_bnn2_roundtrip();
    test_bad_inputs();
    TT_REPORT("test_model");
}
