/*
 * test_grad.c — 有限差分梯度校验
 *
 * 思路：点击 soft 模式（实数权重 + tanh 激活，损失处处可微），
 * 对每个参数做 ±h 扰动，比较数值梯度与解析梯度：
 *   num = (L(p+h) − L(p−h)) / 2h
 * 覆盖：全连接权重/偏置、BN 的 γ/β（含 BN 反向与链式传播）。
 * 注意：训练默认路径（sign + STE）的梯度是替代梯度，不能与数值梯度直接比对，
 *       STE 的掩码行为由 test_train 的收敛与导出验证覆盖。
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_train.h"
#include "tinytest.h"

static uint64_t g_seed = 0x1122334455667788ull;
static uint64_t next_rand(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed ^ (g_seed >> 33);
}

static char g_err[256];

static bnn_dataset *make_toy(int32_t n, int32_t dims, int32_t classes)
{
    float *x = (float *)malloc((size_t)n * (size_t)dims * sizeof(float));
    int32_t *y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    for (int32_t i = 0; i < n; ++i) {
        for (int32_t k = 0; k < dims; ++k) {
            x[(size_t)i * dims + k] = (next_rand() & 1ull) ? 1.0f : -1.0f;
        }
        y[i] = (int32_t)(next_rand() % (uint64_t)classes);
    }
    bnn_dataset *d = bnn_dataset_from_arrays(x, y, n, dims, classes, g_err, sizeof(g_err));
    free(x);
    free(y);
    return d;
}

typedef enum { P_W = 0, P_B = 1, P_GAMMA = 2, P_BETA = 3 } pkind;

static int get_param(const bnn_trainer *t, int32_t layer, pkind k, float *out, size_t n)
{
    switch (k) {
    case P_W:
        return bnn_trainer_get_weights(t, layer, out, n);
    case P_B:
        return bnn_trainer_get_b(t, layer, out, n);
    case P_GAMMA:
        return bnn_trainer_get_gamma(t, layer, out, n);
    default:
        return bnn_trainer_get_beta(t, layer, out, n);
    }
}

static int set_param(bnn_trainer *t, int32_t layer, pkind k, const float *in, size_t n)
{
    switch (k) {
    case P_W:
        return bnn_trainer_set_weights(t, layer, in, n);
    case P_B:
        return bnn_trainer_set_b(t, layer, in, n);
    case P_GAMMA:
        return bnn_trainer_set_gamma(t, layer, in, n);
    default:
        return bnn_trainer_set_beta(t, layer, in, n);
    }
}

static int get_grad(const bnn_trainer *t, int32_t layer, pkind k, float *out, size_t n)
{
    switch (k) {
    case P_W:
        return bnn_trainer_get_grad_w(t, layer, out, n);
    case P_B:
        return bnn_trainer_get_grad_b(t, layer, out, n);
    case P_GAMMA:
        return bnn_trainer_get_grad_gamma(t, layer, out, n);
    default:
        return bnn_trainer_get_grad_beta(t, layer, out, n);
    }
}

/* 返回失败个数；误差异常会打印最差项 */
static int check_layer(bnn_trainer *t, const bnn_dataset *d, int32_t layer, pkind k, size_t n,
                       float h)
{
    float *orig = (float *)malloc(n * sizeof(float));
    float *ana = (float *)malloc(n * sizeof(float));
    if (orig == NULL || ana == NULL) {
        free(orig);
        free(ana);
        return 1;
    }
    if (get_param(t, layer, k, orig, n) != 0 || get_grad(t, layer, k, ana, n) != 0) {
        free(orig);
        free(ana);
        return 1;
    }

    int bad = 0;
    double worst = 0.0;
    size_t worst_i = 0;
    for (size_t i = 0; i < n; ++i) {
        const float keep = orig[i];
        float *tmp = (float *)malloc(n * sizeof(float));
        memcpy(tmp, orig, n * sizeof(float));

        tmp[i] = keep + h;
        set_param(t, layer, k, tmp, n);
        const float lp = bnn_trainer_loss(t, d);

        tmp[i] = keep - h;
        set_param(t, layer, k, tmp, n);
        const float lm = bnn_trainer_loss(t, d);

        tmp[i] = keep;
        set_param(t, layer, k, tmp, n);
        free(tmp);

        const double num = (double)(lp - lm) / (2.0 * (double)h);
        const double ana_i = (double)ana[i];
        const double diff = fabs(num - ana_i);
        /* 相对容差 + 绝对下限：float 下小梯度不可避免有噪声 */
        const double scale = fmax(fabs(num), fabs(ana_i));
        const double rel = diff / (scale + 1e-9);
        if (diff > 0.02 * scale && diff > 1e-3) {
            if (rel > worst) {
                worst = rel;
                worst_i = i;
            }
            ++bad;
        }
    }
    if (bad > 0) {
        printf("  最差项 layer=%d kind=%d idx=%zu 解析=%.6e 相对误差=%.3e\n", layer, (int)k,
               worst_i, (double)ana[worst_i], worst);
    }
    free(orig);
    free(ana);
    return bad;
}

int main(void)
{
    printf("[test_grad]\n");
    const int32_t dims = 4, n = 6, classes = 3;
    bnn_dataset *d = make_toy(n, dims, classes);
    CHECK(d != NULL);
    if (d == NULL) {
        TT_REPORT("test_grad");
    }

    bnn_train_cfg cfg;
    bnn_train_cfg_default(&cfg);
    cfg.n_classes = classes;
    cfg.n_hidden = 2;
    cfg.hidden[0] = 5;
    cfg.hidden[1] = 4;
    cfg.batch = n;
    cfg.lr = 0.0f;
    cfg.weight_decay = 0.0f;
    cfg.optimizer = 1;
    cfg.use_bn = 1;
    cfg.seed = 0xC0FFEE1234ull;

    bnn_trainer *t = bnn_trainer_new(dims, &cfg, g_err, sizeof(g_err));
    CHECK(t != NULL);
    if (t != NULL) {
        bnn_trainer_set_soft_mode(t, 1);
        CHECK_EQ_I(bnn_train_debug_backward(t, d), 0);

        const float h = 1e-3f;
        int bad = 0;
        for (int32_t layer = 0; layer < 3; ++layer) {
            const size_t blen = (size_t)bnn_export_out_dim(t, layer);
            const size_t wlen = blen * (size_t)bnn_export_in_bits(t, layer);
            bad += check_layer(t, d, layer, P_W, wlen, h);
            bad += check_layer(t, d, layer, P_B, blen, h);
            if (layer < 2) { /* 仅隐藏层有 BN 参数 */
                bad += check_layer(t, d, layer, P_GAMMA, blen, h);
                bad += check_layer(t, d, layer, P_BETA, blen, h);
            }
        }
        printf("  解析梯度与有限差分的失配参数个数: %d\n", bad);
        CHECK_EQ_I(bad, 0);
        bnn_trainer_free(t);
    }
    bnn_dataset_free(d);
    TT_REPORT("test_grad");
}
