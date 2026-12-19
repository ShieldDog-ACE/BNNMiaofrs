/*
 * test_train.c — 端到端训练与导出
 *
 * 覆盖：
 *   1. xor2：单隐藏层 BNN 必须学到 100%（否则说明 STE/BN/反向有问题）
 *   2. blobs64：带噪声的线性可分问题，测试集准确率 ≥ 80%
 *   3. 导出：层维度、打包位、尾部清零、偏置有限、告警为 0
 *   4. 导出后还原成「推理语义」复评：sign(dot + bias) 的准确率与训练期相差 ≤ 2 个百分点
 *   5. 确定性：同 seed 两次训练，导出权重逐位一致
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_train.h"
#include "tinytest.h"

static char g_err[256];

static bnn_train_cfg base_cfg(int32_t classes, int32_t n_hidden, int32_t h0, int32_t h1)
{
    bnn_train_cfg c;
    bnn_train_cfg_default(&c);
    c.n_classes = classes;
    c.n_hidden = n_hidden;
    c.hidden[0] = h0;
    c.hidden[1] = h1;
    c.batch = 32;
    c.lr = 0.05f;
    c.optimizer = 1;
    c.use_bn = 1;
    c.weight_decay = 0.0f;
    c.seed = 0xABCDEF01ull;
    return c;
}

/* 用导出的打包权重按推理引擎语义复评（与 crates/bnn-core 的 engine 一致） */
static float eval_exported(bnn_trainer *t, const bnn_dataset *d)
{
    const int32_t n = bnn_dataset_len(d);
    const int32_t dims = bnn_dataset_dims(d);
    const float *x = bnn_dataset_x(d);
    const int32_t *y = bnn_dataset_y(d);
    const int32_t L = bnn_export_n_layers(t);

    int32_t correct = 0;
    int32_t max_dim = dims;
    for (int32_t l = 0; l < L; ++l) {
        if (bnn_export_out_dim(t, l) > max_dim) {
            max_dim = bnn_export_out_dim(t, l);
        }
    }
    float *act = (float *)malloc((size_t)max_dim * sizeof(float));
    float *act2 = (float *)malloc((size_t)max_dim * sizeof(float));
    uint64_t *win = (uint64_t *)malloc((size_t)((dims + 63) / 64) * 8);
    int32_t *bias = (int32_t *)malloc((size_t)max_dim * sizeof(int32_t));
    uint64_t *w = (uint64_t *)malloc(4096 * 8);
    CHECK(act && act2 && win && bias && w);

    for (int32_t s = 0; s < n; ++s) {
        const float *row = x + (size_t)s * dims;
        memcpy(act, row, (size_t)dims * sizeof(float));
        float *cur = act;
        float *nxt = act2;
        int32_t final_dim = 0;
        int32_t sign_out_last = 0;

        for (int32_t l = 0; l < L; ++l) {
            const int32_t in_bits = bnn_export_in_bits(t, l);
            const int32_t out_dim = bnn_export_out_dim(t, l);
            const size_t wper = ((size_t)in_bits + 63) / 64;
            /* 打包当前 ±1 激活 */
            memset(win, 0, wper * 8);
            for (int32_t i = 0; i < in_bits; ++i) {
                if (cur[i] > 0.0f) {
                    win[(size_t)i >> 6] |= 1ull << (i & 63);
                }
            }
            const size_t need = wper * (size_t)out_dim;
            if (bnn_export_weights(t, l, w, 4096) != 0 || need > 4096) {
                CHECK(0);
                break;
            }
            bnn_export_bias(t, l, bias, (size_t)out_dim);
            sign_out_last = bnn_export_sign_out(t, l);

            for (int32_t o = 0; o < out_dim; ++o) {
                const uint64_t *wr = w + (size_t)o * wper;
                int32_t dots = 0;
                for (size_t k = 0; k < wper; ++k) {
                    const uint64_t same = ~(win[k] ^ wr[k]);
                    dots += 2 * __builtin_popcountll(same) - 64;
                }
                /* 尾部位（in_bits 之后）在两端都为 0，需扣除多计的 +1 */
                const int32_t phantom = (int32_t)(wper * 64 - (size_t)in_bits);
                dots -= phantom;
                const int32_t acc = dots + bias[o];
                nxt[o] = (float)acc;
            }
            for (int32_t o = 0; o < out_dim; ++o) {
                nxt[o] = sign_out_last ? (nxt[o] >= 0.0f ? 1.0f : -1.0f) : (nxt[o] * bnn_export_scale(t, l));
            }
            final_dim = out_dim;
            {
                float *tmp = cur;
                cur = nxt;
                nxt = tmp;
            }
        }

        int32_t best = 0;
        for (int32_t c = 1; c < final_dim; ++c) {
            if (cur[c] > cur[best]) {
                best = c;
            }
        }
        if (best == y[s]) {
            ++correct;
        }
    }

    free(act);
    free(act2);
    free(win);
    free(bias);
    free(w);
    return n ? (float)correct / (float)n : 0.0f;
}

static void check_export(bnn_trainer *t, int32_t in_dim, int32_t n_hidden)
{
    CHECK_EQ_I(bnn_export_n_layers(t), n_hidden + 1);
    CHECK_EQ_I(bnn_export_warnings(t), 0);

    for (int32_t l = 0; l <= n_hidden; ++l) {
        const int32_t in_bits = bnn_export_in_bits(t, l);
        const int32_t out_dim = bnn_export_out_dim(t, l);
        CHECK_EQ_I(bnn_export_sign_out(t, l), l < n_hidden ? 1 : 0);
        CHECK(in_bits > 0 && out_dim > 0);
        if (l == 0) {
            CHECK_EQ_I(in_bits, in_dim);
        }

        const size_t wper = ((size_t)in_bits + 63) / 64;
        const size_t need = wper * (size_t)out_dim;
        CHECK_EQ_I((long long)bnn_export_weight_words(t, l), (long long)need);
        CHECK(need <= 4096);

        uint64_t *w = (uint64_t *)malloc(need * 8);
        int32_t *bias = (int32_t *)malloc((size_t)out_dim * 4);
        CHECK(w && bias);
        CHECK_EQ_I(bnn_export_weights(t, l, w, need), 0);
        CHECK_EQ_I(bnn_export_bias(t, l, bias, (size_t)out_dim), 0);

        /* 尾部多余位必须为 0 */
        const int32_t rem = in_bits % 64;
        if (rem != 0) {
            const uint64_t tail = w[wper - 1] >> rem;
            CHECK_EQ_I((long long)tail, 0);
        }
        /* 权重不能在整行全 1 或全 0 之外越界；仅检查偏置在合理范围 */
        for (int32_t o = 0; o < out_dim; ++o) {
            CHECK(bias[o] > -100000 && bias[o] < 100000);
        }
        free(w);
        free(bias);
    }
}

static void test_xor2(void)
{
    bnn_dataset *tr = bnn_dataset_make("xor2", 256, 0x1111ull, g_err, sizeof(g_err));
    bnn_dataset *te = bnn_dataset_make("xor2", 128, 0x2222ull, g_err, sizeof(g_err));
    CHECK(tr && te);
    if (!(tr && te)) {
        bnn_dataset_free(tr);
        bnn_dataset_free(te);
        return;
    }

    bnn_train_cfg cfg = base_cfg(2, 1, 16, 0);
    cfg.batch = 32;
    bnn_trainer *t = bnn_trainer_new(2, &cfg, g_err, sizeof(g_err));
    CHECK(t != NULL);
    if (t != NULL) {
        float last = 0.0f;
        for (int e = 0; e < 200; ++e) {
            last = bnn_trainer_step_epoch(t, tr);
            if (e % 50 == 0) {
                printf("  xor2 epoch %3d loss=%.4f train=%.3f test=%.3f\n", e, last,
                       bnn_trainer_eval(t, tr), bnn_trainer_eval(t, te));
            }
        }
        const float acc_tr = bnn_trainer_eval(t, tr);
        const float acc_te = bnn_trainer_eval(t, te);
        printf("  xor2 最终: train=%.3f test=%.3f\n", acc_tr, acc_te);
        CHECK_NEAR(acc_tr, 1.0);
        CHECK_NEAR(acc_te, 1.0);

        check_export(t, 2, 1);
        const float exported = eval_exported(t, te);
        printf("  导出后（推理语义）test=%.3f，训练期=%.3f\n", exported, acc_te);
        CHECK(exported >= acc_te - 0.02f);
        bnn_trainer_free(t);
    }
    bnn_dataset_free(tr);
    bnn_dataset_free(te);
}

static void test_blobs(void)
{
    bnn_dataset *tr = bnn_dataset_make("blobs", 1024, 0x3333ull, g_err, sizeof(g_err));
    bnn_dataset *te = bnn_dataset_make("blobs", 256, 0x4444ull, g_err, sizeof(g_err));
    CHECK(tr && te);
    if (!(tr && te)) {
        bnn_dataset_free(tr);
        bnn_dataset_free(te);
        return;
    }

    /* 实测：该问题 BN 反而有害（sign 前的批统计把 |z| 压到 1 附近，STE 掩码大量置零），
       故关闭 BN、加宽单隐藏层、降低学习率。 */
    bnn_train_cfg cfg = base_cfg(2, 1, 128, 0);
    cfg.use_bn = 0;
    cfg.batch = 64;
    cfg.lr = 0.01f;
    bnn_trainer *t = bnn_trainer_new(64, &cfg, g_err, sizeof(g_err));
    CHECK(t != NULL);
    if (t != NULL) {
        for (int e = 0; e < 200; ++e) {
            const float loss = bnn_trainer_step_epoch(t, tr);
            if (e % 50 == 0) {
                printf("  blobs epoch %3d loss=%.4f train=%.3f test=%.3f\n", e, loss,
                       bnn_trainer_eval(t, tr), bnn_trainer_eval(t, te));
            }
        }
        const float acc_te = bnn_trainer_eval(t, te);
        printf("  blobs 最终: test=%.3f\n", acc_te);
        CHECK(acc_te >= 0.80f);
        check_export(t, 64, 1);
        const float exported = eval_exported(t, te);
        printf("  导出后 test=%.3f\n", exported);
        CHECK(exported >= acc_te - 0.02f);
        bnn_trainer_free(t);
    }
    bnn_dataset_free(tr);
    bnn_dataset_free(te);
}

static void test_determinism(void)
{
    bnn_dataset *tr = bnn_dataset_make("xor2", 128, 0x5555ull, g_err, sizeof(g_err));
    CHECK(tr != NULL);
    if (tr == NULL) {
        return;
    }
    bnn_train_cfg cfg = base_cfg(2, 1, 12, 0);
    cfg.batch = 16;

    uint64_t w_a[64], w_b[64];
    float acc[2];
    for (int run = 0; run < 2; ++run) {
        bnn_trainer *t = bnn_trainer_new(2, &cfg, g_err, sizeof(g_err));
        CHECK(t != NULL);
        if (t == NULL) {
            bnn_dataset_free(tr);
            return;
        }
        for (int e = 0; e < 30; ++e) {
            bnn_trainer_step_epoch(t, tr);
        }
        uint64_t *dst = run == 0 ? w_a : w_b;
        memset(dst, 0, sizeof(w_a));
        CHECK_EQ_I(bnn_export_weights(t, 0, dst, 16), 0);
        acc[run] = bnn_trainer_eval(t, tr);
        bnn_trainer_free(t);
    }
    CHECK(memcmp(w_a, w_b, 16 * 8) == 0);
    CHECK_NEAR(acc[0], acc[1]);
    bnn_dataset_free(tr);
}

int main(void)
{
    printf("[test_train]\n");
    test_xor2();
    test_blobs();
    test_determinism();
    TT_REPORT("test_train");
}
