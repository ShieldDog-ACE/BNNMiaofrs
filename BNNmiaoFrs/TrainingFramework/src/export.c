/*
 * export.c — BN 折叠与导出（供 Rust 侧序列化为 BNN1）
 *
 * 隐藏层折叠：BN(pre) = α·pre + δ
 *   α = γ / sqrt(σ²_running + ε),  δ = β − μ_running·α
 * 推理层只能表达 sign(dot + c)（c 为 int32）：
 *   α > 0 : sign(α·pre+δ) =  sign(pre + δ/α)          → c = round(δ/α)
 *   α < 0 : sign(α·pre+δ) = −sign(pre − δ/|α|)        → c = round(−δ/|α|)
 * 负 α 多出的「取反」被**精确吸收**进下一层的权重符号：
 *   a_i ← −a_i 且 W_{i+1} ← −W_{i+1} 时 pre_{i+1} 不变，
 * 故只需在打包 W_{i+1} 时对相应输入通道取反，多层可链式传播，无精度损失。
 *
 * 输出层不 BN：logits = dot + b，导出 scale=1、c=round(b)。
 */
#include "internal.h"

static void fold_params(const tr_layer *L, int32_t o, float *alpha, float *delta)
{
    if (L->use_bn) {
        const float a = L->gamma[o] / sqrtf(L->rvar[o] + TR_EPS);
        *alpha = a;
        *delta = L->beta[o] - L->rmean[o] * a;
    } else {
        *alpha = 1.0f;
        *delta = L->b[o];
    }
}

int32_t bnn_export_n_layers(const bnn_trainer *t) { return t ? t->n_layers : 0; }

int32_t bnn_export_in_bits(const bnn_trainer *t, int32_t i)
{
    if (t == NULL || i < 0 || i >= t->n_layers) {
        return -1;
    }
    return t->L[i].in;
}

int32_t bnn_export_out_dim(const bnn_trainer *t, int32_t i)
{
    if (t == NULL || i < 0 || i >= t->n_layers) {
        return -1;
    }
    return t->L[i].out;
}

int32_t bnn_export_sign_out(const bnn_trainer *t, int32_t i)
{
    if (t == NULL || i < 0 || i >= t->n_layers) {
        return -1;
    }
    return (i < t->n_layers - 1) ? 1 : 0;
}

float bnn_export_scale(const bnn_trainer *t, int32_t i)
{
    if (t == NULL || i < 0 || i >= t->n_layers) {
        return 0.0f;
    }
    /* 隐藏层 scale 对 sign 无影响；输出层训练时无 BN，logits 直接用 dot+b */
    (void)i;
    return 1.0f;
}

size_t bnn_export_weight_words(const bnn_trainer *t, int32_t i)
{
    if (t == NULL || i < 0 || i >= t->n_layers) {
        return 0;
    }
    const size_t wper = ((size_t)t->L[i].in + 63u) / 64u;
    return wper * (size_t)t->L[i].out;
}

/* 上一层输出通道 j 是否被「取反」：需要在本层打包权重时翻转该输入列的符号 */
static int in_flip(const bnn_trainer *t, int32_t i, int32_t j)
{
    if (i <= 0) {
        return 0;
    }
    const tr_layer *P = &t->L[i - 1];
    if (!P->use_bn || j >= P->out) {
        return 0;
    }
    return P->gamma[j] < 0.0f ? 1 : 0;
}

int32_t bnn_export_weights(const bnn_trainer *t, int32_t i, uint64_t *out, size_t out_len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL) {
        return -1;
    }
    const tr_layer *L = &t->L[i];
    const size_t wper = ((size_t)L->in + 63u) / 64u;
    const size_t need = wper * (size_t)L->out;
    if (out_len < need) {
        return -1;
    }
    memset(out, 0, need * sizeof(uint64_t));
    for (int32_t o = 0; o < L->out; ++o) {
        const float *row = L->w + (size_t)o * (size_t)L->in;
        uint64_t *dst = out + (size_t)o * wper;
        for (int32_t j = 0; j < L->in; ++j) {
            const int bit = (row[j] > 0.0f) != (in_flip(t, i, j) != 0);
            if (bit) {
                dst[(size_t)j >> 6] |= 1ull << (j & 63);
            }
        }
    }
    return 0;
}

int32_t bnn_export_bias(const bnn_trainer *t, int32_t i, int32_t *out, size_t out_len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL) {
        return -1;
    }
    const tr_layer *L = &t->L[i];
    if (out_len < (size_t)L->out) {
        return -1;
    }
    for (int32_t o = 0; o < L->out; ++o) {
        float alpha = 1.0f, delta = 0.0f;
        fold_params(L, o, &alpha, &delta);
        float c;
        if (alpha > 0.0f) {
            c = delta / alpha;
        } else if (alpha < 0.0f) {
            /* 负 α：输出整体取反，已由下一层权重翻转吸收，这里只折叠偏置 */
            c = -delta / (-alpha);
        } else {
            c = delta;
        }
        out[o] = (int32_t)lrintf(c);
    }
    return 0;
}

/* 负 γ 已被下一层权重翻转精确吸收，不再产生精度告警；保留接口以稳定 ABI。 */
int32_t bnn_export_warnings(const bnn_trainer *t)
{
    (void)t;
    return 0;
}

/* ------------------------------------------------------------------ */
/* 诊断访问器                                                          */
/* ------------------------------------------------------------------ */

static size_t wlen(const tr_layer *L) { return (size_t)L->out * (size_t)L->in; }

int32_t bnn_trainer_set_weights(bnn_trainer *t, int32_t i, const float *w, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || w == NULL || len < wlen(&t->L[i])) {
        return -1;
    }
    memcpy(t->L[i].w, w, wlen(&t->L[i]) * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_weights(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < wlen(&t->L[i])) {
        return -1;
    }
    memcpy(out, t->L[i].w, wlen(&t->L[i]) * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_grad_w(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < wlen(&t->L[i])) {
        return -1;
    }
    memcpy(out, t->L[i].gw, wlen(&t->L[i]) * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_grad_b(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].gb, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_set_b(bnn_trainer *t, int32_t i, const float *b, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || b == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(t->L[i].b, b, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_b(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].b, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_set_beta(bnn_trainer *t, int32_t i, const float *b, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || b == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(t->L[i].beta, b, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_set_gamma(bnn_trainer *t, int32_t i, const float *g, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || g == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(t->L[i].gamma, g, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_gamma(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].gamma, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_grad_gamma(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].ggamma, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_beta(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].beta, (size_t)t->L[i].out * sizeof(float));
    return 0;
}

int32_t bnn_trainer_get_grad_beta(const bnn_trainer *t, int32_t i, float *out, size_t len)
{
    if (t == NULL || i < 0 || i >= t->n_layers || out == NULL || len < (size_t)t->L[i].out) {
        return -1;
    }
    memcpy(out, t->L[i].gbeta, (size_t)t->L[i].out * sizeof(float));
    return 0;
}
