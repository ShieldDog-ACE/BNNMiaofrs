/*
 * net.c — 训练器：前向 / 反向（STE）/ 优化器 / 评估
 *
 * 前向（隐藏层 i < L-1）：
 *   pre_i = a_{i-1} · sign(W_i)^T + b_i
 *   z_i   = BN_i(pre_i)                    （use_bn=1，训练期用 batch 统计）
 *   a_i   = sign(z_i)
 * 输出层：logits = pre_{L-1}（不 BN、不 sign），loss = softmax 交叉熵。
 *
 * 反向：
 *   dW_i = mask(W_i) ⊙ (dpre_i^T · a_{i-1})      mask=1 if |W|≤1 else 0
 *   dz_i = da_i ⊙ m(z_i)                         m=1 if |z|≤1 else 0
 *   BN 反向给出 dpre，未启用时 dpre=dz。
 *
 * soft_mode（仅梯度校验）：前向改用实数 W 与 tanh 激活，反向用 1−z²。
 * 这样损失对参数处处可微，可与有限差分逐参数比对；训练的默认路径仍是 sign+STE。
 */
#include "internal.h"
#include <stdlib.h>

/* ------------------------------------------------------------------ */
/* 配置与生命周期                                                      */
/* ------------------------------------------------------------------ */

void bnn_train_cfg_default(bnn_train_cfg *cfg)
{
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->n_classes = 2;
    cfg->hidden[0] = 16;
    cfg->hidden[1] = 8;
    cfg->n_hidden = 2;
    cfg->batch = 32;
    cfg->lr = 0.03f;
    cfg->weight_decay = 0.0f;
    cfg->optimizer = 1; /* Adam */
    cfg->use_bn = 1;
    cfg->act_mask = 1;
    cfg->seed = 0x5EEDBEEF12345678ull;
}

static void *zalloc(size_t n, size_t sz)
{
    void *p = calloc(n == 0 ? 1 : n, sz);
    return p;
}

static void free_layer(tr_layer *L)
{
    free(L->w);
    free(L->b);
    free(L->gw);
    free(L->gb);
    free(L->mw);
    free(L->vw);
    free(L->mb);
    free(L->vb);
    free(L->gamma);
    free(L->beta);
    free(L->ggamma);
    free(L->gbeta);
    free(L->mg);
    free(L->vg);
    free(L->mbe);
    free(L->vbe);
    free(L->rmean);
    free(L->rvar);
    free(L->inv);
    free(L->pre);
    free(L->z);
    free(L->xhat);
    free(L->gpre);
    memset(L, 0, sizeof(*L));
}

static int init_layer(tr_layer *L, int32_t in, int32_t out, int32_t B, int use_bn, tr_rng *rng)
{
    memset(L, 0, sizeof(*L));
    L->in = in;
    L->out = out;
    L->use_bn = use_bn;

    const size_t nw = (size_t)out * (size_t)in;
    const size_t nb = (size_t)out;

    L->w = (float *)zalloc(nw, sizeof(float));
    L->gw = (float *)zalloc(nw, sizeof(float));
    L->mw = (float *)zalloc(nw, sizeof(float));
    L->vw = (float *)zalloc(nw, sizeof(float));
    L->b = (float *)zalloc(nb, sizeof(float));
    L->gb = (float *)zalloc(nb, sizeof(float));
    L->mb = (float *)zalloc(nb, sizeof(float));
    L->vb = (float *)zalloc(nb, sizeof(float));
    L->gamma = (float *)zalloc(nb, sizeof(float));
    L->beta = (float *)zalloc(nb, sizeof(float));
    L->ggamma = (float *)zalloc(nb, sizeof(float));
    L->gbeta = (float *)zalloc(nb, sizeof(float));
    L->mg = (float *)zalloc(nb, sizeof(float));
    L->vg = (float *)zalloc(nb, sizeof(float));
    L->mbe = (float *)zalloc(nb, sizeof(float));
    L->vbe = (float *)zalloc(nb, sizeof(float));
    L->rmean = (float *)zalloc(nb, sizeof(float));
    L->rvar = (float *)zalloc(nb, sizeof(float));
    L->inv = (float *)zalloc(nb, sizeof(float));
    L->pre = (float *)zalloc((size_t)B * nb, sizeof(float));
    L->z = (float *)zalloc((size_t)B * nb, sizeof(float));
    L->xhat = (float *)zalloc((size_t)B * nb, sizeof(float));
    L->gpre = (float *)zalloc((size_t)B * nb, sizeof(float));

    if (!L->w || !L->gw || !L->mw || !L->vw || !L->b || !L->gb || !L->mb || !L->vb ||
        !L->gamma || !L->beta || !L->ggamma || !L->gbeta || !L->mg || !L->vg || !L->mbe ||
        !L->vbe || !L->rmean || !L->rvar || !L->inv || !L->pre || !L->z || !L->xhat ||
        !L->gpre) {
        free_layer(L);
        return 0;
    }

    for (size_t k = 0; k < nw; ++k) {
        L->w[k] = tr_rng_f32(rng) - 0.5f; /* U(-0.5, 0.5)：初始 |W|<1，STE 掩码全开 */
    }
    for (size_t k = 0; k < nb; ++k) {
        L->gamma[k] = 1.0f;
        L->beta[k] = 0.0f;
        L->rmean[k] = 0.0f;
        L->rvar[k] = 1.0f;
    }
    return 1;
}

bnn_trainer *bnn_trainer_new(int32_t in_dim, const bnn_train_cfg *cfg, char *err, size_t errlen)
{
    if (cfg == NULL || in_dim <= 0 || cfg->n_classes < 2 || cfg->n_hidden < 0 ||
        cfg->n_hidden > BNN_TRAIN_MAX_HIDDEN) {
        tr_err(err, errlen, "trainer: 参数非法");
        return NULL;
    }
    for (int32_t i = 0; i < cfg->n_hidden; ++i) {
        if (cfg->hidden[i] <= 0) {
            tr_err(err, errlen, "trainer: 第 %d 个隐藏层宽度非法", i);
            return NULL;
        }
    }

    bnn_trainer *t = (bnn_trainer *)zalloc(1, sizeof(bnn_trainer));
    if (t == NULL) {
        tr_err(err, errlen, "trainer: 分配失败");
        return NULL;
    }

    t->n_layers = cfg->n_hidden + 1;
    t->in_dim = in_dim;
    t->n_classes = cfg->n_classes;
    t->batch = cfg->batch > 0 ? cfg->batch : 32;
    t->use_bn = cfg->use_bn ? 1 : 0;
    t->act_mask = cfg->act_mask != 0 ? 1 : 0;
    t->opt = cfg->optimizer == 0 ? 0 : 1;
    t->lr = cfg->lr > 0.0f ? cfg->lr : 0.01f;
    t->wd = cfg->weight_decay;
    t->step = 0;
    t->soft_mode = 0;

    t->dims[0] = in_dim;
    for (int32_t i = 0; i < cfg->n_hidden; ++i) {
        t->dims[i + 1] = cfg->hidden[i];
    }
    t->dims[t->n_layers] = cfg->n_classes;

    t->max_dim = in_dim;
    for (int32_t i = 1; i <= t->n_layers; ++i) {
        if (t->dims[i] > t->max_dim) {
            t->max_dim = t->dims[i];
        }
    }

    tr_rng rng;
    tr_rng_init(&rng, cfg->seed);

    for (int32_t i = 0; i < t->n_layers; ++i) {
        const int bn = (i < t->n_layers - 1) ? t->use_bn : 0;
        if (!init_layer(&t->L[i], t->dims[i], t->dims[i + 1], t->batch, bn, &rng)) {
            for (int32_t k = 0; k < i; ++k) {
                free_layer(&t->L[k]);
            }
            free(t);
            tr_err(err, errlen, "trainer: 层分配失败");
            return NULL;
        }
    }

    t->act[0] = NULL; /* 输入直接由 batch_x 承担，避免复制 */
    for (int32_t k = 1; k <= t->n_layers; ++k) {
        t->act[k] = (float *)zalloc((size_t)t->batch * (size_t)t->dims[k], sizeof(float));
        if (t->act[k] == NULL) {
            bnn_trainer_free(t);
            tr_err(err, errlen, "trainer: 激活缓冲分配失败");
            return NULL;
        }
    }
    t->dact = (float *)zalloc((size_t)t->batch * (size_t)t->max_dim, sizeof(float));
    t->probs = (float *)zalloc((size_t)t->batch * (size_t)t->n_classes, sizeof(float));
    t->batch_x = (float *)zalloc((size_t)t->batch * (size_t)t->in_dim, sizeof(float));
    t->labels = (int32_t *)zalloc((size_t)t->batch, sizeof(int32_t));
    if (!t->dact || !t->probs || !t->batch_x || !t->labels) {
        bnn_trainer_free(t);
        tr_err(err, errlen, "trainer: 工作区分配失败");
        return NULL;
    }
    return t;
}

void bnn_trainer_free(bnn_trainer *t)
{
    if (t == NULL) {
        return;
    }
    for (int32_t i = 0; i < t->n_layers; ++i) {
        free_layer(&t->L[i]);
    }
    for (int32_t k = 0; k <= t->n_layers; ++k) {
        free(t->act[k]);
    }
    free(t->dact);
    free(t->probs);
    free(t->batch_x);
    free(t->labels);
    free(t->order);
    free(t);
}

/* ------------------------------------------------------------------ */
/* 前向                                                                */
/* ------------------------------------------------------------------ */

static void fc_forward(const tr_layer *L, const float *a, int32_t B, int soft, float *pre)
{
    const int32_t in = L->in, out = L->out;
    for (int32_t b = 0; b < B; ++b) {
        const float *ab = a + (size_t)b * (size_t)in;
        float *pb = pre + (size_t)b * (size_t)out;
        for (int32_t o = 0; o < out; ++o) {
            const float *wo = L->w + (size_t)o * (size_t)in;
            float s = L->b[o];
            if (soft) {
                for (int32_t i = 0; i < in; ++i) {
                    s += wo[i] * ab[i];
                }
            } else {
                for (int32_t i = 0; i < in; ++i) {
                    s += (wo[i] > 0.0f ? 1.0f : -1.0f) * ab[i];
                }
            }
            pb[o] = s;
        }
    }
}

static void bn_forward(tr_layer *L, int32_t B, int train)
{
    const int32_t out = L->out;
    if (!train) {
        for (int32_t o = 0; o < out; ++o) {
            const float inv = 1.0f / sqrtf(L->rvar[o] + TR_EPS);
            for (int32_t b = 0; b < B; ++b) {
                const size_t k = (size_t)b * (size_t)out + (size_t)o;
                const float xh = (L->pre[k] - L->rmean[o]) * inv;
                L->z[k] = L->gamma[o] * xh + L->beta[o];
            }
        }
        return;
    }
    for (int32_t o = 0; o < out; ++o) {
        float mean = 0.0f;
        for (int32_t b = 0; b < B; ++b) {
            mean += L->pre[(size_t)b * (size_t)out + (size_t)o];
        }
        mean /= (float)B;
        float var = 0.0f;
        for (int32_t b = 0; b < B; ++b) {
            const float d = L->pre[(size_t)b * (size_t)out + (size_t)o] - mean;
            var += d * d;
        }
        var /= (float)B;
        const float inv = 1.0f / sqrtf(var + TR_EPS);
        L->inv[o] = inv;
        for (int32_t b = 0; b < B; ++b) {
            const size_t k = (size_t)b * (size_t)out + (size_t)o;
            const float xh = (L->pre[k] - mean) * inv;
            L->xhat[k] = xh;
            L->z[k] = L->gamma[o] * xh + L->beta[o];
        }
        L->rmean[o] = 0.9f * L->rmean[o] + 0.1f * mean;
        L->rvar[o] = 0.9f * L->rvar[o] + 0.1f * var;
    }
}

static void act_forward(const tr_layer *L, int32_t B, int soft, float *a)
{
    const size_t n = (size_t)B * (size_t)L->out;
    if (soft) {
        for (size_t k = 0; k < n; ++k) {
            a[k] = tanhf(L->z[k]);
        }
    } else {
        for (size_t k = 0; k < n; ++k) {
            a[k] = L->z[k] > 0.0f ? 1.0f : -1.0f;
        }
    }
}

static float softmax_ce(const float *logits, const int32_t *y, int32_t B, int32_t C,
                        float *probs)
{
    float loss = 0.0f;
    for (int32_t b = 0; b < B; ++b) {
        const float *lb = logits + (size_t)b * (size_t)C;
        float mx = lb[0];
        for (int32_t c = 1; c < C; ++c) {
            if (lb[c] > mx) {
                mx = lb[c];
            }
        }
        float sum = 0.0f;
        float *pb = probs + (size_t)b * (size_t)C;
        for (int32_t c = 0; c < C; ++c) {
            const float e = expf(lb[c] - mx);
            pb[c] = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int32_t c = 0; c < C; ++c) {
            pb[c] *= inv;
        }
        const float p = pb[y[b]];
        loss -= logf(p > 1e-12f ? p : 1e-12f);
    }
    return loss / (float)B;
}

/* 用 batch_x / labels 跑一次前向，返回 loss。 */
static float net_forward(bnn_trainer *t, int32_t B, int train)
{
    const float *cur = t->batch_x;
    for (int32_t i = 0; i < t->n_layers; ++i) {
        tr_layer *L = &t->L[i];
        fc_forward(L, cur, B, t->soft_mode, L->pre);
        if (L->use_bn) {
            bn_forward(L, B, train);
        } else {
            memcpy(L->z, L->pre, (size_t)B * (size_t)L->out * sizeof(float));
        }
        if (i + 1 < t->n_layers) {
            act_forward(L, B, t->soft_mode, t->act[i + 1]);
            cur = t->act[i + 1];
        } else {
            cur = L->z;
        }
    }
    return softmax_ce(cur, t->labels, B, t->n_classes, t->probs);
}

/* ------------------------------------------------------------------ */
/* 反向                                                                */
/* ------------------------------------------------------------------ */

static void fc_backward(tr_layer *L, const float *g, const float *a, int32_t B)
{
    const int32_t in = L->in, out = L->out;
    memset(L->gw, 0, (size_t)out * (size_t)in * sizeof(float));
    memset(L->gb, 0, (size_t)out * sizeof(float));
    for (int32_t b = 0; b < B; ++b) {
        const float *gb_ = g + (size_t)b * (size_t)out;
        const float *ab = a + (size_t)b * (size_t)in;
        for (int32_t o = 0; o < out; ++o) {
            const float go = gb_[o];
            float *gwo = L->gw + (size_t)o * (size_t)in;
            for (int32_t i = 0; i < in; ++i) {
                gwo[i] += go * ab[i];
            }
            L->gb[o] += go;
        }
    }
}

/* dact = gpre · W（soft 模式用实数权重，否则用 sign(W)） */
static void fc_backward_act(const tr_layer *L, const float *g, float *dact, int32_t B, int soft)
{
    const int32_t in = L->in, out = L->out;
    memset(dact, 0, (size_t)B * (size_t)in * sizeof(float));
    for (int32_t b = 0; b < B; ++b) {
        const float *gb_ = g + (size_t)b * (size_t)out;
        float *da = dact + (size_t)b * (size_t)in;
        for (int32_t o = 0; o < out; ++o) {
            const float go = gb_[o];
            const float *wo = L->w + (size_t)o * (size_t)in;
            for (int32_t i = 0; i < in; ++i) {
                da[i] += go * (soft ? wo[i] : (wo[i] > 0.0f ? 1.0f : -1.0f));
            }
        }
    }
}

static void bn_backward(tr_layer *L, const float *dz, int32_t B, float *dpre)
{
    const int32_t out = L->out;
    for (int32_t o = 0; o < out; ++o) {
        float dgamma = 0.0f, dbeta = 0.0f;
        float sdxh = 0.0f, sdxh_xh = 0.0f;
        for (int32_t b = 0; b < B; ++b) {
            const size_t k = (size_t)b * (size_t)out + (size_t)o;
            const float gz = dz[k];
            const float xh = L->xhat[k];
            dgamma += gz * xh;
            dbeta += gz;
            const float dxh = gz * L->gamma[o];
            sdxh += dxh;
            sdxh_xh += dxh * xh;
        }
        L->ggamma[o] = dgamma;
        L->gbeta[o] = dbeta;

        const float inv = L->inv[o];
        const float invB = inv / (float)B;
        for (int32_t b = 0; b < B; ++b) {
            const size_t k = (size_t)b * (size_t)out + (size_t)o;
            const float dxh = dz[k] * L->gamma[o];
            dpre[k] = invB * ((float)B * dxh - sdxh - L->xhat[k] * sdxh_xh);
        }
    }
}

static void net_backward(bnn_trainer *t, int32_t B)
{
    const int32_t last = t->n_layers - 1;

    /* dlogits = (probs − onehot)/B */
    tr_layer *L = &t->L[last];
    for (int32_t b = 0; b < B; ++b) {
        for (int32_t c = 0; c < t->n_classes; ++c) {
            const size_t k = (size_t)b * (size_t)t->n_classes + (size_t)c;
            float g = t->probs[k] - (c == t->labels[b] ? 1.0f : 0.0f);
            L->gpre[k] = g / (float)B;
        }
    }

    for (int32_t i = last; i >= 0; --i) {
        L = &t->L[i];
        const float *ain = (i == 0) ? t->batch_x : t->act[i];
        fc_backward(L, L->gpre, ain, B);
        if (i == 0) {
            break;
        }
        fc_backward_act(L, L->gpre, t->dact, B, t->soft_mode);

        /* 穿过上一层的激活函数 */
        tr_layer *P = &t->L[i - 1];
        const size_t n = (size_t)B * (size_t)P->out;
        if (t->soft_mode) {
            /* a = tanh(z) ⇒ da/dz = 1 − tanh(z)²（注意不是 1 − z²） */
            for (size_t k = 0; k < n; ++k) {
                const float th = tanhf(P->z[k]);
                t->dact[k] *= (1.0f - th * th);
            }
        } else if (t->act_mask) {
            for (size_t k = 0; k < n; ++k) {
                if (!(P->z[k] <= 1.0f && P->z[k] >= -1.0f)) {
                    t->dact[k] = 0.0f;
                }
            }
        } /* else：恒等 STE，dz = da 原样回传 */
        if (P->use_bn) {
            bn_backward(P, t->dact, B, P->gpre);
        } else {
            memcpy(P->gpre, t->dact, n * sizeof(float));
        }
    }
}

/* ------------------------------------------------------------------ */
/* 优化器                                                              */
/* ------------------------------------------------------------------ */

static void update_vec(float *p, const float *g, float *m, float *v, int opt, float lr,
                       int64_t step, int32_t n)
{
    const float b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
    if (opt == 1) {
        const float bc1 = 1.0f - powf(b1, (float)step);
        const float bc2 = 1.0f - powf(b2, (float)step);
        for (int32_t k = 0; k < n; ++k) {
            m[k] = b1 * m[k] + (1.0f - b1) * g[k];
            v[k] = b2 * v[k] + (1.0f - b2) * g[k] * g[k];
            const float mh = m[k] / bc1;
            const float vh = v[k] / bc2;
            p[k] -= lr * mh / (sqrtf(vh) + eps);
        }
    } else {
        for (int32_t k = 0; k < n; ++k) {
            m[k] = 0.9f * m[k] + g[k];
            p[k] -= lr * m[k];
        }
    }
}

static void net_update(bnn_trainer *t)
{
    t->step += 1;
    for (int32_t i = 0; i < t->n_layers; ++i) {
        tr_layer *L = &t->L[i];
        const size_t nw = (size_t)L->out * (size_t)L->in;

        /* 权重：STE 掩码 + 权重衰减 + 裁剪 */
        for (size_t k = 0; k < nw; ++k) {
            float g = L->gw[k];
            if (L->w[k] > 1.0f || L->w[k] < -1.0f) {
                g = 0.0f;
            }
            if (t->wd != 0.0f) {
                g += t->wd * L->w[k];
            }
            L->gw[k] = g;
        }
        update_vec(L->w, L->gw, L->mw, L->vw, t->opt, t->lr, t->step, (int32_t)nw);
        for (size_t k = 0; k < nw; ++k) {
            if (L->w[k] > 1.0f) {
                L->w[k] = 1.0f;
            } else if (L->w[k] < -1.0f) {
                L->w[k] = -1.0f;
            }
        }

        update_vec(L->b, L->gb, L->mb, L->vb, t->opt, t->lr, t->step, L->out);
        if (L->use_bn) {
            update_vec(L->gamma, L->ggamma, L->mg, L->vg, t->opt, t->lr, t->step, L->out);
            update_vec(L->beta, L->gbeta, L->mbe, L->vbe, t->opt, t->lr, t->step, L->out);
        }
    }
}

/* ------------------------------------------------------------------ */
/* 数据集遍历                                                          */
/* ------------------------------------------------------------------ */

static int gather(bnn_trainer *t, const bnn_dataset *d, const int32_t *order, int32_t start,
                  int32_t B)
{
    for (int32_t b = 0; b < B; ++b) {
        const int32_t idx = order == NULL ? start + b : order[start + b];
        memcpy(t->batch_x + (size_t)b * (size_t)t->in_dim,
               d->x + (size_t)idx * (size_t)d->dims, (size_t)t->in_dim * sizeof(float));
        t->labels[b] = d->y[idx];
    }
    return 1;
}

float bnn_trainer_step_epoch(bnn_trainer *t, const bnn_dataset *d)
{
    if (t == NULL || d == NULL || d->dims != t->in_dim || d->classes != t->n_classes) {
        return -1.0f;
    }
    if (t->order == NULL) {
        t->order = (int32_t *)malloc((size_t)d->n * sizeof(int32_t));
        if (t->order == NULL) {
            return -1.0f;
        }
    }
    for (int32_t i = 0; i < d->n; ++i) {
        t->order[i] = i;
    }
    /* Fisher-Yates 乱序（确定性：复用第 step 轮作为种子扰动） */
    uint64_t s = 0x9E3779B97F4A7C15ull ^ ((uint64_t)t->step << 17);
    for (int32_t i = d->n - 1; i > 0; --i) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const int32_t j = (int32_t)((s * 2685821657736338717ull) % (uint64_t)(i + 1));
        const int32_t tmp = t->order[i];
        t->order[i] = t->order[j];
        t->order[j] = tmp;
    }

    float total = 0.0f;
    int32_t seen = 0;
    for (int32_t start = 0; start < d->n; start += t->batch) {
        int32_t B = d->n - start;
        if (B > t->batch) {
            B = t->batch;
        }
        gather(t, d, t->order, start, B);
        const float loss = net_forward(t, B, 1);
        net_backward(t, B);
        net_update(t);
        total += loss * (float)B;
        seen += B;
    }
    return seen > 0 ? total / (float)seen : -1.0f;
}

float bnn_trainer_eval(bnn_trainer *t, const bnn_dataset *d)
{
    if (t == NULL || d == NULL || d->dims != t->in_dim || d->classes != t->n_classes) {
        return -1.0f;
    }
    int32_t correct = 0;
    for (int32_t start = 0; start < d->n; start += t->batch) {
        int32_t B = d->n - start;
        if (B > t->batch) {
            B = t->batch;
        }
        gather(t, d, NULL, start, B);
        (void)net_forward(t, B, 0);
        for (int32_t b = 0; b < B; ++b) {
            int32_t best = 0;
            for (int32_t c = 1; c < t->n_classes; ++c) {
                if (t->probs[(size_t)b * (size_t)t->n_classes + (size_t)c] >
                    t->probs[(size_t)b * (size_t)t->n_classes + (size_t)best]) {
                    best = c;
                }
            }
            if (best == t->labels[b]) {
                ++correct;
            }
        }
    }
    return (float)correct / (float)d->n;
}

float bnn_trainer_loss(bnn_trainer *t, const bnn_dataset *d)
{
    if (t == NULL || d == NULL || d->dims != t->in_dim || d->classes != t->n_classes ||
        d->n > t->batch) {
        return -1.0f;
    }
    gather(t, d, NULL, 0, d->n);
    return net_forward(t, d->n, 1);
}

int32_t bnn_train_debug_backward(bnn_trainer *t, const bnn_dataset *d)
{
    if (t == NULL || d == NULL || d->n > t->batch || d->dims != t->in_dim) {
        return -1;
    }
    gather(t, d, NULL, 0, d->n);
    (void)net_forward(t, d->n, 1);
    net_backward(t, d->n);
    return 0;
}

/* 测试用：开启 soft 模式（tanh + 实数权重），仅供有限差分梯度校验 */
void bnn_trainer_set_soft_mode(bnn_trainer *t, int32_t on)
{
    if (t != NULL) {
        t->soft_mode = on ? 1 : 0;
    }
}
