/*
 * internal.h — 训练框架内部结构（不对外）
 */
#ifndef BNN_TRAIN_INTERNAL_H
#define BNN_TRAIN_INTERNAL_H

#include <math.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "bnn_train.h"

#define TR_MAXL BNN_TRAIN_MAX_LAYERS
#define TR_EPS 1e-5f

typedef struct {
    int32_t in, out;

    float *w;  /* out*in 实数潜权重 */
    float *b;  /* out */
    float *gw, *gb;
    float *mw, *vw, *mb, *vb; /* Adam / momentum */

    int use_bn;
    float *gamma, *beta;
    float *ggamma, *gbeta;
    float *mg, *vg, *mbe, *vbe;
    float *rmean, *rvar; /* running 统计（推理期用） */
    float *inv;          /* 本 batch 的 1/sqrt(var+eps)，BN backward 复用 */

    /* 前向缓存（batch 维度） */
    float *pre;  /* out，BN 前 */
    float *z;    /* out，BN 后（sign 的输入） */
    float *xhat; /* out，BN 归一化值 */
    float *gpre; /* out，反向：loss 对 pre 的梯度 */
} tr_layer;

struct bnn_dataset {
    int32_t n, dims, classes;
    float *x;
    int32_t *y;
};

struct bnn_trainer {
    int32_t n_layers;
    tr_layer L[TR_MAXL];
    int32_t dims[TR_MAXL + 1]; /* 输入 + 每层输出 */

    int32_t in_dim, n_classes, batch;
    int use_bn, opt, soft_mode, act_mask;
    float lr, wd;
    int64_t step;

    float *act[TR_MAXL + 1]; /* 各阶段激活 */
    float *dact;             /* 反向临时（B*maxdim） */
    float *probs;            /* B*classes */
    float *batch_x;          /* B*in_dim */
    int32_t *labels;         /* B */
    int32_t *order;          /* 数据集下标 */
    int32_t max_dim;
};

/* rng.c */
typedef struct {
    uint64_t s;
} tr_rng;
void tr_rng_init(tr_rng *r, uint64_t seed);
uint64_t tr_rng_u64(tr_rng *r);
float tr_rng_f32(tr_rng *r);   /* [0,1) */
float tr_rng_gauss(tr_rng *r); /* N(0,1) */

void tr_err(char *err, size_t errlen, const char *fmt, ...);

#endif
