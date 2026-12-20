/*
 * graph.c — 图构建、形状/布局校验与顺序执行
 *
 * 状态机
 *   每个层的输入状态只可能是两种之一：
 *     BNN_ST_BITS : 打包位（二值激活），布局 LINEAR 或 CHANNEL_GROUPED
 *     BNN_ST_I32  : 整数激活（尚未二值化），形状 (C,H,W)
 *   添加层时按 kind 校验当前状态，并推导输出状态；不合法立即报错并回滚。
 *
 * 输入位布局
 *   第一层为 DENSE  → 输入按线性布局打包（与 Rust 侧 .bnn 模型一致）
 *   第一层为 CONV2D/MAXPOOL → 输入按通道分组布局打包
 */
#include <stdio.h>
#include <stdlib.h>

#include "internal.h"

typedef bnn_state_t state_t;

/* 结构体定义见 internal.h（model_io.c 需要直接读写层数组） */

/* ------------------------------------------------------------------ */
/* 生命周期                                                            */
/* ------------------------------------------------------------------ */

bnn_graph *bnn_graph_new(bnn_shape input, char *err, size_t errlen)
{
    if (bnn_shape_count(input) == 0) {
        bnn_set_err(err, errlen, "输入形状非法: c=%d h=%d w=%d", input.c, input.h, input.w);
        return NULL;
    }
    bnn_graph *g = (bnn_graph *)calloc(1, sizeof(bnn_graph));
    if (g == NULL) {
        bnn_set_err(err, errlen, "内存分配失败");
        return NULL;
    }
    g->input = input;
    g->cur = input;
    g->cur_state = BNN_ST_BITS;
    g->cur_layout = -1;
    g->out = input;
    g->out_binary = 1;
    g->out_layout = BNN_LAYOUT_LINEAR;
    return g;
}

void bnn_graph_free(bnn_graph *g)
{
    if (g == NULL) {
        return;
    }
    for (int i = 0; i < g->n_layers; ++i) {
        free(g->layers[i].weights);
        free(g->layers[i].bias);
    }
    free(g->layers);
    free(g);
}

int bnn_graph_n_layers(const bnn_graph *g) { return g ? g->n_layers : 0; }

const bnn_layer *bnn_graph_layer(const bnn_graph *g, int idx)
{
    if (g == NULL || idx < 0 || idx >= g->n_layers) {
        return NULL;
    }
    return &g->layers[idx];
}

bnn_shape bnn_graph_input_shape(const bnn_graph *g)
{
    bnn_shape z = {0, 0, 0};
    return g ? g->input : z;
}

bnn_shape bnn_graph_output_shape(const bnn_graph *g)
{
    bnn_shape z = {0, 0, 0};
    return g ? g->out : z;
}

size_t bnn_graph_output_dim(const bnn_graph *g)
{
    return g ? bnn_shape_count(g->out) : 0;
}

/* ------------------------------------------------------------------ */
/* 内部：追加层                                                        */
/* ------------------------------------------------------------------ */

static bnn_layer *append_layer(bnn_graph *g, bnn_layer_kind kind, const char *name,
                              char *err, size_t errlen)
{
    if (g->n_layers == g->cap) {
        const int ncap = g->cap == 0 ? 8 : g->cap * 2;
        bnn_layer *nl = (bnn_layer *)realloc(g->layers, (size_t)ncap * sizeof(bnn_layer));
        if (nl == NULL) {
            bnn_set_err(err, errlen, "层数组扩容失败");
            return NULL;
        }
        g->layers = nl;
        g->cap = ncap;
    }
    bnn_layer *L = &g->layers[g->n_layers];
    memset(L, 0, sizeof(*L));
    if (name != NULL) {
        snprintf(L->name, sizeof(L->name), "%s", name);
    } else {
        snprintf(L->name, sizeof(L->name), "%s_%d", bnn_layer_kind_str(kind), g->n_layers);
    }
    L->kind = kind;
    g->n_layers += 1;
    return L;
}

static const char *layout_str(int layout)
{
    return layout == BNN_LAYOUT_LINEAR ? "linear" : "channel-grouped";
}

const char *bnn_layer_kind_str(bnn_layer_kind k)
{
    switch (k) {
    case BNN_LAYER_DENSE:
        return "dense";
    case BNN_LAYER_CONV2D:
        return "conv2d";
    case BNN_LAYER_MAXPOOL:
        return "maxpool";
    case BNN_LAYER_BINARIZE:
        return "binarize";
    case BNN_LAYER_FLATTEN:
        return "flatten";
    default:
        return "unknown";
    }
}

/* ------------------------------------------------------------------ */
/* 添加层                                                              */
/* ------------------------------------------------------------------ */

bnn_status bnn_graph_add_dense(bnn_graph *g, const char *name,
                              int32_t in_bits, int32_t out_dim,
                              const uint64_t *weights, size_t weights_len,
                              const int32_t *bias, int32_t bias_len,
                              float scale, int sign_out,
                              char *err, size_t errlen)
{
    if (g == NULL || in_bits <= 0 || out_dim <= 0 || weights == NULL) {
        bnn_set_err(err, errlen, "dense: 参数非法");
        return BNN_ERR_ARG;
    }
    const size_t need = bnn_words((size_t)in_bits) * (size_t)out_dim;
    if (weights_len < need) {
        bnn_set_err(err, errlen, "dense: 权重不足，需 %zu 个 u64，实得 %zu", need, weights_len);
        return BNN_ERR_DIM;
    }
    if (bias != NULL && bias_len != 0 && bias_len != out_dim) {
        bnn_set_err(err, errlen, "dense: bias 长度 %d 与 out_dim %d 不符", bias_len, out_dim);
        return BNN_ERR_DIM;
    }

    /* 输入布局：第一层定向为线性；其后必须是线性位激活 */
    if (g->cur_layout < 0) {
        g->cur_layout = BNN_LAYOUT_LINEAR;
    }
    if (g->cur_state != BNN_ST_BITS || g->cur_layout != BNN_LAYOUT_LINEAR) {
        bnn_set_err(err, errlen, "dense: 需要线性位的二值输入，当前为 %s/%s",
                    layout_str(g->cur_layout), g->cur_state == BNN_ST_BITS ? "bits" : "i32");
        return BNN_ERR_LAYOUT;
    }
    const size_t cur_count = bnn_shape_count(g->cur);
    if ((size_t)in_bits != cur_count) {
        bnn_set_err(err, errlen, "dense: in_bits=%d 与上一层输出 %zu 不符", in_bits, cur_count);
        return BNN_ERR_DIM;
    }

    bnn_layer *L = append_layer(g, BNN_LAYER_DENSE, name, err, errlen);
    if (L == NULL) {
        return BNN_ERR_NOMEM;
    }
    L->weights = (uint64_t *)malloc(need * sizeof(uint64_t));
    if (L->weights == NULL) {
        g->n_layers -= 1;
        bnn_set_err(err, errlen, "dense: 权重分配失败");
        return BNN_ERR_NOMEM;
    }
    memcpy(L->weights, weights, need * sizeof(uint64_t));
    L->weights_len = need;

    if (bias != NULL && bias_len > 0) {
        L->bias = (int32_t *)malloc((size_t)bias_len * sizeof(int32_t));
        if (L->bias == NULL) {
            free(L->weights);
            g->n_layers -= 1;
            bnn_set_err(err, errlen, "dense: bias 分配失败");
            return BNN_ERR_NOMEM;
        }
        memcpy(L->bias, bias, (size_t)bias_len * sizeof(int32_t));
        L->bias_len = bias_len;
    }
    L->scale = scale;
    L->sign_out = sign_out ? 1 : 0;
    L->in = g->cur;
    L->out.c = out_dim;
    L->out.h = 1;
    L->out.w = 1;

    g->cur = L->out;
    g->cur_state = L->sign_out ? BNN_ST_BITS : BNN_ST_I32;
    g->out = L->out;
    g->out_binary = L->sign_out;
    g->out_layout = BNN_LAYOUT_LINEAR;
    return BNN_OK;
}

bnn_status bnn_graph_add_conv2d(bnn_graph *g, const char *name,
                               int32_t in_c, int32_t in_h, int32_t in_w,
                               int32_t out_c, int32_t kh, int32_t kw,
                               int32_t sh, int32_t sw, int32_t pad,
                               const uint64_t *weights, size_t weights_len,
                               const int32_t *bias, int32_t bias_len,
                               float scale, int sign_out,
                               char *err, size_t errlen)
{
    if (g == NULL || in_c <= 0 || in_h <= 0 || in_w <= 0 || out_c <= 0 ||
        kh <= 0 || kw <= 0 || sh <= 0 || sw <= 0 || pad < 0 || weights == NULL) {
        bnn_set_err(err, errlen, "conv2d: 参数非法");
        return BNN_ERR_ARG;
    }
    const int32_t oh = (in_h + 2 * pad - kh) / sh + 1;
    const int32_t ow = (in_w + 2 * pad - kw) / sw + 1;
    if (oh <= 0 || ow <= 0) {
        bnn_set_err(err, errlen, "conv2d: 输出尺寸非法 (%d,%d)", oh, ow);
        return BNN_ERR_ARG;
    }
    const int32_t cg = (in_c + 63) / 64;
    const size_t need = (size_t)out_c * (size_t)kh * (size_t)kw * (size_t)cg;
    if (weights_len < need) {
        bnn_set_err(err, errlen, "conv2d: 权重不足，需 %zu 个 u64，实得 %zu", need, weights_len);
        return BNN_ERR_DIM;
    }
    if (bias != NULL && bias_len != 0 && bias_len != out_c) {
        bnn_set_err(err, errlen, "conv2d: bias 长度 %d 与 out_c %d 不符", bias_len, out_c);
        return BNN_ERR_DIM;
    }

    if (g->cur_layout < 0) {
        g->cur_layout = BNN_LAYOUT_CHANNEL_GROUPED;
    }
    if (g->cur_state != BNN_ST_BITS || g->cur_layout != BNN_LAYOUT_CHANNEL_GROUPED) {
        bnn_set_err(err, errlen, "conv2d: 需要通道分组位的二值输入，当前为 %s/%s",
                    layout_str(g->cur_layout), g->cur_state == BNN_ST_BITS ? "bits" : "i32");
        return BNN_ERR_LAYOUT;
    }
    if (g->cur.c != in_c || g->cur.h != in_h || g->cur.w != in_w) {
        bnn_set_err(err, errlen, "conv2d: 输入形状 (%d,%d,%d) 与上一层 (%d,%d,%d) 不符",
                    in_c, in_h, in_w, g->cur.c, g->cur.h, g->cur.w);
        return BNN_ERR_DIM;
    }

    bnn_layer *L = append_layer(g, BNN_LAYER_CONV2D, name, err, errlen);
    if (L == NULL) {
        return BNN_ERR_NOMEM;
    }
    L->weights = (uint64_t *)malloc(need * sizeof(uint64_t));
    if (L->weights == NULL) {
        g->n_layers -= 1;
        bnn_set_err(err, errlen, "conv2d: 权重分配失败");
        return BNN_ERR_NOMEM;
    }
    memcpy(L->weights, weights, need * sizeof(uint64_t));
    L->weights_len = need;

    if (bias != NULL && bias_len > 0) {
        L->bias = (int32_t *)malloc((size_t)bias_len * sizeof(int32_t));
        if (L->bias == NULL) {
            free(L->weights);
            g->n_layers -= 1;
            bnn_set_err(err, errlen, "conv2d: bias 分配失败");
            return BNN_ERR_NOMEM;
        }
        memcpy(L->bias, bias, (size_t)bias_len * sizeof(int32_t));
        L->bias_len = bias_len;
    }
    L->scale = scale;
    L->sign_out = sign_out ? 1 : 0;
    L->kh = kh;
    L->kw = kw;
    L->sh = sh;
    L->sw = sw;
    L->pad = pad;
    L->in = g->cur;
    L->out.c = out_c;
    L->out.h = oh;
    L->out.w = ow;

    g->cur = L->out;
    g->cur_state = L->sign_out ? BNN_ST_BITS : BNN_ST_I32;
    g->out = L->out;
    g->out_binary = L->sign_out;
    g->out_layout = BNN_LAYOUT_CHANNEL_GROUPED;
    return BNN_OK;
}

bnn_status bnn_graph_add_maxpool(bnn_graph *g, const char *name, int32_t k, int32_t s,
                                char *err, size_t errlen)
{
    if (g == NULL || k <= 0 || s <= 0) {
        bnn_set_err(err, errlen, "maxpool: 参数非法");
        return BNN_ERR_ARG;
    }
    if (g->cur_layout != BNN_LAYOUT_CHANNEL_GROUPED || g->cur_state != BNN_ST_BITS) {
        bnn_set_err(err, errlen, "maxpool: 需要通道分组位的二值输入");
        return BNN_ERR_LAYOUT;
    }
    const int32_t oh = (g->cur.h - k) / s + 1;
    const int32_t ow = (g->cur.w - k) / s + 1;
    if (oh <= 0 || ow <= 0) {
        bnn_set_err(err, errlen, "maxpool: 输出尺寸非法 (%d,%d)", oh, ow);
        return BNN_ERR_ARG;
    }

    bnn_layer *L = append_layer(g, BNN_LAYER_MAXPOOL, name, err, errlen);
    if (L == NULL) {
        return BNN_ERR_NOMEM;
    }
    L->pool_k = k;
    L->pool_s = s;
    L->in = g->cur;
    L->out.c = g->cur.c;
    L->out.h = oh;
    L->out.w = ow;
    L->scale = 1.0f;
    L->sign_out = 1;

    g->cur = L->out;
    g->cur_state = BNN_ST_BITS;
    g->out = L->out;
    g->out_binary = 1;
    g->out_layout = BNN_LAYOUT_CHANNEL_GROUPED;
    return BNN_OK;
}

bnn_status bnn_graph_add_binarize(bnn_graph *g, const char *name, char *err, size_t errlen)
{
    if (g == NULL) {
        bnn_set_err(err, errlen, "binarize: 图为空");
        return BNN_ERR_ARG;
    }
    if (g->cur_state != BNN_ST_I32) {
        bnn_set_err(err, errlen, "binarize: 需要 int32 激活输入");
        return BNN_ERR_LAYOUT;
    }

    bnn_layer *L = append_layer(g, BNN_LAYER_BINARIZE, name, err, errlen);
    if (L == NULL) {
        return BNN_ERR_NOMEM;
    }
    L->in = g->cur;
    L->out = g->cur;
    L->scale = 1.0f;
    L->sign_out = 1;
    L->bias_len = 0;

    g->cur_state = BNN_ST_BITS;
    g->cur_layout = BNN_LAYOUT_CHANNEL_GROUPED;
    g->out = L->out;
    g->out_binary = 1;
    g->out_layout = BNN_LAYOUT_CHANNEL_GROUPED;
    return BNN_OK;
}

bnn_status bnn_graph_add_flatten(bnn_graph *g, const char *name, char *err, size_t errlen)
{
    if (g == NULL) {
        bnn_set_err(err, errlen, "flatten: 图为空");
        return BNN_ERR_ARG;
    }
    if (g->cur_state != BNN_ST_BITS || g->cur_layout != BNN_LAYOUT_CHANNEL_GROUPED) {
        bnn_set_err(err, errlen, "flatten: 需要通道分组位的二值输入");
        return BNN_ERR_LAYOUT;
    }

    bnn_layer *L = append_layer(g, BNN_LAYER_FLATTEN, name, err, errlen);
    if (L == NULL) {
        return BNN_ERR_NOMEM;
    }
    L->in = g->cur;
    L->out.c = g->cur.c * g->cur.h * g->cur.w;
    L->out.h = 1;
    L->out.w = 1;
    L->scale = 1.0f;
    L->sign_out = 1;

    g->cur = L->out;
    g->cur_state = BNN_ST_BITS;
    g->cur_layout = BNN_LAYOUT_LINEAR;
    g->out = L->out;
    g->out_binary = 1;
    g->out_layout = BNN_LAYOUT_LINEAR;
    return BNN_OK;
}

/* ------------------------------------------------------------------ */
/* 执行                                                                */
/* ------------------------------------------------------------------ */

bnn_status bnn_graph_run(const bnn_graph *g, const int8_t *input_signs, size_t n_in,
                        float *out, size_t n_out, char *err, size_t errlen)
{
    if (g == NULL || input_signs == NULL || out == NULL) {
        bnn_set_err(err, errlen, "run: 参数为空");
        return BNN_ERR_ARG;
    }
    if (g->n_layers == 0) {
        bnn_set_err(err, errlen, "run: 图没有层");
        return BNN_ERR_ARG;
    }
    const size_t in_count = bnn_shape_count(g->input);
    if (n_in < in_count) {
        bnn_set_err(err, errlen, "run: 输入长度 %zu < 需要 %zu", n_in, in_count);
        return BNN_ERR_DIM;
    }
    const size_t out_dim = bnn_shape_count(g->out);
    if (out_dim == 0 || n_out < out_dim) {
        bnn_set_err(err, errlen, "run: 输出缓冲不足，需要 %zu 个 float", out_dim);
        return BNN_ERR_DIM;
    }

    /* 计算所需缓冲上限 */
    size_t max_words = bnn_words(in_count);
    size_t max_i32 = 0;
    int32_t max_cg = 1;
    for (int i = 0; i < g->n_layers; ++i) {
        const bnn_layer *L = &g->layers[i];
        const size_t oc = bnn_shape_count(L->out);
        if (L->sign_out) {
            const size_t w = (L->kind == BNN_LAYER_DENSE || L->kind == BNN_LAYER_FLATTEN)
                                 ? bnn_words(oc)
                                 : (size_t)L->out.h * (size_t)L->out.w *
                                       (size_t)((L->out.c + 63) / 64);
            if (w > max_words) {
                max_words = w;
            }
        }
        if (oc > max_i32) {
            max_i32 = oc;
        }
        if (L->kind == BNN_LAYER_CONV2D) {
            const int32_t cg = (L->in.c + 63) / 64;
            if (cg > max_cg) {
                max_cg = cg;
            }
        }
    }

    uint64_t *buf_a = (uint64_t *)calloc(max_words, sizeof(uint64_t));
    uint64_t *buf_b = (uint64_t *)calloc(max_words, sizeof(uint64_t));
    int32_t *acc = (int32_t *)calloc(max_i32 == 0 ? 1 : max_i32, sizeof(int32_t));
    uint64_t *zeros = (uint64_t *)calloc((size_t)max_cg, sizeof(uint64_t));
    if (buf_a == NULL || buf_b == NULL || acc == NULL || zeros == NULL) {
        free(buf_a);
        free(buf_b);
        free(acc);
        free(zeros);
        bnn_set_err(err, errlen, "run: 工作区分配失败");
        return BNN_ERR_NOMEM;
    }

    bnn_status st = BNN_OK;
    uint64_t *cur = buf_a;
    uint64_t *nxt = buf_b;

    /* 输入打包 */
    const bnn_layer *first = &g->layers[0];
    if (first->kind == BNN_LAYER_DENSE) {
        const size_t iw = bnn_words(in_count);
        memset(cur, 0, iw * sizeof(uint64_t));
        for (size_t i = 0; i < in_count; ++i) {
            if (input_signs[i] > 0) {
                cur[i >> 6] |= 1ull << (i & 63u);
            }
        }
    } else if (first->kind == BNN_LAYER_CONV2D || first->kind == BNN_LAYER_MAXPOOL) {
        bnn_pack_signs_chw(input_signs, g->input.c, g->input.h, g->input.w, cur);
    } else {
        bnn_set_err(err, errlen, "run: 首层 %s 不能直接消费 ±1 输入",
                    bnn_layer_kind_str(first->kind));
        st = BNN_ERR_LAYOUT;
        goto done;
    }

    for (int i = 0; i < g->n_layers && st == BNN_OK; ++i) {
        const bnn_layer *L = &g->layers[i];
        switch (L->kind) {
        case BNN_LAYER_DENSE: {
            const int32_t in_bits = L->in.c * L->in.h * L->in.w;
            bnn_dense_bin(cur, L->weights, L->bias, L->bias_len, in_bits, L->out.c, acc);
            if (L->sign_out) {
                bnn_pack_i32_linear(acc, (size_t)L->out.c, nxt);
                uint64_t *t = cur;
                cur = nxt;
                nxt = t;
            }
            break;
        }
        case BNN_LAYER_CONV2D:
            bnn_conv2d_bin(cur, L->in.c, L->in.h, L->in.w, L->weights, L->bias, L->bias_len,
                           L->out.c, L->kh, L->kw, L->sh, L->sw, L->pad, zeros, acc);
            if (L->sign_out) {
                bnn_pack_i32_chw(acc, L->out.c, L->out.h, L->out.w, nxt);
                uint64_t *t = cur;
                cur = nxt;
                nxt = t;
            }
            break;
        case BNN_LAYER_MAXPOOL: {
            int32_t oh = 0, ow = 0;
            bnn_maxpool_bin(cur, L->in.c, L->in.h, L->in.w, L->pool_k, L->pool_s, &oh, &ow, nxt);
            uint64_t *t = cur;
            cur = nxt;
            nxt = t;
            break;
        }
        case BNN_LAYER_BINARIZE:
            bnn_pack_i32_chw(acc, L->in.c, L->in.h, L->in.w, nxt);
            {
                uint64_t *t = cur;
                cur = nxt;
                nxt = t;
            }
            break;
        case BNN_LAYER_FLATTEN:
            bnn_flatten_bin(cur, L->in.c, L->in.h, L->in.w, nxt);
            {
                uint64_t *t = cur;
                cur = nxt;
                nxt = t;
            }
            break;
        default:
            bnn_set_err(err, errlen, "run: 未知层类型 %d", (int)L->kind);
            st = BNN_ERR_UNSUPPORTED;
            break;
        }
    }
    if (st != BNN_OK) {
        goto done;
    }

    /* 输出物化 */
    {
        const bnn_layer *last = &g->layers[g->n_layers - 1];
        const float scale = last->scale;
        if (g->out_binary) {
            if (g->out_layout == BNN_LAYOUT_LINEAR) {
                for (size_t i = 0; i < out_dim; ++i) {
                    const int bit = (int)((cur[i >> 6] >> (i & 63u)) & 1ull);
                    out[i] = (bit ? 1.0f : -1.0f) * scale;
                }
            } else {
                const int32_t cg = (g->out.c + 63) / 64;
                for (int32_t c0 = 0; c0 < g->out.c; ++c0) {
                    for (int32_t h0 = 0; h0 < g->out.h; ++h0) {
                        for (int32_t w0 = 0; w0 < g->out.w; ++w0) {
                            const size_t spatial = (size_t)h0 * (size_t)g->out.w + (size_t)w0;
                            const int bit = (int)((cur[spatial * (size_t)cg + (size_t)(c0 >> 6)] >>
                                                  (c0 & 63)) & 1ull);
                            out[((size_t)c0 * (size_t)g->out.h + (size_t)h0) * (size_t)g->out.w +
                                (size_t)w0] = (bit ? 1.0f : -1.0f) * scale;
                        }
                    }
                }
            }
        } else {
            for (size_t i = 0; i < out_dim; ++i) {
                out[i] = (float)acc[i] * scale;
            }
        }
    }

done:
    free(buf_a);
    free(buf_b);
    free(acc);
    free(zeros);
    return st;
}
