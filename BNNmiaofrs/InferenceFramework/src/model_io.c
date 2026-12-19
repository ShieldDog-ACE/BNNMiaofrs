/*
 * model_io.c — 模型容器读写
 *
 * BNN1（与 Rust crates/bnn-core/src/model.rs 字节级兼容）
 *   "BNN1" | u32 ver=1 | u32 n_layers
 *   每层: u32 name_len,name | u32 in_bits | u32 out_dim | f32 scale |
 *         u8 sign_out | u32 bias_len,i32* | u32 weights_len,u64*
 *   仅支持 DENSE 串联（Rust 调用层的模型格式）。
 *
 * BNN2（本框架自有容器，支持全部层类型）
 *   "BNN2" | u32 ver=2 | u32 n_layers | i32 in_c,in_h,in_w
 *   每层: u8 kind | u8 sign_out | u16 pad0 | u32 name_len,name |
 *         i32 in_c,in_h,in_w | i32 out_c,out_h,out_w | f32 scale |
 *         u32 bias_len,i32* | i32 p[5] | u32 weights_len,u64*
 *   p[5]: CONV2D = {kh,kw,sh,sw,pad}；MAXPOOL = {k,s,0,0,0}；其余为 0。
 *
 * 全部整数按小端序显式编解码，不依赖主机字节序。
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "internal.h"

#define BNN_MAX_LAYERS 4096
#define BNN_MAX_NAME 256
#define BNN_MAX_DIM (1 << 24)
#define BNN_MAX_WEIGHTS ((size_t)1 << 28) /* 2 GiB / 8 */

/* ------------------------------------------------------------------ */
/* 读取器                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    const uint8_t *d;
    size_t len;
    size_t pos;
    int bad;
} rd_t;

static const uint8_t *rd_take(rd_t *r, size_t n)
{
    if (r->bad || n > r->len - r->pos) {
        r->bad = 1;
        return NULL;
    }
    const uint8_t *p = r->d + r->pos;
    r->pos += n;
    return p;
}

static uint32_t rd_u32(rd_t *r)
{
    const uint8_t *p = rd_take(r, 4);
    if (p == NULL) {
        return 0;
    }
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static int32_t rd_i32(rd_t *r) { return (int32_t)rd_u32(r); }

static uint64_t rd_u64(rd_t *r)
{
    uint64_t lo = rd_u32(r);
    uint64_t hi = rd_u32(r);
    return lo | (hi << 32);
}

static float rd_f32(rd_t *r)
{
    const uint32_t bits = rd_u32(r);
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static uint8_t rd_u8(rd_t *r)
{
    const uint8_t *p = rd_take(r, 1);
    return p == NULL ? 0 : p[0];
}

static int rd_name(rd_t *r, char *dst, size_t dstlen)
{
    const uint32_t n = rd_u32(r);
    if (n > BNN_MAX_NAME) {
        r->bad = 1;
        return 0;
    }
    const uint8_t *p = rd_take(r, n);
    if (p == NULL) {
        return 0;
    }
    const size_t copy = n < dstlen - 1 ? n : dstlen - 1;
    memcpy(dst, p, copy);
    dst[copy] = '\0';
    return 1;
}

/* ------------------------------------------------------------------ */
/* 写入器                                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    uint8_t *d;
    size_t len;
    size_t cap;
    int oom;
} wr_t;

static void wr_reserve(wr_t *w, size_t extra)
{
    if (w->oom || w->len + extra <= w->cap) {
        return;
    }
    size_t cap = w->cap == 0 ? 4096 : w->cap;
    while (cap < w->len + extra) {
        cap *= 2;
    }
    uint8_t *nd = (uint8_t *)realloc(w->d, cap);
    if (nd == NULL) {
        w->oom = 1;
        return;
    }
    w->d = nd;
    w->cap = cap;
}

static void wr_bytes(wr_t *w, const void *p, size_t n)
{
    wr_reserve(w, n);
    if (w->oom) {
        return;
    }
    memcpy(w->d + w->len, p, n);
    w->len += n;
}

static void wr_u32(wr_t *w, uint32_t v)
{
    const uint8_t b[4] = {(uint8_t)(v & 0xFF), (uint8_t)((v >> 8) & 0xFF),
                          (uint8_t)((v >> 16) & 0xFF), (uint8_t)((v >> 24) & 0xFF)};
    wr_bytes(w, b, 4);
}

static void wr_i32(wr_t *w, int32_t v) { wr_u32(w, (uint32_t)v); }

static void wr_u64(wr_t *w, uint64_t v)
{
    wr_u32(w, (uint32_t)(v & 0xFFFFFFFFull));
    wr_u32(w, (uint32_t)(v >> 32));
}

static void wr_f32(wr_t *w, float f)
{
    uint32_t bits = 0;
    memcpy(&bits, &f, sizeof(bits));
    wr_u32(w, bits);
}

/* ------------------------------------------------------------------ */
/* BNN1                                                                */
/* ------------------------------------------------------------------ */

static bnn_graph *load_bnn1(rd_t *r, char *err, size_t errlen)
{
    const uint32_t ver = rd_u32(r);
    if (r->bad || ver != 1) {
        bnn_set_err(err, errlen, "BNN1: 版本不支持 (%u)", ver);
        return NULL;
    }
    const uint32_t n = rd_u32(r);
    if (r->bad || n == 0 || n > BNN_MAX_LAYERS) {
        bnn_set_err(err, errlen, "BNN1: 层数异常 (%u)", n);
        return NULL;
    }

    /* 第一遍：读取所有层到临时结构，确定输入维度 */
    struct tmp_layer {
        char name[BNN_MAX_NAME + 1];
        int32_t in_bits, out_dim, bias_len;
        float scale;
        int sign_out;
        int32_t *bias;
        uint64_t *weights;
        size_t weights_len;
    };
    struct tmp_layer *tl = (struct tmp_layer *)calloc(n, sizeof(*tl));
    if (tl == NULL) {
        bnn_set_err(err, errlen, "BNN1: 内存分配失败");
        return NULL;
    }

    int ok = 1;
    for (uint32_t i = 0; i < n && ok; ++i) {
        if (!rd_name(r, tl[i].name, sizeof(tl[i].name))) {
            ok = 0;
            break;
        }
        tl[i].in_bits = rd_i32(r);
        tl[i].out_dim = rd_i32(r);
        tl[i].scale = rd_f32(r);
        tl[i].sign_out = rd_u8(r) != 0;
        tl[i].bias_len = rd_i32(r);
        if (r->bad || tl[i].in_bits <= 0 || tl[i].out_dim <= 0 || tl[i].bias_len < 0 ||
            tl[i].bias_len > BNN_MAX_DIM) {
            ok = 0;
            break;
        }
        if (tl[i].bias_len > 0) {
            tl[i].bias = (int32_t *)malloc((size_t)tl[i].bias_len * sizeof(int32_t));
            if (tl[i].bias == NULL) {
                ok = 0;
                break;
            }
            for (int32_t k = 0; k < tl[i].bias_len; ++k) {
                tl[i].bias[k] = rd_i32(r);
            }
        }
        const uint32_t wlen = rd_u32(r);
        if (r->bad || wlen > BNN_MAX_WEIGHTS) {
            ok = 0;
            break;
        }
        /* 保留原始 wlen（可能大于最小需要，Rust 侧允许） */
        tl[i].weights_len = wlen;
        tl[i].weights = (uint64_t *)malloc((wlen == 0 ? 1 : wlen) * sizeof(uint64_t));
        if (tl[i].weights == NULL) {
            ok = 0;
            break;
        }
        for (uint32_t k = 0; k < wlen; ++k) {
            tl[i].weights[k] = rd_u64(r);
        }
        if (r->bad) {
            ok = 0;
        }
    }

    bnn_graph *g = NULL;
    if (ok) {
        bnn_shape in_shape = {tl[0].in_bits, 1, 1};
        g = bnn_graph_new(in_shape, err, errlen);
        for (uint32_t i = 0; i < n && g != NULL; ++i) {
            const bnn_status st =
                bnn_graph_add_dense(g, tl[i].name, tl[i].in_bits, tl[i].out_dim, tl[i].weights,
                                    tl[i].weights_len, tl[i].bias, tl[i].bias_len, tl[i].scale,
                                    tl[i].sign_out, err, errlen);
            if (st != BNN_OK) {
                bnn_graph_free(g);
                g = NULL;
            }
        }
    } else {
        bnn_set_err(err, errlen, "BNN1: 数据截断或字段非法");
    }

    for (uint32_t i = 0; i < n; ++i) {
        free(tl[i].bias);
        free(tl[i].weights);
    }
    free(tl);
    return g;
}

static bnn_status save_bnn1(const bnn_graph *g, wr_t *w, char *err, size_t errlen)
{
    for (int i = 0; i < g->n_layers; ++i) {
        if (g->layers[i].kind != BNN_LAYER_DENSE) {
            bnn_set_err(err, errlen, "BNN1 仅支持全 DENSE 层，第 %d 层是 %s", i,
                        bnn_layer_kind_str(g->layers[i].kind));
            return BNN_ERR_UNSUPPORTED;
        }
    }

    wr_bytes(w, "BNN1", 4);
    wr_u32(w, 1u);
    wr_u32(w, (uint32_t)g->n_layers);
    for (int i = 0; i < g->n_layers; ++i) {
        const bnn_layer *L = &g->layers[i];
        const size_t nl = strlen(L->name);
        wr_u32(w, (uint32_t)nl);
        wr_bytes(w, L->name, nl);
        wr_i32(w, L->in.c * L->in.h * L->in.w);
        wr_i32(w, L->out.c * L->out.h * L->out.w);
        wr_f32(w, L->scale);
        {
            const uint8_t so = (uint8_t)(L->sign_out ? 1 : 0);
            wr_bytes(w, &so, 1);
        }
        wr_u32(w, (uint32_t)L->bias_len);
        for (int32_t k = 0; k < L->bias_len; ++k) {
            wr_i32(w, L->bias[k]);
        }
        wr_u32(w, (uint32_t)L->weights_len);
        for (size_t k = 0; k < L->weights_len; ++k) {
            wr_u64(w, L->weights[k]);
        }
    }
    return w->oom ? BNN_ERR_NOMEM : BNN_OK;
}

/* ------------------------------------------------------------------ */
/* BNN2                                                                */
/* ------------------------------------------------------------------ */

static bnn_graph *load_bnn2(rd_t *r, char *err, size_t errlen)
{
    const uint32_t ver = rd_u32(r);
    if (r->bad || ver != 2) {
        bnn_set_err(err, errlen, "BNN2: 版本不支持 (%u)", ver);
        return NULL;
    }
    const uint32_t n = rd_u32(r);
    bnn_shape in_shape;
    in_shape.c = rd_i32(r);
    in_shape.h = rd_i32(r);
    in_shape.w = rd_i32(r);
    if (r->bad || n == 0 || n > BNN_MAX_LAYERS || bnn_shape_count(in_shape) == 0) {
        bnn_set_err(err, errlen, "BNN2: 头部非法（层数 %u 或输入形状异常）", n);
        return NULL;
    }

    bnn_graph *g = bnn_graph_new(in_shape, err, errlen);
    if (g == NULL) {
        return NULL;
    }

    for (uint32_t i = 0; i < n; ++i) {
        const int kind = rd_u8(r);
        const int sign_out = rd_u8(r) != 0;
        const uint32_t pad0 = rd_u32(r); /* u16 + u16 合并读 */
        (void)pad0;
        char name[BNN_MAX_NAME + 1];
        if (!rd_name(r, name, sizeof(name))) {
            break;
        }
        bnn_shape is, os;
        is.c = rd_i32(r);
        is.h = rd_i32(r);
        is.w = rd_i32(r);
        os.c = rd_i32(r);
        os.h = rd_i32(r);
        os.w = rd_i32(r);
        const float scale = rd_f32(r);
        const int32_t bias_len = rd_i32(r);
        int32_t *bias = NULL;
        if (bias_len > 0 && bias_len <= BNN_MAX_DIM) {
            bias = (int32_t *)malloc((size_t)bias_len * sizeof(int32_t));
            if (bias == NULL) {
                bnn_set_err(err, errlen, "BNN2: bias 分配失败");
                bnn_graph_free(g);
                return NULL;
            }
            for (int32_t k = 0; k < bias_len; ++k) {
                bias[k] = rd_i32(r);
            }
        }
        int32_t p[5];
        for (int k = 0; k < 5; ++k) {
            p[k] = rd_i32(r);
        }
        const uint32_t wlen = rd_u32(r);
        uint64_t *weights = NULL;
        if (wlen > 0 && wlen <= BNN_MAX_WEIGHTS) {
            weights = (uint64_t *)malloc((size_t)wlen * sizeof(uint64_t));
            if (weights == NULL) {
                free(bias);
                bnn_set_err(err, errlen, "BNN2: 权重分配失败");
                bnn_graph_free(g);
                return NULL;
            }
            for (uint32_t k = 0; k < wlen; ++k) {
                weights[k] = rd_u64(r);
            }
        }
        if (r->bad) {
            free(bias);
            free(weights);
            break;
        }

        bnn_status st = BNN_ERR_UNSUPPORTED;
        switch (kind) {
        case BNN_LAYER_DENSE:
            st = bnn_graph_add_dense(g, name, is.c * is.h * is.w, os.c, weights, wlen, bias,
                                     bias_len, scale, sign_out, err, errlen);
            break;
        case BNN_LAYER_CONV2D:
            st = bnn_graph_add_conv2d(g, name, is.c, is.h, is.w, os.c, p[0], p[1], p[2], p[3],
                                      p[4], weights, wlen, bias, bias_len, scale, sign_out, err,
                                      errlen);
            break;
        case BNN_LAYER_MAXPOOL:
            st = bnn_graph_add_maxpool(g, name, p[0], p[1], err, errlen);
            break;
        case BNN_LAYER_BINARIZE:
            st = bnn_graph_add_binarize(g, name, err, errlen);
            break;
        case BNN_LAYER_FLATTEN:
            st = bnn_graph_add_flatten(g, name, err, errlen);
            break;
        default:
            bnn_set_err(err, errlen, "BNN2: 未知层类型 %d", kind);
            break;
        }
        free(bias);
        free(weights);

        if (st != BNN_OK) {
            bnn_graph_free(g);
            return NULL;
        }
        /* 保存时的输出形状必须能被重建出的形状复现，否则模型已损坏 */
        const bnn_layer *L = bnn_graph_layer(g, (int)i);
        if (L != NULL &&
            (L->out.c != os.c || L->out.h != os.h || L->out.w != os.w)) {
            bnn_set_err(err, errlen, "BNN2: 第 %u 层输出形状不一致", i);
            bnn_graph_free(g);
            return NULL;
        }
    }

    if (r->bad) {
        bnn_set_err(err, errlen, "BNN2: 数据截断");
        bnn_graph_free(g);
        return NULL;
    }
    return g;
}

static bnn_status save_bnn2(const bnn_graph *g, wr_t *w, char *err, size_t errlen)
{
    (void)err;
    (void)errlen;
    const bnn_shape in_shape = bnn_graph_input_shape(g);
    wr_bytes(w, "BNN2", 4);
    wr_u32(w, 2u);
    wr_u32(w, (uint32_t)g->n_layers);
    wr_i32(w, in_shape.c);
    wr_i32(w, in_shape.h);
    wr_i32(w, in_shape.w);

    for (int i = 0; i < g->n_layers; ++i) {
        const bnn_layer *L = &g->layers[i];
        const uint8_t kind = (uint8_t)L->kind;
        const uint8_t so = (uint8_t)(L->sign_out ? 1 : 0);
        wr_bytes(w, &kind, 1);
        wr_bytes(w, &so, 1);
        wr_u32(w, 0u); /* 对齐填充 */
        const size_t nl = strlen(L->name);
        wr_u32(w, (uint32_t)nl);
        wr_bytes(w, L->name, nl);
        wr_i32(w, L->in.c);
        wr_i32(w, L->in.h);
        wr_i32(w, L->in.w);
        wr_i32(w, L->out.c);
        wr_i32(w, L->out.h);
        wr_i32(w, L->out.w);
        wr_f32(w, L->scale);
        wr_u32(w, (uint32_t)L->bias_len);
        for (int32_t k = 0; k < L->bias_len; ++k) {
            wr_i32(w, L->bias[k]);
        }
        switch (L->kind) {
        case BNN_LAYER_CONV2D:
            wr_i32(w, L->kh);
            wr_i32(w, L->kw);
            wr_i32(w, L->sh);
            wr_i32(w, L->sw);
            wr_i32(w, L->pad);
            break;
        case BNN_LAYER_MAXPOOL:
            wr_i32(w, L->pool_k);
            wr_i32(w, L->pool_s);
            wr_i32(w, 0);
            wr_i32(w, 0);
            wr_i32(w, 0);
            break;
        default:
            for (int k = 0; k < 5; ++k) {
                wr_i32(w, 0);
            }
            break;
        }
        wr_u32(w, (uint32_t)L->weights_len);
        for (size_t k = 0; k < L->weights_len; ++k) {
            wr_u64(w, L->weights[k]);
        }
    }
    return w->oom ? BNN_ERR_NOMEM : BNN_OK;
}

/* ------------------------------------------------------------------ */
/* 对外入口                                                            */
/* ------------------------------------------------------------------ */

bnn_graph *bnn_model_load_mem(const void *data, size_t len, char *err, size_t errlen)
{
    if (data == NULL || len < 12) {
        bnn_set_err(err, errlen, "模型数据过短");
        return NULL;
    }
    rd_t r = {(const uint8_t *)data, len, 0, 0};
    const uint8_t *magic = rd_take(&r, 4);
    if (magic == NULL) {
        bnn_set_err(err, errlen, "模型数据过短");
        return NULL;
    }
    if (memcmp(magic, "BNN1", 4) == 0) {
        return load_bnn1(&r, err, errlen);
    }
    if (memcmp(magic, "BNN2", 4) == 0) {
        return load_bnn2(&r, err, errlen);
    }
    bnn_set_err(err, errlen, "未知模型魔数（应为 BNN1 或 BNN2）");
    return NULL;
}

bnn_graph *bnn_model_load(const char *path, char *err, size_t errlen)
{
    if (path == NULL) {
        bnn_set_err(err, errlen, "路径为空");
        return NULL;
    }
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        bnn_set_err(err, errlen, "无法打开文件: %s", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        bnn_set_err(err, errlen, "文件定位失败: %s", path);
        return NULL;
    }
    const long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        bnn_set_err(err, errlen, "文件为空或不可读: %s", path);
        return NULL;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        bnn_set_err(err, errlen, "读取缓冲分配失败");
        return NULL;
    }
    const size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        bnn_set_err(err, errlen, "读取不完整: %s", path);
        return NULL;
    }
    bnn_graph *g = bnn_model_load_mem(buf, got, err, errlen);
    free(buf);
    return g;
}

bnn_status bnn_model_save(const bnn_graph *g, const char *path, int version,
                         char *err, size_t errlen)
{
    if (g == NULL || path == NULL) {
        bnn_set_err(err, errlen, "save: 参数为空");
        return BNN_ERR_ARG;
    }
    wr_t w = {NULL, 0, 0, 0};
    bnn_status st;
    if (version == 1) {
        st = save_bnn1(g, &w, err, errlen);
    } else if (version == 2) {
        st = save_bnn2(g, &w, err, errlen);
    } else {
        bnn_set_err(err, errlen, "save: 未知版本 %d（应为 1 或 2）", version);
        return BNN_ERR_ARG;
    }
    if (st != BNN_OK) {
        free(w.d);
        return st;
    }

    FILE *f = fopen(path, "wb");
    if (f == NULL) {
        free(w.d);
        bnn_set_err(err, errlen, "无法写入文件: %s", path);
        return BNN_ERR_IO;
    }
    const size_t put = fwrite(w.d, 1, w.len, f);
    const int close_rc = fclose(f);
    free(w.d);
    if (put != w.len || close_rc != 0) {
        bnn_set_err(err, errlen, "写入不完整: %s", path);
        return BNN_ERR_IO;
    }
    return BNN_OK;
}

bnn_status bnn_model_run_file(const char *path, const int8_t *input_signs, size_t n_in,
                             float *out, size_t n_out, char *err, size_t errlen)
{
    bnn_graph *g = bnn_model_load(path, err, errlen);
    if (g == NULL) {
        return BNN_ERR_IO;
    }
    const bnn_status st = bnn_graph_run(g, input_signs, n_in, out, n_out, err, errlen);
    bnn_graph_free(g);
    return st;
}

/* ------------------------------------------------------------------ */
/* 人类可读摘要                                                        */
/* ------------------------------------------------------------------ */

typedef struct {
    char *buf;
    size_t cap;
    size_t off;
    int truncated;
} strbuf_t;

static void sb_add(strbuf_t *sb, const char *fmt, ...)
{
    if (sb->cap == 0 || sb->off >= sb->cap - 1) {
        sb->truncated = 1;
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(sb->buf + sb->off, sb->cap - sb->off, fmt, ap);
    va_end(ap);
    if (n < 0) {
        sb->truncated = 1;
        return;
    }
    if ((size_t)n >= sb->cap - sb->off) {
        sb->truncated = 1;
        sb->off = sb->cap - 1;
        return;
    }
    sb->off += (size_t)n;
}

bnn_status bnn_model_summary(const char *path, char *buf, size_t buflen,
                             char *err, size_t errlen)
{
    if (path == NULL || buf == NULL || buflen == 0) {
        bnn_set_err(err, errlen, "summary: 参数为空");
        return BNN_ERR_ARG;
    }

    /* 先看魔数，仅用于标题展示 */
    const char *fmt = "?";
    FILE *fp = fopen(path, "rb");
    if (fp != NULL) {
        char magic[4] = {0};
        if (fread(magic, 1, 4, fp) == 4) {
            if (memcmp(magic, "BNN1", 4) == 0) {
                fmt = "BNN1";
            } else if (memcmp(magic, "BNN2", 4) == 0) {
                fmt = "BNN2";
            }
        }
        fclose(fp);
    }

    bnn_graph *g = bnn_model_load(path, err, errlen);
    if (g == NULL) {
        return BNN_ERR_FORMAT;
    }

    strbuf_t sb = {buf, buflen, 0, 0};
    buf[0] = '\0';
    const bnn_shape in = g->input;
    size_t total_w = 0;
    sb_add(&sb, "模型   : %s (%s)\n", path, fmt);
    sb_add(&sb, "输入   : %dx%dx%d  (%zu 个 ±1 符号)\n", in.c, in.h, in.w, bnn_shape_count(in));
    sb_add(&sb, "层数   : %d\n", g->n_layers);

    for (int i = 0; i < g->n_layers; ++i) {
        const bnn_layer *L = &g->layers[i];
        total_w += L->weights_len;
        sb_add(&sb, "  [%d] %-10s %-9s %dx%dx%d -> %dx%dx%d  w=%-7zu sign_out=%d", i, L->name,
               bnn_layer_kind_str(L->kind), L->in.c, L->in.h, L->in.w, L->out.c, L->out.h,
               L->out.w, L->weights_len, L->sign_out);
        switch (L->kind) {
        case BNN_LAYER_CONV2D:
            sb_add(&sb, "  k%dx%d s%d p%d\n", L->kh, L->kw, L->sh, L->pad);
            break;
        case BNN_LAYER_MAXPOOL:
            sb_add(&sb, "  k%d s%d\n", L->pool_k, L->pool_s);
            break;
        default:
            sb_add(&sb, "\n");
            break;
        }
    }

    const bnn_shape out = g->out;
    sb_add(&sb, "输出   : %dx%dx%d  (%zu 个 logits), 权重合计 %zu 个 u64 (%.2f MiB)\n", out.c,
           out.h, out.w, bnn_shape_count(out), total_w,
           (double)(total_w * sizeof(uint64_t)) / (1024.0 * 1024.0));

    bnn_graph_free(g);
    return sb.truncated ? BNN_ERR_OVERFLOW : BNN_OK;
}
