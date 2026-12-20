/*
 * transformer.c — BitNet b1.58-2B-4T 推理主体
 *
 * 数据流（Pre-LN，逐 token，KV cache）：
 *   x = embed[token]                                   (BF16 → F32)
 *   每层:
 *     h  = RMSNorm(x, input_layernorm)
 *     q  = qlinear(q_proj, h)   2560
 *     k  = qlinear(k_proj, h)    640
 *     v  = qlinear(v_proj, h)    640
 *     q,k ← RoPE(pos, theta=5e5)
 *     (k,v) 写入 KV cache；GQA 20/5 注意力（causal）
 *     a  = RMSNorm(attn_out, attn_sub_norm)            # 在 o_proj 之前
 *     x += qlinear(o_proj, a)
 *     h2 = RMSNorm(x, post_attention_layernorm)
 *     m  = relu2(gate(h2)) * up(h2)                    # relu2(t)=max(t,0)^2
 *     m  = RMSNorm(m, ffn_sub_norm)                    # 在 down_proj 之前
 *     x += qlinear(down_proj, m)
 *   x = RMSNorm(x, model.norm)
 *   logits = embed · x                                 (tied lm_head)
 */
#ifndef _DEFAULT_SOURCE
#define _DEFAULT_SOURCE /* 暴露 Linux madvise(MADV_DONTNEED) */
#endif
#include "llm_internal.h"

#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* 离线格式（.bnnllm）相关内部开关：convert 时强制走 safetensors 重算指定 lm_mode */
static int g_no_offline = 0;
static int g_force_lm_mode = -1;

typedef struct {
    uint8_t *q_w;
    float q_s;
    uint8_t *k_w;
    float k_s;
    uint8_t *v_w;
    float v_s;
    uint8_t *o_w;
    float o_s;
    uint8_t *gate_w;
    float gate_s;
    uint8_t *up_w;
    float up_s;
    uint8_t *down_w;
    float down_s;
    float *in_norm;
    float *post_norm;
    float *attn_sub_norm;
    float *ffn_sub_norm;
} llm_layer;

struct bnn_llm {
    int hidden;
    int n_layers;
    int n_heads;
    int n_kv;
    int head_dim;
    int ffn;
    int vocab;
    int max_pos;
    int ctx;
    int win;              /* 滑动窗口上限：0=关闭（完整上下文，pos<ctx）；>0=连续滑动（只读最近 win 个 token，pos<max_pos） */
    int threads;
    float rms_eps;
    float rope_theta;

    llm_st st;
    const uint8_t *embed; /* BF16 [vocab, hidden]（输入查表用） */
    int lm_mode;          /* 2: int2+重排；4: int4+重排；8: int8 回退 */
    uint8_t *lm_wq;       /* 量化权重 [vocab, hidden/4]（q2）或 [vocab, hidden/2]（q4） */
    float *lm_gscale;     /* [vocab, lm_ng] 每组 f32 scale */
    int lm_group;         /* 分组列数 */
    int lm_ng;            /* 组数 */
    int8_t *lm_w;         /* int8 lm_head 权重（回退路径）[vocab, hidden] */
    float *lm_scale;      /* [vocab] 每行 f32 scale（回退路径） */
    float *final_norm;
    llm_layer *layers;
    llm_pool *pool;

    uint16_t *k_cache; /* f16 [n_layers][n_kv][ctx][head_dim]（P2-B：内存/读带宽减半） */
    uint16_t *v_cache;
    float *k_cache32;  /* f32 回退（BNN_KV_F32=1，质量 A/B 基准） */
    float *v_cache32;
    int kv_f32;

    /* scratch */
    float *x;
    float *h;
    float *q;
    float *k;
    float *v;
    float *att;
    float *o;
    float *g;
    float *u;
    float *m;
    int8_t *xq;
    float *scores;
    float *logits;
    float *cos_tab;
    float *sin_tab;

    /* 离线格式（.bnnllm）mmap：所有权归映射，权重/norm/lm_head 指针指向映射内 */
    int offline;
    void *off_map;
    size_t off_size;
    int off_fd;
    int embed_trim_ctr; /* 距离上次回收 embed mmap 页的 lm_head 次数 */

    bnn_llm_stats stats;
};

/* 滑动窗口 KV 上下文开关：BNN_CTX_WINDOW=n（n>0 只读最近 n 个 token，可连续滑过 ctx；
 * 未设/0 = 完整上下文，pos 仍须 < ctx）。返回钳制到 [0, ctx] 的窗口值。 */
static int llm_window_from_env(int ctx)
{
    const char *e = getenv("BNN_CTX_WINDOW");
    if (e == NULL || *e == '\0') {
        return 0;
    }
    int w = atoi(e);
    if (w < 0) {
        w = 0;
    }
    if (w > ctx) {
        w = ctx;
    }
    return w;
}

/* 滑动窗口开关：win<=0 关闭（完整上下文）；win>0 启用滑动窗口（大小钳制到 ctx）。
 * 可在加载后随时切换；加载时的默认值可由 BNN_CTX_WINDOW 指定。 */
int32_t bnn_llm_set_window(bnn_llm *m, int32_t win)
{
    if (m == NULL) {
        return -1;
    }
    if (win < 0) {
        win = 0;
    }
    if (win > m->ctx) {
        win = m->ctx;
    }
    m->win = (int)win;
    return 0;
}

int32_t bnn_llm_get_window(const bnn_llm *m)
{
    return m == NULL ? 0 : (int32_t)m->win;
}

/* ---------------------------------------------------------------- */
/* 小工具                                                            */
/* ---------------------------------------------------------------- */

static char *read_text_file(const char *path, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        llm_seterr(err, errlen, "无法打开 %s", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        llm_seterr(err, errlen, "定位 %s 失败", path);
        return NULL;
    }
    const long sz = ftell(f);
    if (sz <= 0 || sz > (16L << 20)) {
        fclose(f);
        llm_seterr(err, errlen, "%s 大小异常", path);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (buf == NULL) {
        fclose(f);
        llm_seterr(err, errlen, "内存不足");
        return NULL;
    }
    const size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[got] = '\0';
    if (got != (size_t)sz) {
        free(buf);
        llm_seterr(err, errlen, "读取 %s 不完整", path);
        return NULL;
    }
    return buf;
}

static int json_number(const char *s, const char *key, double *out)
{
    char pat[96];
    snprintf(pat, sizeof pat, "\"%s\"", key);
    const char *p = strstr(s, pat);
    if (p == NULL) {
        return 0;
    }
    p += strlen(pat);
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ':') {
        p++;
    }
    char *end = NULL;
    const double v = strtod(p, &end);
    if (end == p) {
        return 0;
    }
    *out = v;
    return 1;
}

/* ---------------------------------------------------------------- */
/* 权重定位与校验                                                     */
/* ---------------------------------------------------------------- */

static const llm_tensor *need_tensor(const llm_st *st, const char *name, const char *dtype,
                                     int ndim, const int64_t *shape, char *err, size_t errlen)
{
    const llm_tensor *t = llm_st_find(st, name);
    if (t == NULL) {
        llm_seterr(err, errlen, "缺少张量: %s", name);
        return NULL;
    }
    if (strcmp(t->dtype, dtype) != 0) {
        llm_seterr(err, errlen, "张量 %s dtype=%s，期望 %s", name, t->dtype, dtype);
        return NULL;
    }
    if (t->ndim != ndim) {
        llm_seterr(err, errlen, "张量 %s 维度数=%d，期望 %d", name, t->ndim, ndim);
        return NULL;
    }
    for (int i = 0; i < ndim; ++i) {
        if (t->shape[i] != shape[i]) {
            llm_seterr(err, errlen, "张量 %s 形状不符", name);
            return NULL;
        }
    }
    return t;
}

static float *load_norm_f32(const llm_st *st, const char *name, int n, char *err, size_t errlen)
{
    const int64_t shp[1] = {n};
    const llm_tensor *t = need_tensor(st, name, "BF16", 1, shp, err, errlen);
    if (t == NULL) {
        return NULL;
    }
    if (t->len != (uint64_t)n * 2u) {
        llm_seterr(err, errlen, "norm %s 字节数不符", name);
        return NULL;
    }
    float *w = (float *)malloc((size_t)n * sizeof(float));
    if (w == NULL) {
        llm_seterr(err, errlen, "norm 分配失败");
        return NULL;
    }
    const uint8_t *raw = st->base + t->off;
    for (int i = 0; i < n; ++i) {
        w[i] = llm_bf16_at(raw, (size_t)i);
    }
    return w;
}

static int load_linear(const llm_st *st, const char *w_name, llm_pool *pool, int out, int in,
                       uint8_t **w_out, float *s_out, char *err, size_t errlen)
{
    const int64_t shp[2] = {out / 4, in};
    const llm_tensor *t = need_tensor(st, w_name, "U8", 2, shp, err, errlen);
    if (t == NULL) {
        return 0;
    }
    if (t->len != (uint64_t)(out / 4) * (uint64_t)in) {
        llm_seterr(err, errlen, "三值权重 %s 字节数不符", w_name);
        return 0;
    }
    char sname[256];
    snprintf(sname, sizeof sname, "%s_scale", w_name);
    const int64_t s1[1] = {1};
    const llm_tensor *ts = need_tensor(st, sname, "BF16", 1, s1, err, errlen);
    if (ts == NULL) {
        return 0;
    }
    if (ts->len != 2) {
        llm_seterr(err, errlen, "weight_scale %s 字节数不符", sname);
        return 0;
    }
    /* 直接转换成 base-3 逐行打包（5 trit/字节，512 vs 1280 字节/2560 列行），
     * 64 字节对齐分配；转换在加载期由线程池并行完成。 */
    const int M = llm_b3_rowbytes(in);
    const uint64_t bytes64 = (uint64_t)out * (uint64_t)M;
    if (bytes64 == 0 || bytes64 > (uint64_t)SIZE_MAX) {
        llm_seterr(err, errlen, "权重 %s 尺寸溢出", w_name);
        return 0;
    }
    const size_t bytes = (size_t)bytes64;
    void *buf = NULL;
    if (posix_memalign(&buf, 64, bytes < 64u ? 64u : bytes) != 0 || buf == NULL) {
        llm_seterr(err, errlen, "权重 %s 对齐分配失败", w_name);
        return 0;
    }
    llm_pack2_to_b3(pool, st->base + t->off, out, in, (uint8_t *)buf);
    *w_out = (uint8_t *)buf;
    *s_out = llm_bf16_scalar(st->base + ts->off);
    return 1;
}

/* ---------------------------------------------------------------- */
/* 加载 / 释放                                                        */
/* ---------------------------------------------------------------- */

#define FAIL_LOAD(...)                                                                           \
    do {                                                                                         \
        llm_seterr(err, errlen, __VA_ARGS__);                                                    \
        bnn_llm_free(m);                                                                         \
        return NULL;                                                                             \
    } while (0)

/* ---------------------------------------------------------------- */
/* 离线对齐格式 .bnnllm（P2-B）：mmap 直读，免加载期转换/拷贝            */
/* ---------------------------------------------------------------- */

#define BNNLLM_MAGIC "BNNLLM01"
#define BNNLLM_VERSION 1u

typedef struct {
    char magic[8];
    uint32_t version;
    uint32_t header_size;
    int32_t hidden, n_layers, n_heads, n_kv, head_dim, ffn, vocab, max_pos;
    float rms_eps, rope_theta;
    int32_t lm_mode, lm_group, lm_ng, lm_rowbytes;
    int32_t b3_m_hidden, b3_m_ffn;
    int32_t reserved0[4];
    uint64_t total_size;
    uint8_t reserved[64];
} bnnllm_header;

typedef struct {
    size_t embed, final_norm, lm_w, lm_gscale;
    size_t layers, layer_stride;
    size_t l_in_norm, l_post_norm, l_attn_norm, l_ffn_norm;
    size_t l_q, l_k, l_v, l_o, l_gate, l_up, l_down;
    size_t l_scales;
    size_t total;
} bnnllm_layout;

static size_t bnnllm_al64(size_t x)
{
    return (x + 63u) & ~(size_t)63u;
}

static void bnnllm_layout_compute(const bnnllm_header *h, bnnllm_layout *ly)
{
    const size_t hidden = (size_t)h->hidden;
    const size_t ffn = (size_t)h->ffn;
    const size_t vocab = (size_t)h->vocab;
    const size_t kv_dim = (size_t)h->n_kv * (size_t)h->head_dim;
    const size_t Mh = (size_t)h->b3_m_hidden;
    const size_t Mf = (size_t)h->b3_m_ffn;
    size_t off = bnnllm_al64(sizeof(bnnllm_header));
    ly->embed = off;
    off = bnnllm_al64(off + vocab * hidden * 2u);
    ly->final_norm = off;
    off = bnnllm_al64(off + hidden * 4u);
    size_t loff = 0;
    ly->l_in_norm = loff;
    loff = bnnllm_al64(loff + hidden * 4u);
    ly->l_post_norm = loff;
    loff = bnnllm_al64(loff + hidden * 4u);
    ly->l_attn_norm = loff;
    loff = bnnllm_al64(loff + hidden * 4u);
    ly->l_ffn_norm = loff;
    loff = bnnllm_al64(loff + ffn * 4u);
    ly->l_q = loff;
    loff = bnnllm_al64(loff + hidden * Mh);
    ly->l_k = loff;
    loff = bnnllm_al64(loff + kv_dim * Mh);
    ly->l_v = loff;
    loff = bnnllm_al64(loff + kv_dim * Mh);
    ly->l_o = loff;
    loff = bnnllm_al64(loff + hidden * Mh);
    ly->l_gate = loff;
    loff = bnnllm_al64(loff + ffn * Mh);
    ly->l_up = loff;
    loff = bnnllm_al64(loff + ffn * Mh);
    ly->l_down = loff;
    loff = bnnllm_al64(loff + hidden * Mf);
    ly->l_scales = loff;
    loff = bnnllm_al64(loff + 8u * 4u);
    ly->layer_stride = loff;
    ly->layers = bnnllm_al64(off);
    off = ly->layers + (size_t)h->n_layers * ly->layer_stride;
    off = bnnllm_al64(off);
    ly->lm_w = off;
    off = bnnllm_al64(off + vocab * (size_t)h->lm_rowbytes);
    ly->lm_gscale = off;
    off = bnnllm_al64(off + vocab * (size_t)h->lm_ng * 4u);
    ly->total = off;
}

static void *llm_aligned_alloc(size_t bytes)
{
    void *buf = NULL;
    if (posix_memalign(&buf, 64, bytes < 64u ? 64u : bytes) != 0 || buf == NULL) {
        return NULL;
    }
    return buf;
}

static float *llm_float_alloc(size_t n)
{
    return (float *)malloc(n * sizeof(float));
}

static void llm_advise_nohuge(void *ptr, size_t bytes)
{
#if defined(MADV_NOHUGEPAGE)
    const long psl = sysconf(_SC_PAGESIZE);
    if (psl <= 0 || ptr == NULL || bytes == 0) {
        return;
    }
    const uintptr_t ps = (uintptr_t)psl;
    const uintptr_t s = (uintptr_t)ptr & ~(ps - 1u);
    const uintptr_t e = ((uintptr_t)ptr + bytes + ps - 1u) & ~(ps - 1u);
    (void)madvise((void *)s, (size_t)(e - s), MADV_NOHUGEPAGE);
#else
    (void)ptr;
    (void)bytes;
#endif
}

/* KV cache 初始化策略：
 *   - 默认（BNN_KV_LAZY 未设置/1）：关 THP（MADV_NOHUGEPAGE），只预触前
 *     BNN_KV_PRETOUCH_TOKENS=128 个位置对应的页（≈9.4 MiB），其余位置在
 *     用到时按 4K 页按需提交。短/中上下文（≤128 token）推理期零缺页，
 *     常驻内存从整块 75 MiB 降到 ~9.4 MiB，并随上下文线性增长到上限 75 MiB。
 *   - BNN_KV_LAZY=0：恢复旧行为（加载期整块预触 + THP，75 MiB 常驻）。
 *   - BNN_KV_PRETOUCH_TOKENS=0：完全不预触（纯按需）。 */
static void llm_kv_prepare(bnn_llm *m, size_t kv_elems)
{
    const char *e = getenv("BNN_KV_LAZY");
    const int lazy = (e != NULL) ? (atoi(e) != 0) : 1;
    if (lazy) {
        if (m->kv_f32) {
            llm_advise_nohuge(m->k_cache32, kv_elems * sizeof(float));
            llm_advise_nohuge(m->v_cache32, kv_elems * sizeof(float));
        } else {
            llm_advise_nohuge(m->k_cache, kv_elems * sizeof(uint16_t));
            llm_advise_nohuge(m->v_cache, kv_elems * sizeof(uint16_t));
        }
        long npos = 128;
        const char *pt = getenv("BNN_KV_PRETOUCH_TOKENS");
        if (pt != NULL) {
            npos = atol(pt);
        }
        if (npos > m->ctx) {
            npos = m->ctx;
        }
        if (npos <= 0 || m->n_layers <= 0 || m->n_kv <= 0 || m->head_dim <= 0) {
            return;
        }
        const size_t per_pos = (size_t)m->head_dim;
        const size_t region = (size_t)m->ctx * per_pos;
        const size_t elems = (size_t)npos * per_pos;
        const long psl = sysconf(_SC_PAGESIZE);
        const size_t pbytes = psl > 0 ? (size_t)psl : 4096u;
        const size_t esz = m->kv_f32 ? sizeof(float) : sizeof(uint16_t);
        const size_t step = pbytes / esz; /* 每页只写一个元素触发提交 */
        for (int l = 0; l < m->n_layers; ++l) {
            for (int kv = 0; kv < m->n_kv; ++kv) {
                const size_t base = ((size_t)l * (size_t)m->n_kv + (size_t)kv) * region;
                if (m->kv_f32) {
                    for (size_t i = 0; i < elems; i += step) {
                        m->k_cache32[base + i] = 0.0f;
                        m->v_cache32[base + i] = 0.0f;
                    }
                    m->k_cache32[base + elems - 1] = 0.0f;
                    m->v_cache32[base + elems - 1] = 0.0f;
                } else {
                    for (size_t i = 0; i < elems; i += step) {
                        m->k_cache[base + i] = 0u;
                        m->v_cache[base + i] = 0u;
                    }
                    m->k_cache[base + elems - 1] = 0u;
                    m->v_cache[base + elems - 1] = 0u;
                }
            }
        }
        return;
    }
    const size_t step = 1024;
    if (m->kv_f32) {
        for (size_t i = 0; i < kv_elems; i += step) {
            m->k_cache32[i] = 0.0f;
            m->v_cache32[i] = 0.0f;
        }
        m->k_cache32[kv_elems - 1] = 0.0f;
        m->v_cache32[kv_elems - 1] = 0.0f;
    } else {
        for (size_t i = 0; i < kv_elems; i += step) {
            m->k_cache[i] = 0u;
            m->v_cache[i] = 0u;
        }
        m->k_cache[kv_elems - 1] = 0u;
        m->v_cache[kv_elems - 1] = 0u;
    }
}

typedef struct {
    const void *src;
    void *dst;
    size_t bytes;
} llm_copy_task;

typedef struct {
    const llm_copy_task *tasks;
    int n;
    size_t total;
} llm_copy_job;

static void llm_copy_worker(void *vp, int tid, int nt)
{
    const llm_copy_job *j = (const llm_copy_job *)vp;
    const size_t b0 = (j->total * (size_t)tid) / (size_t)nt;
    const size_t b1 = (j->total * (size_t)(tid + 1)) / (size_t)nt;
    size_t cur = 0;
    for (int i = 0; i < j->n && cur < b1; ++i) {
        const size_t e = cur + j->tasks[i].bytes;
        if (e > b0) {
            const size_t off = b0 > cur ? b0 - cur : 0;
            const size_t end = (b1 < e ? b1 : e) - cur;
            if (end > off) {
                memcpy((uint8_t *)j->tasks[i].dst + off,
                       (const uint8_t *)j->tasks[i].src + off, end - off);
            }
        }
        cur = e;
    }
}

static bnn_llm *load_offline(const char *model_dir, int hidden, int n_layers, int n_heads,
                             int n_kv, int head_dim, int ffn, int vocab, int max_pos, float eps,
                             float theta, int ctx, int threads, int req_mode, char *err,
                             size_t errlen)
{
    char path[4096];
    snprintf(path, sizeof path, "%s/model.bnnllm", model_dir);
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        return NULL;
    }
    struct stat stbuf;
    if (fstat(fd, &stbuf) != 0 || (size_t)stbuf.st_size < sizeof(bnnllm_header)) {
        close(fd);
        return NULL;
    }
    const size_t fsize = (size_t)stbuf.st_size;
    void *map = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        close(fd);
        return NULL;
    }
    bnnllm_header h;
    memcpy(&h, map, sizeof h);
    if (memcmp(h.magic, BNNLLM_MAGIC, 8) != 0 || h.version != BNNLLM_VERSION ||
        h.header_size != (uint32_t)sizeof(bnnllm_header) || h.hidden != hidden ||
        h.n_layers != n_layers || h.n_heads != n_heads || h.n_kv != n_kv ||
        h.head_dim != head_dim || h.ffn != ffn || h.vocab != vocab || h.max_pos != max_pos ||
        (req_mode != 0 && h.lm_mode != req_mode) || (h.lm_group != 128 && h.lm_group != 256) ||
        h.b3_m_hidden != llm_b3_rowbytes(hidden) || h.b3_m_ffn != llm_b3_rowbytes(ffn)) {
        munmap(map, fsize);
        close(fd);
        return NULL;
    }
    bnnllm_layout ly;
    bnnllm_layout_compute(&h, &ly);
    if (h.total_size > fsize || ly.total > fsize) {
        munmap(map, fsize);
        close(fd);
        return NULL;
    }

    bnn_llm *m = (bnn_llm *)calloc(1, sizeof *m);
    if (m == NULL) {
        munmap(map, fsize);
        close(fd);
        llm_seterr(err, errlen, "内存不足");
        return NULL;
    }
    m->st.fd = -1;
    m->offline = 2; /* 混合：embed 直接指向 mmap；权重/norm/lm_head 复制到 THP 堆 */
    m->off_map = map;
    m->off_size = fsize;
    m->off_fd = fd;
    m->hidden = hidden;
    m->n_layers = n_layers;
    m->n_heads = n_heads;
    m->n_kv = n_kv;
    m->head_dim = head_dim;
    m->ffn = ffn;
    m->vocab = vocab;
    m->max_pos = max_pos;
    m->ctx = ctx;
    m->win = llm_window_from_env(ctx);
    m->threads = threads;
    m->rms_eps = eps;
    m->rope_theta = theta;
    m->pool = llm_pool_new(threads);
    if (m->pool == NULL) {
        llm_seterr(err, errlen, "线程池创建失败");
        bnn_llm_free(m);
        return NULL;
    }
    m->threads = llm_pool_threads(m->pool);

    const uint8_t *base = (const uint8_t *)map;
    /* embed（656 MB，按 token 稀疏访问）保留在 mmap；热权重复制到对齐堆（THP 2MB
     * 大页，比文件映射 4KB 页少 TLB miss，decode 更快；复制约 500 MB ≈ 数十 ms）。 */
    m->embed = base + ly.embed;
    const size_t hidd = (size_t)hidden;
    const size_t ffnz = (size_t)ffn;
    const size_t kv_dimz = (size_t)n_kv * (size_t)head_dim;
    const size_t Mh = (size_t)h.b3_m_hidden;
    const size_t Mf = (size_t)h.b3_m_ffn;
    m->lm_mode = (req_mode == 0) ? 0 : h.lm_mode;
    m->lm_group = h.lm_group;
    m->lm_ng = h.lm_ng;
    const int max_tasks = 64 + n_layers * 11;
    llm_copy_task *tasks = (llm_copy_task *)malloc((size_t)max_tasks * sizeof(llm_copy_task));
    if (tasks == NULL) {
        llm_seterr(err, errlen, "离线复制任务分配失败");
        bnn_llm_free(m);
        return NULL;
    }
    int ntask = 0;
    int bad = 0;
#define BNNLLM_TASK(SRC, DST, BYTES)                                                             \
    do {                                                                                         \
        tasks[ntask++] = (llm_copy_task){(const void *)(SRC), (DST), (BYTES)};                   \
    } while (0)
    m->final_norm = llm_float_alloc(hidd);
    if (m->lm_mode != 0) {
        m->lm_wq = (uint8_t *)llm_aligned_alloc((size_t)vocab * (size_t)h.lm_rowbytes);
        m->lm_gscale = llm_float_alloc((size_t)vocab * (size_t)h.lm_ng);
    }
    m->layers = (llm_layer *)calloc((size_t)n_layers, sizeof(llm_layer));
    if (m->final_norm == NULL || (m->lm_mode != 0 && (m->lm_wq == NULL || m->lm_gscale == NULL)) ||
        m->layers == NULL) {
        bad = 1;
    }
    if (!bad) {
        /* 任务按文件偏移升序排列，便于分块复制后立即回收对应源页 */
        BNNLLM_TASK(base + ly.final_norm, m->final_norm, hidd * sizeof(float));
        for (int l = 0; l < n_layers && !bad; ++l) {
            llm_layer *L = &m->layers[l];
            const uint8_t *lb = base + ly.layers + (size_t)l * ly.layer_stride;
            const float *sc = (const float *)(const void *)(lb + ly.l_scales);
            L->in_norm = llm_float_alloc(hidd);
            L->post_norm = llm_float_alloc(hidd);
            L->attn_sub_norm = llm_float_alloc(hidd);
            L->ffn_sub_norm = llm_float_alloc(ffnz);
            L->q_w = (uint8_t *)llm_aligned_alloc(hidd * Mh);
            L->k_w = (uint8_t *)llm_aligned_alloc(kv_dimz * Mh);
            L->v_w = (uint8_t *)llm_aligned_alloc(kv_dimz * Mh);
            L->o_w = (uint8_t *)llm_aligned_alloc(hidd * Mh);
            L->gate_w = (uint8_t *)llm_aligned_alloc(ffnz * Mh);
            L->up_w = (uint8_t *)llm_aligned_alloc(ffnz * Mh);
            L->down_w = (uint8_t *)llm_aligned_alloc(hidd * Mf);
            L->q_s = sc[0];
            L->k_s = sc[1];
            L->v_s = sc[2];
            L->o_s = sc[3];
            L->gate_s = sc[4];
            L->up_s = sc[5];
            L->down_s = sc[6];
            if (L->in_norm == NULL || L->post_norm == NULL || L->attn_sub_norm == NULL ||
                L->ffn_sub_norm == NULL || L->q_w == NULL || L->k_w == NULL || L->v_w == NULL ||
                L->o_w == NULL || L->gate_w == NULL || L->up_w == NULL || L->down_w == NULL) {
                bad = 1;
                break;
            }
            BNNLLM_TASK(lb + ly.l_in_norm, L->in_norm, hidd * sizeof(float));
            BNNLLM_TASK(lb + ly.l_post_norm, L->post_norm, hidd * sizeof(float));
            BNNLLM_TASK(lb + ly.l_attn_norm, L->attn_sub_norm, hidd * sizeof(float));
            BNNLLM_TASK(lb + ly.l_ffn_norm, L->ffn_sub_norm, ffnz * sizeof(float));
            BNNLLM_TASK(lb + ly.l_q, L->q_w, hidd * Mh);
            BNNLLM_TASK(lb + ly.l_k, L->k_w, kv_dimz * Mh);
            BNNLLM_TASK(lb + ly.l_v, L->v_w, kv_dimz * Mh);
            BNNLLM_TASK(lb + ly.l_o, L->o_w, hidd * Mh);
            BNNLLM_TASK(lb + ly.l_gate, L->gate_w, ffnz * Mh);
            BNNLLM_TASK(lb + ly.l_up, L->up_w, ffnz * Mh);
            BNNLLM_TASK(lb + ly.l_down, L->down_w, hidd * Mf);
        }
        if (!bad && m->lm_mode != 0) {
            const size_t lwb = (size_t)vocab * (size_t)h.lm_rowbytes;
            /* lm_head 按小块拆分复制，避免单块源页在回收前同时驻留 */
            const size_t lm_chunk = 16u * 1024u * 1024u;
            for (size_t off = 0; off < lwb; off += lm_chunk) {
                const size_t n = (lwb - off) < lm_chunk ? (lwb - off) : lm_chunk;
                BNNLLM_TASK(base + ly.lm_w + off, m->lm_wq + off, n);
            }
            const size_t lsb = (size_t)vocab * (size_t)h.lm_ng * sizeof(float);
            BNNLLM_TASK(base + ly.lm_gscale, m->lm_gscale, lsb);
        }
    }
#undef BNNLLM_TASK
    if (bad) {
        free(tasks);
        llm_seterr(err, errlen, "离线权重复制分配失败");
        bnn_llm_free(m);
        return NULL;
    }
    {
        /* 分块复制：每块 ≤16 MiB，复制完成后立即 madvise(MADV_DONTNEED)
         * 丢弃已复制源页。此前一次性复制后源页一直留在 RSS（≈563 MiB 双份），
         * 分块回收同时把加载峰值从 ≈2× 热权重降到 ≈1× + 单块。 */
        size_t kChunk = 16u * 1024u * 1024u;
        const char *ce = getenv("BNN_COPY_CHUNK_MB");
        if (ce != NULL) {
            const long mb = atol(ce);
            if (mb > 0) {
                kChunk = (size_t)mb * 1024u * 1024u;
            }
        }
        const int release_src = getenv("BNN_NO_MMAP_RELEASE") == NULL;
        const long psize_l = sysconf(_SC_PAGESIZE);
        const uintptr_t psize = psize_l > 0 ? (uintptr_t)psize_l : 4096u;
        size_t ti = 0;
        while (ti < (size_t)ntask) {
            size_t tj = ti;
            size_t cbytes = 0;
            while (tj < (size_t)ntask) {
                const size_t b = tasks[tj].bytes;
                if (tj > ti && cbytes + b > kChunk) {
                    break;
                }
                cbytes += b;
                tj++;
            }
            llm_copy_job job = {tasks + ti, (int)(tj - ti), cbytes};
            if (m->threads > 1) {
                llm_pool_run(m->pool, llm_copy_worker, &job);
            } else {
                llm_copy_worker(&job, 0, 1);
            }
#ifdef MADV_DONTNEED
            if (release_src && psize >= 4096u) {
                const uintptr_t s = (uintptr_t)tasks[ti].src;
                const uintptr_t e = (uintptr_t)tasks[tj - 1].src + tasks[tj - 1].bytes;
                const uintptr_t sa = (s + (psize - 1u)) & ~(psize - 1u);
                const uintptr_t ea = e & ~(psize - 1u);
                if (ea > sa) {
                    (void)madvise((void *)sa, (size_t)(ea - sa), MADV_DONTNEED);
                }
            }
#endif
            ti = tj;
        }
    }
    free(tasks);

    /* KV cache 与临时缓冲（与在线路径一致；BNN_KV_F32=1 时使用 f32 回退） */
    m->kv_f32 = getenv("BNN_KV_F32") != NULL ? 1 : 0;
    const uint64_t kv_elems64 = (uint64_t)n_layers * (uint64_t)n_kv * (uint64_t)ctx *
                                (uint64_t)head_dim;
    if (kv_elems64 > (uint64_t)SIZE_MAX / (m->kv_f32 ? sizeof(float) : sizeof(uint16_t))) {
        llm_seterr(err, errlen, "ctx 过大，KV cache 溢出");
        bnn_llm_free(m);
        return NULL;
    }
    const size_t kv_elems = (size_t)kv_elems64;
    if (m->kv_f32) {
        m->k_cache32 = (float *)calloc(kv_elems, sizeof(float));
        m->v_cache32 = (float *)calloc(kv_elems, sizeof(float));
    } else {
        m->k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        m->v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    }
    const int max_in = hidden > ffn ? hidden : ffn;
    const int max_plen = 5 * llm_b3_rowbytes(max_in);
    const int kv_dim = n_kv * head_dim;
    m->x = (float *)malloc((size_t)hidden * sizeof(float));
    m->h = (float *)malloc((size_t)hidden * sizeof(float));
    m->q = (float *)malloc((size_t)hidden * sizeof(float));
    m->k = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->v = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->att = (float *)malloc((size_t)hidden * sizeof(float));
    m->o = (float *)malloc((size_t)hidden * sizeof(float));
    m->g = (float *)malloc((size_t)ffn * sizeof(float));
    m->u = (float *)malloc((size_t)ffn * sizeof(float));
    m->m = (float *)malloc((size_t)ffn * sizeof(float));
    m->xq = (int8_t *)malloc((size_t)max_plen);
    m->scores = (float *)malloc((size_t)m->threads * (size_t)ctx * sizeof(float));
    m->logits = (float *)malloc((size_t)vocab * sizeof(float));
    m->cos_tab = (float *)malloc((size_t)max_pos * (size_t)(head_dim / 2) * sizeof(float));
    m->sin_tab = (float *)malloc((size_t)max_pos * (size_t)(head_dim / 2) * sizeof(float));
    if ((m->kv_f32 ? (m->k_cache32 == NULL || m->v_cache32 == NULL)
                   : (m->k_cache == NULL || m->v_cache == NULL)) ||
        m->x == NULL || m->h == NULL || m->q == NULL || m->k == NULL || m->v == NULL ||
        m->att == NULL || m->o == NULL || m->g == NULL || m->u == NULL || m->m == NULL ||
        m->xq == NULL || m->scores == NULL || m->logits == NULL || m->cos_tab == NULL ||
        m->sin_tab == NULL) {
        llm_seterr(err, errlen, "激活/KV 缓冲分配失败（可用内存不足？）");
        bnn_llm_free(m);
        return NULL;
    }
    llm_rope_build(m->cos_tab, m->sin_tab, head_dim / 2, max_pos, theta);
    llm_kv_prepare(m, kv_elems);
    m->stats.n_layers = n_layers;
    m->stats.hidden = hidden;
    m->stats.n_heads = n_heads;
    m->stats.n_kv_heads = n_kv;
    m->stats.head_dim = head_dim;
    m->stats.ffn = ffn;
    m->stats.vocab = vocab;
    m->stats.ctx = ctx;
    m->stats.max_pos = max_pos;
    m->stats.threads = m->threads;
    m->stats.isa_avx2 = llm_has_avx2();
    return m;
}

/* 写入带对齐间隙的辅助：cur 为当前文件偏移 */
static int bnnllm_write_at(FILE *f, size_t *cur, size_t off, const void *data, size_t len)
{
    if (off < *cur) {
        return 0;
    }
    if (off > *cur) {
        static const uint8_t zeros[4096] = {0};
        size_t gap = off - *cur;
        while (gap > 0) {
            const size_t n = gap < sizeof zeros ? gap : sizeof zeros;
            if (fwrite(zeros, 1, n, f) != n) {
                return 0;
            }
            gap -= n;
        }
        *cur = off;
    }
    if (len > 0 && fwrite(data, 1, len, f) != len) {
        return 0;
    }
    *cur += len;
    return 1;
}

int32_t bnn_llm_convert(const char *model_dir, const char *out_path, int32_t lm_mode,
                        char *err, size_t errlen)
{
    if (model_dir == NULL || out_path == NULL) {
        llm_seterr(err, errlen, "convert: 参数为空");
        return BNN_ERR_ARG;
    }
    if (lm_mode != 4 && lm_mode != 3) {
        lm_mode = 2;
    }
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    int th = ncpu > 1 ? (int)(ncpu / 2) : 1;
    if (th < 1) th = 1;
    if (th > 8) th = 8;
    g_no_offline = 1;
    g_force_lm_mode = lm_mode;
    bnn_llm *m = bnn_llm_load(model_dir, 1, th, err, errlen);
    g_no_offline = 0;
    g_force_lm_mode = -1;
    if (m == NULL) {
        return BNN_ERR_IO;
    }
    bnnllm_header h;
    memset(&h, 0, sizeof h);
    memcpy(h.magic, BNNLLM_MAGIC, 8);
    h.version = BNNLLM_VERSION;
    h.header_size = (uint32_t)sizeof h;
    h.hidden = m->hidden;
    h.n_layers = m->n_layers;
    h.n_heads = m->n_heads;
    h.n_kv = m->n_kv;
    h.head_dim = m->head_dim;
    h.ffn = m->ffn;
    h.vocab = m->vocab;
    h.max_pos = m->max_pos;
    h.rms_eps = m->rms_eps;
    h.rope_theta = m->rope_theta;
    h.lm_mode = m->lm_mode;
    h.lm_group = m->lm_group;
    h.lm_ng = m->lm_ng;
    h.lm_rowbytes = (m->lm_mode == 2) ? (m->hidden / 4)
                    : (m->lm_mode == 3) ? ((m->hidden / 128) * 48)
                                        : (m->hidden / 2);
    h.b3_m_hidden = llm_b3_rowbytes(m->hidden);
    h.b3_m_ffn = llm_b3_rowbytes(m->ffn);
    bnnllm_layout ly;
    bnnllm_layout_compute(&h, &ly);
    h.total_size = (uint64_t)ly.total;

    FILE *f = fopen(out_path, "wb");
    if (f == NULL) {
        llm_seterr(err, errlen, "convert: 无法写入 %s", out_path);
        bnn_llm_free(m);
        return BNN_ERR_IO;
    }
    size_t cur = 0;
    int ok = bnnllm_write_at(f, &cur, 0, &h, sizeof h);
    const size_t hidden = (size_t)m->hidden;
    const size_t ffn = (size_t)m->ffn;
    const size_t vocab = (size_t)m->vocab;
    const size_t kv_dim = (size_t)m->n_kv * (size_t)m->head_dim;
    const size_t Mh = (size_t)h.b3_m_hidden;
    const size_t Mf = (size_t)h.b3_m_ffn;
    if (ok) {
        ok = bnnllm_write_at(f, &cur, ly.embed, m->embed, vocab * hidden * 2u) &&
             bnnllm_write_at(f, &cur, ly.final_norm, m->final_norm, hidden * 4u);
    }
    for (int l = 0; l < m->n_layers && ok; ++l) {
        const llm_layer *L = &m->layers[l];
        const size_t lb = ly.layers + (size_t)l * ly.layer_stride;
        const float sc[8] = {L->q_s, L->k_s, L->v_s, L->o_s, L->gate_s, L->up_s, L->down_s, 0.0f};
        ok = bnnllm_write_at(f, &cur, lb + ly.l_in_norm, L->in_norm, hidden * 4u) &&
             bnnllm_write_at(f, &cur, lb + ly.l_post_norm, L->post_norm, hidden * 4u) &&
             bnnllm_write_at(f, &cur, lb + ly.l_attn_norm, L->attn_sub_norm, hidden * 4u) &&
             bnnllm_write_at(f, &cur, lb + ly.l_ffn_norm, L->ffn_sub_norm, ffn * 4u) &&
             bnnllm_write_at(f, &cur, lb + ly.l_q, L->q_w, hidden * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_k, L->k_w, kv_dim * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_v, L->v_w, kv_dim * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_o, L->o_w, hidden * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_gate, L->gate_w, ffn * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_up, L->up_w, ffn * Mh) &&
             bnnllm_write_at(f, &cur, lb + ly.l_down, L->down_w, hidden * Mf) &&
             bnnllm_write_at(f, &cur, lb + ly.l_scales, sc, sizeof sc);
    }
    if (ok) {
        ok = bnnllm_write_at(f, &cur, ly.lm_w, m->lm_wq, vocab * (size_t)h.lm_rowbytes) &&
             bnnllm_write_at(f, &cur, ly.lm_gscale, m->lm_gscale,
                             vocab * (size_t)h.lm_ng * 4u);
    }
    if (ok && cur < ly.total) {
        ok = bnnllm_write_at(f, &cur, ly.total, NULL, 0);
    }
    if (fclose(f) != 0) {
        ok = 0;
    }
    bnn_llm_free(m);
    if (!ok) {
        llm_seterr(err, errlen, "convert: 写文件失败 %s", out_path);
        return BNN_ERR_IO;
    }
    return 0;
}

bnn_llm *bnn_llm_load(const char *model_dir, int32_t ctx, int32_t threads, char *err,
                      size_t errlen)
{
    if (model_dir == NULL) {
        llm_seterr(err, errlen, "model_dir 为空");
        return NULL;
    }
    char path[4096];
    snprintf(path, sizeof path, "%s/config.json", model_dir);
    char *cfg = read_text_file(path, err, errlen);
    if (cfg == NULL) {
        return NULL;
    }

    double v;
    int hidden = 2560, n_layers = 30, n_heads = 20, n_kv = 5, ffn = 6912, vocab = 128256;
    int max_pos = 4096;
    double eps = 1e-5, theta = 500000.0;
    if (json_number(cfg, "hidden_size", &v)) hidden = (int)v;
    if (json_number(cfg, "num_hidden_layers", &v)) n_layers = (int)v;
    if (json_number(cfg, "num_attention_heads", &v)) n_heads = (int)v;
    if (json_number(cfg, "num_key_value_heads", &v)) n_kv = (int)v;
    if (json_number(cfg, "intermediate_size", &v)) ffn = (int)v;
    if (json_number(cfg, "vocab_size", &v)) vocab = (int)v;
    if (json_number(cfg, "max_position_embeddings", &v)) max_pos = (int)v;
    if (json_number(cfg, "rms_norm_eps", &v)) eps = v;
    if (json_number(cfg, "rope_theta", &v)) theta = v;
    free(cfg);

    if (hidden <= 0 || n_layers <= 0 || n_heads <= 0 || n_kv <= 0 || ffn <= 0 || vocab <= 0 ||
        hidden % n_heads != 0 || n_heads % n_kv != 0) {
        llm_seterr(err, errlen, "config.json 维度非法");
        return NULL;
    }
    if (ctx <= 0) {
        ctx = 1024;
    }
    if (ctx > max_pos) {
        ctx = max_pos;
    }
    if (threads <= 0) {
        threads = 1;
    }

    /* 优先 .bnnllm 离线格式（mmap + 并行复制热权重）；不存在或模式不符则回退 safetensors */
    if (!g_no_offline && getenv("BNN_NO_OFFLINE") == NULL) {
        /* 默认 int4（质量优先，PPL 保留 >99%）；BNN_LM_MODE=2/3/0 可切换 */
        const char *me = getenv("BNN_LM_MODE");
        int req_mode = 4;
        if (me != NULL) {
            const int mv = atoi(me);
            if (mv == 2 || mv == 3 || mv == 4 || mv == 0) {
                req_mode = mv;
            }
        }
        if (g_force_lm_mode >= 0) {
            req_mode = g_force_lm_mode;
        }
        bnn_llm *mo = load_offline(model_dir, hidden, n_layers, n_heads, n_kv, hidden / n_heads,
                                   ffn, vocab, max_pos, (float)eps, (float)theta, ctx, threads,
                                   req_mode, err, errlen);
        if (mo != NULL) {
            return mo;
        }
    }

    bnn_llm *m = (bnn_llm *)calloc(1, sizeof *m);
    if (m == NULL) {
        llm_seterr(err, errlen, "内存不足");
        return NULL;
    }
    m->st.fd = -1;
    m->off_fd = -1;
    m->hidden = hidden;
    m->n_layers = n_layers;
    m->n_heads = n_heads;
    m->n_kv = n_kv;
    m->head_dim = hidden / n_heads;
    m->ffn = ffn;
    m->vocab = vocab;
    m->max_pos = max_pos;
    m->ctx = ctx;
    m->win = llm_window_from_env(ctx);
    m->threads = threads;
    m->rms_eps = (float)eps;
    m->rope_theta = (float)theta;

    /* 线程池在加载早期创建：权重 base-3 转换、lm_head 量化、KV 预触都并行做 */
    m->pool = llm_pool_new(threads);
    if (m->pool == NULL) {
        FAIL_LOAD("线程池创建失败");
    }
    m->threads = llm_pool_threads(m->pool);

    const int head_dim = m->head_dim;
    const int kv_dim = n_kv * head_dim;

    snprintf(path, sizeof path, "%s/model.safetensors", model_dir);
    if (!llm_st_open(&m->st, path, err, errlen)) {
        bnn_llm_free(m);
        return NULL;
    }

    /* embed_tokens（tied lm_head） */
    {
        const int64_t shp[2] = {vocab, hidden};
        const llm_tensor *t =
            need_tensor(&m->st, "model.embed_tokens.weight", "BF16", 2, shp, err, errlen);
        if (t == NULL) {
            FAIL_LOAD("模型结构校验失败（embed_tokens）");
        }
        if (t->len != (uint64_t)vocab * (uint64_t)hidden * 2u) {
            FAIL_LOAD("embed_tokens 字节数不符");
        }
        m->embed = m->st.base + t->off;
    }

    m->final_norm = load_norm_f32(&m->st, "model.norm.weight", hidden, err, errlen);
    if (m->final_norm == NULL) {
        bnn_llm_free(m);
        return NULL;
    }

    m->layers = (llm_layer *)calloc((size_t)n_layers, sizeof(llm_layer));
    if (m->layers == NULL) {
        FAIL_LOAD("层权重表分配失败");
    }
    for (int l = 0; l < n_layers; ++l) {
        llm_layer *L = &m->layers[l];
        char name[256];
        snprintf(name, sizeof name, "model.layers.%d.input_layernorm.weight", l);
        L->in_norm = load_norm_f32(&m->st, name, hidden, err, errlen);
        snprintf(name, sizeof name, "model.layers.%d.post_attention_layernorm.weight", l);
        L->post_norm = load_norm_f32(&m->st, name, hidden, err, errlen);
        snprintf(name, sizeof name, "model.layers.%d.self_attn.attn_sub_norm.weight", l);
        L->attn_sub_norm = load_norm_f32(&m->st, name, hidden, err, errlen);
        snprintf(name, sizeof name, "model.layers.%d.mlp.ffn_sub_norm.weight", l);
        L->ffn_sub_norm = load_norm_f32(&m->st, name, ffn, err, errlen);
        if (L->in_norm == NULL || L->post_norm == NULL || L->attn_sub_norm == NULL ||
            L->ffn_sub_norm == NULL) {
            bnn_llm_free(m);
            return NULL;
        }

        snprintf(name, sizeof name, "model.layers.%d.self_attn.q_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, hidden, hidden, &L->q_w, &L->q_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.self_attn.k_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, kv_dim, hidden, &L->k_w, &L->k_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.self_attn.v_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, kv_dim, hidden, &L->v_w, &L->v_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.self_attn.o_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, hidden, hidden, &L->o_w, &L->o_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.mlp.gate_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, ffn, hidden, &L->gate_w, &L->gate_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.mlp.up_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, ffn, hidden, &L->up_w, &L->up_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
        snprintf(name, sizeof name, "model.layers.%d.mlp.down_proj.weight", l);
        if (!load_linear(&m->st, name, m->pool, hidden, ffn, &L->down_w, &L->down_s, err, errlen)) {
            bnn_llm_free(m);
            return NULL;
        }
    }

    /* KV cache（用 64 位中间量，兼容 32 位构建；BNN_KV_F32=1 时 f32 回退） */
    m->kv_f32 = getenv("BNN_KV_F32") != NULL ? 1 : 0;
    const uint64_t kv_elems64 = (uint64_t)n_layers * (uint64_t)n_kv * (uint64_t)ctx *
                                (uint64_t)head_dim;
    if (kv_elems64 > (uint64_t)SIZE_MAX / (m->kv_f32 ? sizeof(float) : sizeof(uint16_t))) {
        FAIL_LOAD("ctx 过大，KV cache 溢出");
    }
    const size_t kv_elems = (size_t)kv_elems64;
    if (m->kv_f32) {
        m->k_cache32 = (float *)calloc(kv_elems, sizeof(float));
        m->v_cache32 = (float *)calloc(kv_elems, sizeof(float));
    } else {
        m->k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        m->v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
    }
    /* 临时缓冲（xq 需容纳 base-3 量化后的零填充激活：5*M，M=align32(ceil(in/5))） */
    const int max_in = hidden > ffn ? hidden : ffn;
    const int max_plen = 5 * llm_b3_rowbytes(max_in);
    m->x = (float *)malloc((size_t)hidden * sizeof(float));
    m->h = (float *)malloc((size_t)hidden * sizeof(float));
    m->q = (float *)malloc((size_t)hidden * sizeof(float));
    m->k = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->v = (float *)malloc((size_t)kv_dim * sizeof(float));
    m->att = (float *)malloc((size_t)hidden * sizeof(float));
    m->o = (float *)malloc((size_t)hidden * sizeof(float));
    m->g = (float *)malloc((size_t)ffn * sizeof(float));
    m->u = (float *)malloc((size_t)ffn * sizeof(float));
    m->m = (float *)malloc((size_t)ffn * sizeof(float));
    m->xq = (int8_t *)malloc((size_t)max_plen);
    m->scores = (float *)malloc((size_t)m->threads * (size_t)ctx * sizeof(float));
    m->logits = (float *)malloc((size_t)vocab * sizeof(float));
    m->cos_tab = (float *)malloc((size_t)max_pos * (size_t)(head_dim / 2) * sizeof(float));
    m->sin_tab = (float *)malloc((size_t)max_pos * (size_t)(head_dim / 2) * sizeof(float));
    if ((m->kv_f32 ? (m->k_cache32 == NULL || m->v_cache32 == NULL)
                   : (m->k_cache == NULL || m->v_cache == NULL)) ||
        m->x == NULL || m->h == NULL || m->q == NULL || m->k == NULL || m->v == NULL ||
        m->att == NULL || m->o == NULL || m->g == NULL || m->u == NULL || m->m == NULL ||
        m->xq == NULL || m->scores == NULL || m->logits == NULL || m->cos_tab == NULL ||
        m->sin_tab == NULL) {
        FAIL_LOAD("激活/KV 缓冲分配失败（可用内存不足？）");
    }
    llm_rope_build(m->cos_tab, m->sin_tab, head_dim / 2, max_pos, m->rope_theta);

    llm_kv_prepare(m, kv_elems);

    /* tied lm_head：hidden 为 128 倍数时用 int2 分组量化 + top-256 BF16 重排
     * （每 token 权重 82 MB + 组 scale 10 MB，较 int4 的 174 MB 再减半；
     * 也可通过 BNN_LM_MODE=4 切回 int4），其余维度回退 int8。 */
    int lm_req = 4; /* 默认 int4；BNN_LM_MODE=2/3/0 可切换 */
    {
        const char *mode_env = getenv("BNN_LM_MODE");
        if (mode_env != NULL) {
            const int mv = atoi(mode_env);
            if (mv == 2 || mv == 3 || mv == 4 || mv == 0) {
                lm_req = mv;
            }
        }
        if (g_force_lm_mode >= 0) {
            lm_req = g_force_lm_mode;
        }
    }
    if (lm_req == 0) {
        m->lm_mode = 0; /* 精确 BF16 lm_head（质量基准/回退） */
    } else if (lm_req == 3 && hidden % 128 == 0) {
        m->lm_mode = 3;
        m->lm_group = (hidden % 256 == 0) ? 256 : 128;
        m->lm_ng = hidden / m->lm_group;
        void *lm_buf = NULL;
        const size_t lm_bytes = (size_t)vocab * (size_t)((hidden / 128) * 48);
        if (posix_memalign(&lm_buf, 64, lm_bytes < 64u ? 64u : lm_bytes) != 0 || lm_buf == NULL) {
            FAIL_LOAD("int3 lm_head 分配失败");
        }
        m->lm_wq = (uint8_t *)lm_buf;
        m->lm_gscale = (float *)malloc((size_t)vocab * (size_t)m->lm_ng * sizeof(float));
        if (m->lm_gscale == NULL) {
            FAIL_LOAD("int3 lm_head 组 scale 分配失败");
        }
        llm_lm_head_q3_quantize(m->pool, m->embed, vocab, hidden, m->lm_group, m->lm_wq,
                                m->lm_gscale);
    } else if (hidden % 128 == 0 && lm_req != 3) {
        const int mode = lm_req;
        m->lm_mode = mode;
        /* int2：每组 256 列（隐藏 2560→10 组）在精度与组内 hsum/标量开销间折中 */
        m->lm_group = (hidden % 256 == 0) ? 256 : 128;
        m->lm_ng = hidden / m->lm_group;
        const int bpe = (mode == 2) ? 4 : 2; /* 每字节权重数 */
        void *lm_buf = NULL;
        const size_t lm_bytes = (size_t)vocab * (size_t)(hidden / bpe);
        if (posix_memalign(&lm_buf, 64, lm_bytes < 64u ? 64u : lm_bytes) != 0 || lm_buf == NULL) {
            FAIL_LOAD("量化 lm_head 分配失败");
        }
        m->lm_wq = (uint8_t *)lm_buf;
        m->lm_gscale = (float *)malloc((size_t)vocab * (size_t)m->lm_ng * sizeof(float));
        if (m->lm_gscale == NULL) {
            FAIL_LOAD("量化 lm_head 组 scale 分配失败");
        }
        if (mode == 2) {
            llm_lm_head_q2_quantize(m->pool, m->embed, vocab, hidden, m->lm_group, m->lm_wq,
                                    m->lm_gscale);
        } else {
            llm_lm_head_q4_quantize(m->pool, m->embed, vocab, hidden, m->lm_group, m->lm_wq,
                                    m->lm_gscale);
        }
    } else {
        m->lm_mode = 8;
        void *lm_buf = NULL;
        const size_t lm_bytes = (size_t)vocab * (size_t)hidden;
        if (posix_memalign(&lm_buf, 64, lm_bytes < 64u ? 64u : lm_bytes) != 0 || lm_buf == NULL) {
            FAIL_LOAD("int8 lm_head 分配失败");
        }
        m->lm_w = (int8_t *)lm_buf;
        m->lm_scale = (float *)malloc((size_t)vocab * sizeof(float));
        if (m->lm_scale == NULL) {
            FAIL_LOAD("int8 lm_head scale 分配失败");
        }
        llm_lm_head_quantize(m->pool, m->embed, vocab, hidden, m->lm_w, m->lm_scale);
    }

    m->stats.n_layers = n_layers;
    m->stats.hidden = hidden;
    m->stats.n_heads = n_heads;
    m->stats.n_kv_heads = n_kv;
    m->stats.head_dim = head_dim;
    m->stats.ffn = ffn;
    m->stats.vocab = vocab;
    m->stats.ctx = ctx;
    m->stats.max_pos = max_pos;
    m->stats.threads = m->threads;
    m->stats.isa_avx2 = llm_has_avx2();
    return m;
}

void bnn_llm_free(bnn_llm *m)
{
    if (m == NULL) {
        return;
    }
    if (m->layers != NULL) {
        if (m->offline != 1) {
            for (int l = 0; l < m->n_layers; ++l) {
                free(m->layers[l].in_norm);
                free(m->layers[l].post_norm);
                free(m->layers[l].attn_sub_norm);
                free(m->layers[l].ffn_sub_norm);
                free(m->layers[l].q_w);
                free(m->layers[l].k_w);
                free(m->layers[l].v_w);
                free(m->layers[l].o_w);
                free(m->layers[l].gate_w);
                free(m->layers[l].up_w);
                free(m->layers[l].down_w);
            }
        }
        free(m->layers);
    }
    llm_pool_free(m->pool);
    if (m->offline == 0) {
        llm_st_close(&m->st);
    }
    if (m->off_map != NULL) {
        munmap(m->off_map, m->off_size);
    }
    if (m->off_fd >= 0) {
        close(m->off_fd);
    }
    if (m->offline != 1) {
        free(m->final_norm);
        free(m->lm_wq);
        free(m->lm_gscale);
        free(m->lm_w);
        free(m->lm_scale);
    }
    free(m->k_cache);
    free(m->v_cache);
    free(m->k_cache32);
    free(m->v_cache32);
    free(m->x);
    free(m->h);
    free(m->q);
    free(m->k);
    free(m->v);
    free(m->att);
    free(m->o);
    free(m->g);
    free(m->u);
    free(m->m);
    free(m->xq);
    free(m->scores);
    free(m->logits);
    free(m->cos_tab);
    free(m->sin_tab);
    free(m);
}

void bnn_llm_reset(bnn_llm *m)
{
    if (m == NULL) {
        return;
    }
    memset(&m->stats, 0, sizeof m->stats);
    m->stats.n_layers = m->n_layers;
    m->stats.hidden = m->hidden;
    m->stats.n_heads = m->n_heads;
    m->stats.n_kv_heads = m->n_kv;
    m->stats.head_dim = m->head_dim;
    m->stats.ffn = m->ffn;
    m->stats.vocab = m->vocab;
    m->stats.ctx = m->ctx;
    m->stats.max_pos = m->max_pos;
    m->stats.threads = m->threads;
    m->stats.isa_avx2 = llm_has_avx2();
}

void bnn_llm_reset_stats(bnn_llm *m)
{
    if (m == NULL) {
        return;
    }
    const bnn_llm_stats keep = m->stats;
    memset(&m->stats, 0, sizeof m->stats);
    m->stats.n_layers = keep.n_layers;
    m->stats.hidden = keep.hidden;
    m->stats.n_heads = keep.n_heads;
    m->stats.n_kv_heads = keep.n_kv_heads;
    m->stats.head_dim = keep.head_dim;
    m->stats.ffn = keep.ffn;
    m->stats.vocab = keep.vocab;
    m->stats.ctx = keep.ctx;
    m->stats.threads = keep.threads;
    m->stats.isa_avx2 = keep.isa_avx2;
}

int32_t bnn_llm_vocab(const bnn_llm *m)
{
    return m != NULL ? m->vocab : 0;
}

const float *bnn_llm_logits(const bnn_llm *m)
{
    return m != NULL ? m->logits : NULL;
}

void bnn_llm_get_stats(const bnn_llm *m, bnn_llm_stats *out)
{
    if (out == NULL) {
        return;
    }
    if (m == NULL) {
        memset(out, 0, sizeof *out);
        return;
    }
    *out = m->stats;
}

/* ---------------------------------------------------------------- */
/* tied lm_head 调度（int4 + 重排 / int8 回退）                        */
/* ---------------------------------------------------------------- */

/* 离线模式下 embed 仍为 mmap（稀疏访问）。每次 lm_head 的 top-K 重排与
 * 下一 token 的 embedding 查表只触达极少量行，但内核 fault-around 会把
 * 周围页一并映射进 RSS，生成越久 RSS 越大（实测 128 token 增长 ~180 MiB）。
 * 用完即 madvise(MADV_DONTNEED) 丢弃映射页（文件页仍在 page cache 中，
 * 下次访问仅需 minor fault），使进程 RSS 不随上下文增长。 */
static void llm_release_embed_pages(bnn_llm *m)
{
#if defined(MADV_DONTNEED)
    /* 每 N 次 lm_head 回收一次（默认 16）：摊薄 madvise+refault 开销到 <0.1%/token，
     * 同时把 embed 映射页的常驻增量限制在 ~2.5 MiB×16 ≈ 40 MiB 以内。
     * BNN_EMBED_TRIM_EVERY=0 关闭（A/B），=1 每次回收（最省内存）。 */
    static int every = -2;
    if (every == -2) {
        const char *e = getenv("BNN_EMBED_TRIM_EVERY");
        every = (e != NULL) ? atoi(e) : 16;
    }
    if (every <= 0 || !m->offline || m->off_map == NULL || m->embed == NULL) {
        return;
    }
    if (++m->embed_trim_ctr < every) {
        return;
    }
    m->embed_trim_ctr = 0;
    const long psl = sysconf(_SC_PAGESIZE);
    if (psl <= 0) {
        return;
    }
    const uintptr_t ps = (uintptr_t)psl;
    const uintptr_t s = (uintptr_t)m->embed & ~(ps - 1u);
    const size_t embed_bytes = (size_t)m->vocab * (size_t)m->hidden * 2u;
    const uintptr_t e = ((uintptr_t)m->embed + embed_bytes + ps - 1u) & ~(ps - 1u);
    (void)madvise((void *)s, (size_t)(e - s), MADV_DONTNEED);
#else
    (void)m;
#endif
}

static void lm_head_run(bnn_llm *m, const float *h)
{
    if (m->lm_mode == 0) {
        llm_lm_head(m->pool, m->embed, h, m->logits, m->vocab, m->hidden);
    } else if (m->lm_mode == 2) {
        llm_lm_head_q2(m->pool, m->embed, m->lm_wq, m->lm_gscale, h, m->logits, m->vocab,
                       m->hidden, m->lm_group, m->xq);
    } else if (m->lm_mode == 3) {
        llm_lm_head_q3(m->pool, m->embed, m->lm_wq, m->lm_gscale, h, m->logits, m->vocab,
                       m->hidden, m->lm_group, m->xq);
    } else if (m->lm_mode == 4) {
        llm_lm_head_q4(m->pool, m->embed, m->lm_wq, m->lm_gscale, h, m->logits, m->vocab,
                       m->hidden, m->lm_group, m->xq);
    } else {
        llm_lm_head_q8(m->pool, m->lm_w, m->lm_scale, h, m->logits, m->vocab, m->hidden, m->xq);
    }
    llm_release_embed_pages(m);
}

/* ---------------------------------------------------------------- */
/* 单 token 注意力并行（按 head 切分，池内共享）                        */
/* ---------------------------------------------------------------- */

typedef struct {
    const bnn_llm *m;
    const float *q;
    float *out;
    const uint16_t *kc, *vc;
    int pos;
    float *scores; /* nt * ctx */
} attn_par_arg;

static void attn_par_worker(void *vp, int tid, int nt)
{
    attn_par_arg *a = (attn_par_arg *)vp;
    const int n_heads = a->m->n_heads;
    const int h0 = (int)(((int64_t)n_heads * tid) / nt);
    const int h1 = (int)(((int64_t)n_heads * (tid + 1)) / nt);
    if (h1 <= h0) {
        return;
    }
    const int w = a->m->win;
    const int t_start = (w > 0 && a->pos >= w) ? (a->pos - w + 1) : 0;
    llm_attention_f16_slice(a->out, a->q, n_heads, a->m->n_kv, a->m->head_dim, h0, h1, a->pos,
                            t_start, a->m->ctx, a->kc, a->vc,
                            a->scores + (size_t)tid * (size_t)a->m->ctx);
}

static void attn_run(bnn_llm *m, const float *q, float *out, const uint16_t *kc,
                     const uint16_t *vc, int pos)
{
    attn_par_arg a = {m, q, out, kc, vc, pos, m->scores};
    if (m->pool != NULL && m->threads > 1) {
        llm_pool_run(m->pool, attn_par_worker, &a);
    } else {
        attn_par_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* 单 token 前向                                                     */
/* ---------------------------------------------------------------- */

int32_t bnn_llm_step(bnn_llm *m, int32_t token, int32_t pos, float *out_logits, char *err,
                     size_t errlen)
{
    if (m == NULL) {
        llm_seterr(err, errlen, "模型为空");
        return -1;
    }
    if (token < 0 || token >= m->vocab) {
        llm_seterr(err, errlen, "token %d 越界 (vocab=%d)", token, m->vocab);
        return -1;
    }
    if (pos < 0 || pos >= (m->win > 0 ? m->max_pos : m->ctx)) {
        llm_seterr(err, errlen, "pos %d 越界 (ctx=%d, win=%d)", pos, m->ctx, m->win);
        return -1;
    }
    /* 滑动窗口：注意力只读逻辑位置 [t_start, pos]；KV 写环形槽 pos%ctx（完整模式 = pos） */
    const int t_start = (m->win > 0 && pos >= m->win) ? (pos - m->win + 1) : 0;
    const int kslot = (m->win > 0) ? (pos % m->ctx) : pos;

    const int hidden = m->hidden;
    const int head_dim = m->head_dim;
    const int n_heads = m->n_heads;
    const int n_kv = m->n_kv;
    const int kv_dim = n_kv * head_dim;
    const int ffn = m->ffn;
    const size_t kv_stride = (size_t)n_kv * (size_t)m->ctx * (size_t)head_dim;

    const double t_step = llm_now_ms();
    double t_lin = 0.0, t_attn = 0.0, t_lm = 0.0, t_other = 0.0;
    double t0 = llm_now_ms();

    /* embedding 查表 */
    {
        const uint8_t *row = m->embed + (size_t)token * (size_t)hidden * 2u;
        for (int i = 0; i < hidden; ++i) {
            m->x[i] = llm_bf16_at(row, (size_t)i);
        }
    }
    t_other += llm_now_ms() - t0;

    for (int l = 0; l < m->n_layers; ++l) {
        const llm_layer *L = &m->layers[l];

        /* input_layernorm */
        t0 = llm_now_ms();
        llm_rmsnorm(m->h, m->x, L->in_norm, hidden, m->rms_eps);
        t_other += llm_now_ms() - t0;

        /* q/k/v：合并一次池调度（输入量化一次、一次栅栏） */
        t0 = llm_now_ms();
        {
            const llm_qlin_spec qkv[3] = {
                {L->q_w, L->q_s, m->q, hidden},
                {L->k_w, L->k_s, m->k, kv_dim},
                {L->v_w, L->v_s, m->v, kv_dim},
            };
            llm_qlinear_b3_multi(m->pool, qkv, 3, m->h, hidden, m->xq);
        }
        t_lin += llm_now_ms() - t0;

        /* RoPE + 写 KV cache（默认 f16，F16C 向量化转换；BNN_KV_F32=1 用 f32 回退） */
        t0 = llm_now_ms();
        llm_rope_apply(m->q, n_heads, head_dim, pos, m->cos_tab, m->sin_tab);
        llm_rope_apply(m->k, n_kv, head_dim, pos, m->cos_tab, m->sin_tab);
        if (m->kv_f32) {
            float *kc_l = m->k_cache32 + (size_t)l * kv_stride;
            float *vc_l = m->v_cache32 + (size_t)l * kv_stride;
            for (int h = 0; h < n_kv; ++h) {
                float *kc = kc_l + ((size_t)h * (size_t)m->ctx + (size_t)kslot) * (size_t)head_dim;
                float *vc = vc_l + ((size_t)h * (size_t)m->ctx + (size_t)kslot) * (size_t)head_dim;
                memcpy(kc, m->k + (size_t)h * (size_t)head_dim, (size_t)head_dim * sizeof(float));
                memcpy(vc, m->v + (size_t)h * (size_t)head_dim, (size_t)head_dim * sizeof(float));
            }
            t_other += llm_now_ms() - t0;
            t0 = llm_now_ms();
            llm_attention(m->att, m->q, n_heads, n_kv, head_dim, pos, t_start, m->ctx, kc_l,
                          vc_l, m->scores);
            t_attn += llm_now_ms() - t0;
        } else {
            uint16_t *kc_l = m->k_cache + (size_t)l * kv_stride;
            uint16_t *vc_l = m->v_cache + (size_t)l * kv_stride;
            for (int h = 0; h < n_kv; ++h) {
                uint16_t *kc =
                    kc_l + ((size_t)h * (size_t)m->ctx + (size_t)kslot) * (size_t)head_dim;
                uint16_t *vc =
                    vc_l + ((size_t)h * (size_t)m->ctx + (size_t)kslot) * (size_t)head_dim;
                llm_kv_store_f16(kc, m->k + (size_t)h * (size_t)head_dim, head_dim);
                llm_kv_store_f16(vc, m->v + (size_t)h * (size_t)head_dim, head_dim);
            }
            t_other += llm_now_ms() - t0;
            t0 = llm_now_ms();
            attn_run(m, m->q, m->att, kc_l, vc_l, pos);
            t_attn += llm_now_ms() - t0;
        }

        /* attn_sub_norm + o_proj + 残差 */
        t0 = llm_now_ms();
        llm_rmsnorm(m->h, m->att, L->attn_sub_norm, hidden, m->rms_eps);
        t_other += llm_now_ms() - t0;
        t0 = llm_now_ms();
        llm_qlinear_b3(m->pool, L->o_w, L->o_s, m->h, m->o, hidden, hidden, m->xq);
        t_lin += llm_now_ms() - t0;
        t0 = llm_now_ms();
        for (int i = 0; i < hidden; ++i) {
            m->x[i] += m->o[i];
        }
        /* post_attention_layernorm */
        llm_rmsnorm(m->h, m->x, L->post_norm, hidden, m->rms_eps);
        t_other += llm_now_ms() - t0;

        /* FFN: gate / up / relu2 / ffn_sub_norm / down */
        t0 = llm_now_ms();
        {
            const llm_qlin_spec gu[2] = {
                {L->gate_w, L->gate_s, m->g, ffn},
                {L->up_w, L->up_s, m->u, ffn},
            };
            llm_qlinear_b3_multi(m->pool, gu, 2, m->h, hidden, m->xq);
        }
        t_lin += llm_now_ms() - t0;
        t0 = llm_now_ms();
        llm_relu2_mul(m->m, m->g, m->u, ffn);
        llm_rmsnorm(m->m, m->m, L->ffn_sub_norm, ffn, m->rms_eps);
        t_other += llm_now_ms() - t0;
        t0 = llm_now_ms();
        llm_qlinear_b3(m->pool, L->down_w, L->down_s, m->m, m->o, hidden, ffn, m->xq);
        t_lin += llm_now_ms() - t0;
        t0 = llm_now_ms();
        for (int i = 0; i < hidden; ++i) {
            m->x[i] += m->o[i];
        }
        t_other += llm_now_ms() - t0;
    }

    /* final norm + tied lm_head */
    double tf = llm_now_ms();
    llm_rmsnorm(m->h, m->x, m->final_norm, hidden, m->rms_eps);
    t_other += llm_now_ms() - tf;

    t0 = llm_now_ms();
    lm_head_run(m, m->h);
    t_lm += llm_now_ms() - t0;

    if (out_logits != NULL && out_logits != m->logits) {
        memcpy(out_logits, m->logits, (size_t)m->vocab * sizeof(float));
    }

    m->stats.steps += 1;
    m->stats.t_qlinear_ms += t_lin;
    m->stats.t_attn_ms += t_attn;
    m->stats.t_lmhead_ms += t_lm;
    m->stats.t_other_ms += t_other;
    m->stats.t_total_ms += llm_now_ms() - t_step;
    return 0;
}

/* ---------------------------------------------------------------- */
/* prefill 批内并行：按 token 切分给线程池（norm / rope / 残差 / 注意力） */
/* ---------------------------------------------------------------- */

enum {
    PF_EMBED = 0,
    PF_IN_NORM,
    PF_ROPE_KV,
    PF_ATTN,
    PF_ATTN_NORM,
    PF_RES_POST,
    PF_RELU_NORM,
    PF_RES,
};

typedef struct {
    const bnn_llm *m;
    const llm_layer *L;
    const int32_t *tok;
    float *bx, *bh, *bq, *bk, *bv, *batt, *bo, *bg, *bu, *bm;
    float *bscores; /* [B, ctx] 每 token 独立 scores 缓冲 */
    uint16_t *kc_l, *vc_l;
    float *kc32_l, *vc32_l;
    int kv_f32;
    int B, pos_base, stage;
    int hidden, kv_dim, ffn, ctx;
} pf_arg;

static void pf_worker(void *vp, int tid, int nt)
{
    pf_arg *a = (pf_arg *)vp;
    const int hidden = a->hidden;
    const int kv_dim = a->kv_dim;
    const int ffn = a->ffn;
    const int ctx = a->ctx;
    const int head_dim = a->m->head_dim;
    const int n_heads = a->m->n_heads;
    const int n_kv = a->m->n_kv;
    const float eps = a->m->rms_eps;
    /* 跨步分配 token：因果注意力代价 ∝ pos，连续切块会让后段线程负载高得多 */
    for (int b = tid; b < a->B; b += nt) {
        float *xb = a->bx + (size_t)b * (size_t)hidden;
        float *hb = a->bh + (size_t)b * (size_t)hidden;
        switch (a->stage) {
        case PF_EMBED: {
            const uint8_t *row = a->m->embed + (size_t)a->tok[b] * (size_t)hidden * 2u;
            for (int i = 0; i < hidden; ++i) {
                xb[i] = llm_bf16_at(row, (size_t)i);
            }
            break;
        }
        case PF_IN_NORM:
            llm_rmsnorm(hb, xb, a->L->in_norm, hidden, eps);
            break;
        case PF_ROPE_KV: {
            const int pos_b = a->pos_base + b;
            const int kslot = (a->m->win > 0) ? (pos_b % ctx) : pos_b;
            llm_rope_apply(a->bq + (size_t)b * (size_t)hidden, n_heads, head_dim, pos_b,
                           a->m->cos_tab, a->m->sin_tab);
            llm_rope_apply(a->bk + (size_t)b * (size_t)kv_dim, n_kv, head_dim, pos_b,
                           a->m->cos_tab, a->m->sin_tab);
            for (int h = 0; h < n_kv; ++h) {
                if (a->kv_f32) {
                    float *kdst =
                        a->kc32_l + ((size_t)h * (size_t)ctx + (size_t)kslot) * (size_t)head_dim;
                    float *vdst =
                        a->vc32_l + ((size_t)h * (size_t)ctx + (size_t)kslot) * (size_t)head_dim;
                    memcpy(kdst,
                           a->bk + (size_t)b * (size_t)kv_dim + (size_t)h * (size_t)head_dim,
                           (size_t)head_dim * sizeof(float));
                    memcpy(vdst,
                           a->bv + (size_t)b * (size_t)kv_dim + (size_t)h * (size_t)head_dim,
                           (size_t)head_dim * sizeof(float));
                } else {
                    uint16_t *kdst =
                        a->kc_l + ((size_t)h * (size_t)ctx + (size_t)kslot) * (size_t)head_dim;
                    uint16_t *vdst =
                        a->vc_l + ((size_t)h * (size_t)ctx + (size_t)kslot) * (size_t)head_dim;
                    llm_kv_store_f16(
                        kdst, a->bk + (size_t)b * (size_t)kv_dim + (size_t)h * (size_t)head_dim,
                        head_dim);
                    llm_kv_store_f16(
                        vdst, a->bv + (size_t)b * (size_t)kv_dim + (size_t)h * (size_t)head_dim,
                        head_dim);
                }
            }
            break;
        }
        case PF_ATTN: {
            const int pos_b = a->pos_base + b;
            const int w = a->m->win;
            const int t_start = (w > 0 && pos_b >= w) ? (pos_b - w + 1) : 0;
            if (a->kv_f32) {
                llm_attention(a->batt + (size_t)b * (size_t)hidden,
                              a->bq + (size_t)b * (size_t)hidden, n_heads, n_kv, head_dim,
                              pos_b, t_start, ctx, a->kc32_l, a->vc32_l,
                              a->bscores + (size_t)b * (size_t)ctx);
            } else {
                llm_attention_f16_slice(a->batt + (size_t)b * (size_t)hidden,
                                        a->bq + (size_t)b * (size_t)hidden, n_heads, n_kv,
                                        head_dim, 0, n_heads, pos_b, t_start, ctx, a->kc_l,
                                        a->vc_l, a->bscores + (size_t)b * (size_t)ctx);
            }
            break;
        }
        case PF_ATTN_NORM:
            llm_rmsnorm(hb, a->batt + (size_t)b * (size_t)hidden, a->L->attn_sub_norm, hidden,
                        eps);
            break;
        case PF_RES_POST: {
            const float *ob = a->bo + (size_t)b * (size_t)hidden;
            for (int i = 0; i < hidden; ++i) {
                xb[i] += ob[i];
            }
            llm_rmsnorm(hb, xb, a->L->post_norm, hidden, eps);
            break;
        }
        case PF_RELU_NORM: {
            float *mb = a->bm + (size_t)b * (size_t)ffn;
            llm_relu2_mul(mb, a->bg + (size_t)b * (size_t)ffn, a->bu + (size_t)b * (size_t)ffn,
                          ffn);
            llm_rmsnorm(mb, mb, a->L->ffn_sub_norm, ffn, eps);
            break;
        }
        case PF_RES:
        default: {
            const float *ob = a->bo + (size_t)b * (size_t)hidden;
            for (int i = 0; i < hidden; ++i) {
                xb[i] += ob[i];
            }
            break;
        }
        }
    }
}

static void pf_run(llm_pool *pool, pf_arg *a, int stage)
{
    a->stage = stage;
    if (pool != NULL && llm_pool_threads(pool) > 1 && a->B > 1) {
        llm_pool_run(pool, pf_worker, a);
    } else {
        pf_worker(a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* 批量前向（prefill）：提示 token 批处理，跳过中间 lm_head            */
/* ---------------------------------------------------------------- */

int32_t bnn_llm_prefill(bnn_llm *m, const int32_t *tokens, int32_t n, int32_t pos0,
                        float *out_logits, char *err, size_t errlen)
{
    if (m == NULL) {
        llm_seterr(err, errlen, "模型为空");
        return -1;
    }
    if (tokens == NULL || n <= 0) {
        llm_seterr(err, errlen, "prefill: tokens 为空");
        return -1;
    }
    if (pos0 < 0 || (int64_t)pos0 + (int64_t)n > (int64_t)(m->win > 0 ? m->max_pos : m->ctx)) {
        llm_seterr(err, errlen, "prefill: 位置越界 (pos0=%d, n=%d, ctx=%d, win=%d)", pos0, n,
                   m->ctx, m->win);
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        if (tokens[i] < 0 || tokens[i] >= m->vocab) {
            llm_seterr(err, errlen, "prefill: token[%d]=%d 越界 (vocab=%d)", i, tokens[i], m->vocab);
            return -1;
        }
    }
    if (n == 1) {
        return bnn_llm_step(m, tokens[0], pos0, out_logits, err, errlen);
    }

    const int hidden = m->hidden;
    const int head_dim = m->head_dim;
    const int n_kv = m->n_kv;
    const int kv_dim = n_kv * head_dim;
    const int ffn = m->ffn;
    const int ctx = m->ctx;
    const int max_in = hidden > ffn ? hidden : ffn;
    const int max_plen = 5 * llm_b3_rowbytes(max_in);
    const int Bmax = n < 64 ? n : 64;
    const size_t kv_stride = (size_t)n_kv * (size_t)ctx * (size_t)head_dim;
    const double t_all = llm_now_ms();

    /* 批缓冲（一次分配，多 chunk 复用） */
    float *bx = (float *)malloc((size_t)Bmax * (size_t)hidden * sizeof(float));
    float *bh = (float *)malloc((size_t)Bmax * (size_t)hidden * sizeof(float));
    float *bq = (float *)malloc((size_t)Bmax * (size_t)hidden * sizeof(float));
    float *bk = (float *)malloc((size_t)Bmax * (size_t)kv_dim * sizeof(float));
    float *bv = (float *)malloc((size_t)Bmax * (size_t)kv_dim * sizeof(float));
    float *batt = (float *)malloc((size_t)Bmax * (size_t)hidden * sizeof(float));
    float *bo = (float *)malloc((size_t)Bmax * (size_t)hidden * sizeof(float));
    float *bg = (float *)malloc((size_t)Bmax * (size_t)ffn * sizeof(float));
    float *bu = (float *)malloc((size_t)Bmax * (size_t)ffn * sizeof(float));
    float *bm = (float *)malloc((size_t)Bmax * (size_t)ffn * sizeof(float));
    int8_t *xq_buf = (int8_t *)malloc((size_t)Bmax * (size_t)max_plen);
    float *mult_buf = (float *)malloc((size_t)Bmax * sizeof(float));
    int32_t *sum_buf = (int32_t *)malloc((size_t)Bmax * sizeof(int32_t));
    float *bscores = NULL;
    if ((size_t)Bmax <= SIZE_MAX / ((size_t)ctx * sizeof(float))) {
        bscores = (float *)malloc((size_t)Bmax * (size_t)ctx * sizeof(float));
    }
    if (bx == NULL || bh == NULL || bq == NULL || bk == NULL || bv == NULL || batt == NULL ||
        bo == NULL || bg == NULL || bu == NULL || bm == NULL || xq_buf == NULL ||
        mult_buf == NULL || sum_buf == NULL || bscores == NULL) {
        free(bx); free(bh); free(bq); free(bk); free(bv); free(batt); free(bo);
        free(bg); free(bu); free(bm); free(xq_buf); free(mult_buf); free(sum_buf);
        free(bscores);
        llm_seterr(err, errlen, "prefill: 批缓冲分配失败");
        return -1;
    }

    double t_lin = 0.0, t_attn = 0.0, t_lm = 0.0, t_other = 0.0;

    for (int c0 = 0; c0 < n;) {
        const int pos_c = pos0 + c0;
        int Bcap = Bmax;
        if (m->win > 0) {
            /* 滑窗批量安全上界：未进窗口（pos<win）整批可并行；窗口生效后，为避免同批后写
             * 的 token 覆盖前面 token 的注意力窗口（环形槽重名），须 B <= ctx - win + 1。 */
            const int plain = m->win - pos_c;
            if (plain > 0) {
                Bcap = plain < Bmax ? plain : Bmax;
            } else {
                Bcap = ctx - m->win + 1;
                if (Bcap < 1) {
                    Bcap = 1;
                }
                if (Bcap > Bmax) {
                    Bcap = Bmax;
                }
            }
        }
        const int B = (n - c0) < Bcap ? (n - c0) : Bcap;
        const int32_t *tok = tokens + c0;
        const int pos_base = pos_c;
        pf_arg pa;
        memset(&pa, 0, sizeof pa);
        pa.m = m;
        pa.tok = tok;
        pa.bx = bx;
        pa.bh = bh;
        pa.bq = bq;
        pa.bk = bk;
        pa.bv = bv;
        pa.batt = batt;
        pa.bo = bo;
        pa.bg = bg;
        pa.bu = bu;
        pa.bm = bm;
        pa.bscores = bscores;
        pa.B = B;
        pa.pos_base = pos_base;
        pa.hidden = hidden;
        pa.kv_dim = kv_dim;
        pa.ffn = ffn;
        pa.ctx = ctx;
        pa.kv_f32 = m->kv_f32;

        double t0 = llm_now_ms();
        pf_run(m->pool, &pa, PF_EMBED);
        t_other += llm_now_ms() - t0;

        for (int l = 0; l < m->n_layers; ++l) {
            const llm_layer *L = &m->layers[l];
            pa.L = L;

            /* input_layernorm（批内并行） */
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_IN_NORM);
            t_other += llm_now_ms() - t0;

            /* q/k/v 批量线性（合并一次池调度：一次量化 + 一次栅栏） */
            t0 = llm_now_ms();
            {
                const llm_qlin_spec qkv[3] = {
                    {L->q_w, L->q_s, bq, hidden},
                    {L->k_w, L->k_s, bk, kv_dim},
                    {L->v_w, L->v_s, bv, kv_dim},
                };
                llm_qlinear_b3_batch_multi(m->pool, qkv, 3, bh, B, hidden, xq_buf, mult_buf,
                                           sum_buf);
            }
            t_lin += llm_now_ms() - t0;

            /* RoPE + 写 KV cache（批内并行；先整批写完再算注意力，保证因果可见） */
            t0 = llm_now_ms();
            if (m->kv_f32) {
                pa.kc32_l = m->k_cache32 + (size_t)l * kv_stride;
                pa.vc32_l = m->v_cache32 + (size_t)l * kv_stride;
            } else {
                pa.kc_l = m->k_cache + (size_t)l * kv_stride;
                pa.vc_l = m->v_cache + (size_t)l * kv_stride;
            }
            pf_run(m->pool, &pa, PF_ROPE_KV);
            t_other += llm_now_ms() - t0;

            /* 因果注意力（批内并行；每 token 独立 scores） */
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_ATTN);
            t_attn += llm_now_ms() - t0;

            /* attn_sub_norm + o_proj + 残差 + post_attention_layernorm */
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_ATTN_NORM);
            t_other += llm_now_ms() - t0;
            t0 = llm_now_ms();
            {
                const llm_qlin_spec o1[1] = {{L->o_w, L->o_s, bo, hidden}};
                llm_qlinear_b3_batch_multi(m->pool, o1, 1, bh, B, hidden, xq_buf, mult_buf,
                                           sum_buf);
            }
            t_lin += llm_now_ms() - t0;
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_RES_POST);
            t_other += llm_now_ms() - t0;

            /* FFN：gate/up 批量（合并调度）+ relu2 + ffn_sub_norm + down 批量 */
            t0 = llm_now_ms();
            {
                const llm_qlin_spec gu[2] = {
                    {L->gate_w, L->gate_s, bg, ffn},
                    {L->up_w, L->up_s, bu, ffn},
                };
                llm_qlinear_b3_batch_multi(m->pool, gu, 2, bh, B, hidden, xq_buf, mult_buf,
                                           sum_buf);
            }
            t_lin += llm_now_ms() - t0;
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_RELU_NORM);
            t_other += llm_now_ms() - t0;
            t0 = llm_now_ms();
            {
                const llm_qlin_spec d1[1] = {{L->down_w, L->down_s, bo, hidden}};
                llm_qlinear_b3_batch_multi(m->pool, d1, 1, bm, B, ffn, xq_buf, mult_buf,
                                           sum_buf);
            }
            t_lin += llm_now_ms() - t0;
            t0 = llm_now_ms();
            pf_run(m->pool, &pa, PF_RES);
            t_other += llm_now_ms() - t0;
        }

        /* 只有最后一个 token 做 final norm + lm_head */
        if (c0 + B == n) {
            t0 = llm_now_ms();
            llm_rmsnorm(m->h, bx + (size_t)(B - 1) * hidden, m->final_norm, hidden, m->rms_eps);
            t_other += llm_now_ms() - t0;
            t0 = llm_now_ms();
            lm_head_run(m, m->h);
            t_lm += llm_now_ms() - t0;
        }
        c0 += B;
    }

    if (out_logits != NULL && out_logits != m->logits) {
        memcpy(out_logits, m->logits, (size_t)m->vocab * sizeof(float));
    }

    m->stats.steps += (uint64_t)n;
    m->stats.t_qlinear_ms += t_lin;
    m->stats.t_attn_ms += t_attn;
    m->stats.t_lmhead_ms += t_lm;
    m->stats.t_other_ms += t_other;
    m->stats.t_total_ms += llm_now_ms() - t_all;

    free(bx); free(bh); free(bq); free(bk); free(bv); free(batt); free(bo);
    free(bg); free(bu); free(bm); free(xq_buf); free(mult_buf); free(sum_buf);
    free(bscores);
    return 0;
}

/* ---------------------------------------------------------------- */
/* 验证辅助：lm_head 当前结果 vs 精确 BF16 lm_head                     */
/* ---------------------------------------------------------------- */

int32_t llm_lmhead_check_run(bnn_llm *m, llm_lmhead_check *out)
{
    if (m == NULL || out == NULL) {
        return -1;
    }
    memset(out, 0, sizeof *out);
    const int vocab = m->vocab;
    const int hidden = m->hidden;
    float *exact = (float *)malloc((size_t)vocab * sizeof(float));
    if (exact == NULL) {
        return -1;
    }
    llm_lm_head(m->pool, m->embed, m->h, exact, vocab, hidden);
    int arg_cur = 0, arg_exact = 0;
    float max_diff = 0.0f, max_abs = 0.0f;
    for (int v = 0; v < vocab; ++v) {
        if (m->logits[v] > m->logits[arg_cur]) {
            arg_cur = v;
        }
        if (exact[v] > exact[arg_exact]) {
            arg_exact = v;
        }
        const float d = fabsf(m->logits[v] - exact[v]);
        if (d > max_diff) {
            max_diff = d;
        }
        const float a = fabsf(exact[v]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    /* 精确 top-64 集合（小顶堆） */
    enum { K = 64 };
    int32_t hidx[K];
    float hval[K];
    int k = 0;
    for (int v = 0; v < vocab; ++v) {
        const float lv = exact[v];
        if (k < K) {
            int pos = k++;
            hidx[pos] = v;
            hval[pos] = lv;
            while (pos > 0) {
                const int par = (pos - 1) >> 1;
                if (hval[par] <= hval[pos]) {
                    break;
                }
                const float tv = hval[par];
                const int32_t ti = hidx[par];
                hval[par] = hval[pos];
                hidx[par] = hidx[pos];
                hval[pos] = tv;
                hidx[pos] = ti;
                pos = par;
            }
        } else if (lv > hval[0]) {
            hidx[0] = v;
            hval[0] = lv;
            int pos = 0;
            for (;;) {
                const int l = 2 * pos + 1;
                if (l >= K) {
                    break;
                }
                int mi = l;
                if (l + 1 < K && hval[l + 1] < hval[l]) {
                    mi = l + 1;
                }
                if (hval[pos] <= hval[mi]) {
                    break;
                }
                const float tv = hval[pos];
                const int32_t ti = hidx[pos];
                hval[pos] = hval[mi];
                hidx[pos] = hidx[mi];
                hval[mi] = tv;
                hidx[mi] = ti;
                pos = mi;
            }
        }
    }
    int hit = 0;
    for (int i = 0; i < k; ++i) {
        if (m->logits[hidx[i]] == exact[hidx[i]]) {
            hit++;
        }
    }
    out->arg_cur = arg_cur;
    out->arg_exact = arg_exact;
    out->max_abs_diff = max_diff;
    out->max_exact_abs = max_abs;
    out->top1_exact = m->logits[arg_cur] == exact[arg_cur] ? 1 : 0;
    out->top64_hit = hit;
    free(exact);
    return 0;
}

/* ---------------------------------------------------------------- */
/* 模型检查（bnn llm-inspect）                                       */
/* ---------------------------------------------------------------- */

typedef struct {
    char *buf;
    size_t cap;
    size_t len;
    int trunc;
} sb_t;

static void sb_add(sb_t *sb, const char *fmt, ...)
{
    if (sb->trunc) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    const int need = vsnprintf(sb->buf + sb->len, sb->cap - sb->len, fmt, ap);
    va_end(ap);
    if (need < 0 || (size_t)need >= sb->cap - sb->len) {
        sb->trunc = 1;
        if (sb->cap > 0) {
            sb->buf[sb->cap - 1] = '\0';
        }
        return;
    }
    sb->len += (size_t)need;
}

int32_t bnn_llm_inspect(const char *model_dir, char *buf, size_t buflen, char *err,
                        size_t errlen)
{
    if (model_dir == NULL || buf == NULL || buflen == 0) {
        llm_seterr(err, errlen, "inspect: 参数为空");
        return BNN_ERR_ARG;
    }
    buf[0] = '\0';
    char path[4096];
    snprintf(path, sizeof path, "%s/model.safetensors", model_dir);
    llm_st st;
    if (!llm_st_open(&st, path, err, errlen)) {
        return BNN_ERR_IO;
    }

    int n_bf16 = 0, n_u8 = 0, n_other = 0;
    uint64_t b_bf16 = 0, b_u8 = 0, b_other = 0;
    int n_embed = 0, n_linear = 0, n_scale = 0, n_norm = 0;
    uint64_t b_embed = 0, b_linear = 0, b_scale = 0, b_norm = 0;
    for (int i = 0; i < st.n_tensors; ++i) {
        const llm_tensor *t = &st.tensors[i];
        if (strcmp(t->dtype, "BF16") == 0) {
            n_bf16++;
            b_bf16 += t->len;
        } else if (strcmp(t->dtype, "U8") == 0) {
            n_u8++;
            b_u8 += t->len;
        } else {
            n_other++;
            b_other += t->len;
        }
        if (strcmp(t->name, "model.embed_tokens.weight") == 0) {
            n_embed++;
            b_embed += t->len;
        } else if (strstr(t->name, "weight_scale") != NULL) {
            n_scale++;
            b_scale += t->len;
        } else if (strstr(t->name, ".weight") != NULL && strcmp(t->dtype, "U8") == 0) {
            n_linear++;
            b_linear += t->len;
        } else if (strstr(t->name, "norm.weight") != NULL) {
            n_norm++;
            b_norm += t->len;
        }
    }

    char cfgpath[4096];
    snprintf(cfgpath, sizeof cfgpath, "%s/config.json", model_dir);
    char *cfg = read_text_file(cfgpath, err, errlen);
    double hidden = 0, layers = 0, heads = 0, kv = 0, ffn = 0, vocab = 0, eps = 0, theta = 0;
    if (cfg != NULL) {
        json_number(cfg, "hidden_size", &hidden);
        json_number(cfg, "num_hidden_layers", &layers);
        json_number(cfg, "num_attention_heads", &heads);
        json_number(cfg, "num_key_value_heads", &kv);
        json_number(cfg, "intermediate_size", &ffn);
        json_number(cfg, "vocab_size", &vocab);
        json_number(cfg, "rms_norm_eps", &eps);
        json_number(cfg, "rope_theta", &theta);
        free(cfg);
    }

    sb_t sb = {buf, buflen, 0, 0};
    sb_add(&sb, "模型目录 : %s\n", model_dir);
    sb_add(&sb, "权重文件 : model.safetensors  %.2f MB (%zu 字节)\n",
           (double)st.size / (1024.0 * 1024.0), st.size);
    sb_add(&sb, "张量总数 : %d\n", st.n_tensors);
    sb_add(&sb, "  BF16   : %d 个, %.2f MB\n", n_bf16, (double)b_bf16 / (1024.0 * 1024.0));
    sb_add(&sb, "  U8     : %d 个, %.2f MB\n", n_u8, (double)b_u8 / (1024.0 * 1024.0));
    if (n_other > 0) {
        sb_add(&sb, "  其他   : %d 个, %.2f MB\n", n_other,
               (double)b_other / (1024.0 * 1024.0));
    }
    sb_add(&sb, "分类统计 :\n");
    sb_add(&sb, "  embedding(tied) : %d 个, %.2f MB\n", n_embed,
           (double)b_embed / (1024.0 * 1024.0));
    sb_add(&sb, "  三值线性权重    : %d 个, %.2f MB\n", n_linear,
           (double)b_linear / (1024.0 * 1024.0));
    sb_add(&sb, "  norm 权重       : %d 个, %.3f MB\n", n_norm, (double)b_norm / (1024.0 * 1024.0));
    sb_add(&sb, "  weight_scale    : %d 个, %zu 字节\n", n_scale, (size_t)b_scale);
    sb_add(&sb, "结构配置 : %d 层, hidden=%d, ffn=%d, heads=%d/%d (GQA), vocab=%d\n", (int)layers,
           (int)hidden, (int)ffn, (int)heads, (int)kv, (int)vocab);
    sb_add(&sb, "           rms_eps=%.0e, rope_theta=%.0f\n", eps, theta);

    const double mb = 1.0 / (1024.0 * 1024.0);
    sb_add(&sb, "关键张量 :\n");
    const llm_tensor *t = NULL;
    if ((t = llm_st_find(&st, "model.embed_tokens.weight")) != NULL) {
        sb_add(&sb, "  %-52s %-4s [%lld, %lld]  %.2f MB\n", t->name, t->dtype,
               (long long)t->shape[0], (long long)t->shape[1], (double)t->len * mb);
    }
    if ((t = llm_st_find(&st, "model.norm.weight")) != NULL) {
        sb_add(&sb, "  %-52s %-4s [%lld]\n", t->name, t->dtype, (long long)t->shape[0]);
    }
    static const char *const probe_names[] = {
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.self_attn.v_proj.weight",
        "model.layers.0.self_attn.o_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.self_attn.k_proj.weight",
    };
    for (size_t i = 0; i < 8; ++i) {
        t = llm_st_find(&st, probe_names[i]);
        if (t == NULL) {
            continue;
        }
        if (t->ndim == 2) {
            sb_add(&sb, "  %-52s %-4s 打包[%lld, %lld] → 逻辑 %lld × %lld  %.2f MB\n", t->name,
                   t->dtype, (long long)t->shape[0], (long long)t->shape[1],
                   (long long)t->shape[0] * 4, (long long)t->shape[1], (double)t->len * mb);
        } else {
            sb_add(&sb, "  %-52s %-4s [%lld]\n", t->name, t->dtype, (long long)t->shape[0]);
        }
    }

    /* 打包校验：抽查第一个 q_proj 的前 64 KiB 字节的 2-bit 码分布 */
    t = llm_st_find(&st, "model.layers.0.self_attn.q_proj.weight");
    if (t != NULL && t->len > 0) {
        const size_t take = t->len < 65536u ? (size_t)t->len : 65536u;
        const uint8_t *raw = st.base + t->off;
        uint64_t codes[4] = {0, 0, 0, 0};
        for (size_t i = 0; i < take; ++i) {
            const unsigned b = raw[i];
            codes[b & 3u]++;
            codes[(b >> 2) & 3u]++;
            codes[(b >> 4) & 3u]++;
            codes[(b >> 6) & 3u]++;
        }
        const double tot = (double)(take * 4u);
        sb_add(&sb, "打包校验 : q_proj 前 %zu 字节的 2-bit 码分布 0=%.2f%% 1=%.2f%% 2=%.2f%% 3=%.2f%%\n",
               take, 100.0 * (double)codes[0] / tot, 100.0 * (double)codes[1] / tot,
               100.0 * (double)codes[2] / tot, 100.0 * (double)codes[3] / tot);
        if (codes[3] != 0) {
            sb_add(&sb, "警告     : 出现保留码 3（应为 0）\n");
        }
    }

    llm_st_close(&st);
    return sb.trunc ? BNN_ERR_OVERFLOW : BNN_OK;
}
