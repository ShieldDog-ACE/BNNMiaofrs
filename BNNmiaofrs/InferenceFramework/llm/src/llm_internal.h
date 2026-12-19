/*
 * llm_internal.h — BitNet 推理模块内部接口
 */
#ifndef BNN_LLM_INTERNAL_H
#define BNN_LLM_INTERNAL_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bnn_llm.h"
#include "bnn_types.h"

/* ---------------------------------------------------------------- */
/* 错误信息                                                          */
/* ---------------------------------------------------------------- */
static inline void llm_seterr(char *err, size_t errlen, const char *fmt, ...)
{
    if (err == NULL || errlen == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

/* ---------------------------------------------------------------- */
/* safetensors（mmap + 头解析）                                       */
/* ---------------------------------------------------------------- */
typedef struct {
    char *name;
    char dtype[8];
    int ndim;
    int64_t shape[4];
    uint64_t off; /* 文件内绝对偏移 */
    uint64_t len; /* 字节数 */
} llm_tensor;

typedef struct {
    uint8_t *base;
    size_t size;
    int fd;
    int is_mmap;
    llm_tensor *tensors;
    int n_tensors;
} llm_st;

int llm_st_open(llm_st *st, const char *path, char *err, size_t errlen);
void llm_st_close(llm_st *st);
const llm_tensor *llm_st_find(const llm_st *st, const char *name);

/* ---------------------------------------------------------------- */
/* 线程池                                                            */
/* ---------------------------------------------------------------- */
typedef void (*llm_worker_fn)(void *arg, int tid, int nthreads);

typedef struct llm_pool llm_pool;
llm_pool *llm_pool_new(int nthreads);
void llm_pool_free(llm_pool *p);
int llm_pool_threads(const llm_pool *p);
void llm_pool_run(llm_pool *p, llm_worker_fn fn, void *arg);

/* ---------------------------------------------------------------- */
/* 数值工具                                                          */
/* ---------------------------------------------------------------- */
static inline float llm_bf16_to_f32(uint16_t b)
{
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float llm_bf16_at(const uint8_t *p, size_t i)
{
    uint16_t b;
    memcpy(&b, p + 2 * i, 2);
    return llm_bf16_to_f32(b);
}

static inline float llm_bf16_scalar(const uint8_t *p)
{
    uint16_t b;
    memcpy(&b, p, 2);
    return llm_bf16_to_f32(b);
}

static inline double llm_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

/* ---------------------------------------------------------------- */
/* 内核：qlinear.c                                                   */
/* ---------------------------------------------------------------- */
/* 三值线性 W1A8：
 *   packed: [out/4, in] U8，out 必须被 4 整除；
 *   y[o] = weight_scale * (Σ_c W[o,c]*x_q[c]) / s，其中 s = 127/max|x|。
 * xq_buf: 至少 in 字节的 int8 暂存区。 */
void llm_qlinear(llm_pool *pool, const uint8_t *packed, float weight_scale,
                 const float *x, float *y, int out, int in, int8_t *xq_buf);

/* tied lm_head（BF16 精确保留作参考/测试）：logits[v] = Σ_d bf16_embed[v,d] * x[d]。 */
void llm_lm_head(llm_pool *pool, const uint8_t *embed_bf16, const float *x,
                 float *logits, int vocab, int hidden);

/* 把 BF16 embedding 逐行量化成 int8（对称，scale=amax/127）+ 每行 f32 scale。
 * wq: [vocab, hidden] int8；wscale: [vocab] f32。 */
void llm_lm_head_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                          int8_t *wq, float *wscale);

/* int8 lm_head：x 先 per-token int8 量化，权重 int8 点积（AVX2 vpmaddubsw 符号技巧），
 * logits[v] = wscale[v] * Σ(qrow·qx) / scale_x。qx_buf: hidden 字节暂存。 */
void llm_lm_head_q8(llm_pool *pool, const int8_t *wq, const float *wscale, const float *x,
                    float *logits, int vocab, int hidden, int8_t *qx_buf);

/* 批量三值线性（W1A8，B 个 token 共享权重读取）：
 *   x_batch: [B, in] f32（token 主序），y_batch: [B, out] f32；
 *   xq_buf: [B, in] int8 暂存；mult_buf/sum_buf: [B] 暂存（wscale/s 与 Σxq）。 */
void llm_qlinear_batch(llm_pool *pool, const uint8_t *packed, float weight_scale,
                       const float *x_batch, float *y_batch, int B, int out, int in,
                       int8_t *xq_buf, float *mult_buf, int32_t *sum_buf);

/* 合并调用：多个共享同一输入 x 的三值线性权重一次池调度完成（q/k/v、gate/up），
 * 输入量化只做一次、每层栅栏数 7→4。数值与逐矩阵调用 llm_qlinear 逐位一致。 */
#define LLM_QLIN_MAX_ITEMS 8
typedef struct {
    const uint8_t *packed;
    float weight_scale;
    float *y;
    int out;
} llm_qlin_spec;

void llm_qlinear_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items, const float *x,
                       int in, int8_t *xq_buf);

/* 批量合并调用（prefill）：语义同上，B 个 token。 */
void llm_qlinear_batch_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items,
                             const float *x_batch, int B, int in, int8_t *xq_buf,
                             float *mult_buf, int32_t *sum_buf);

/* int4 lm_head（分组对称量化，每 G 列一个 f32 scale）：
 *   w4: [vocab, hidden/2] U8（字节 j 低 nibble=列 2j，高 nibble=列 2j+1，码=q+8，q∈[-7,7]）；
 *   gscale: [vocab, ng] f32（ng=ceil(hidden/G)）。
 * 粗排全部词表后取 top-K，用原 BF16 embedding 行重算精确 logits 覆盖（重排）。 */
void llm_lm_head_q4_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w4, float *gscale);
void llm_lm_head_q4(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w4,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf);

/* int2 lm_head（2 bit/权重 + 每组 f32 scale，对称半整数 8→4 级）+ top-256 BF16 重排：
 *   w2: [vocab, hidden/4] U8（字节 j 的 2-bit 段依次为列 4j+0..4j+3，码=round(w/scale+1.5)）；
 * 要求 hidden % 128 == 0、group 为 128 的倍数。 */
void llm_lm_head_q2_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w2, float *gscale);
void llm_lm_head_q2(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w2,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf);

/* int3 lm_head（3 bit/权重：2-bit 低位平面 + 1-bit 高位平面，8 级对称量化）+ top-256 重排。
 * 行布局：每 128 列 48 字节 = 低 2-bit 32 字节（同 int2）+ 高 1-bit 16 字节
 * （4 个 u32，第 k 个 word 的第 j 位 = 列 4j+k 的高位）。 */
void llm_lm_head_q3_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w3, float *gscale);
void llm_lm_head_q3(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w3,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf);

/* base-3 打包三值线性（P2-A）：每行 5 trit/字节（3^5=243），权重
 * 521 MB → 417 MB。行字节数 M=align32(ceil(in/5))，列在打包时重排使解码
 * digit 流与连续激活对齐；xbuf 至少 5*M 字节（量化后的 x 零填充到 5M）。 */
int llm_b3_rowbytes(int in);
void llm_qlinear_b3(llm_pool *pool, const uint8_t *w3, float weight_scale, const float *x,
                    float *y, int out, int in, int8_t *xbuf);
void llm_qlinear_b3_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items, const float *x,
                          int in, int8_t *xbuf);
void llm_qlinear_b3_batch_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items,
                                const float *x_batch, int B, int in, int8_t *xbuf,
                                float *mult_buf, int32_t *sum_buf);
/* 把 safetensors 的 2-bit 4 行交错打包（[out/4, in]）转换为 base-3 逐行格式。 */
void llm_pack2_to_b3(llm_pool *pool, const uint8_t *src2, int out, int in, uint8_t *dst3);

/* 是否启用 AVX2 路径（运行期探测）。 */
int llm_has_avx2(void);

/* ---------------------------------------------------------------- */
/* 算子：ops.c                                                       */
/* ---------------------------------------------------------------- */
void llm_rmsnorm(float *out, const float *x, const float *w, int n, float eps);

/* 预计算 RoPE cos/sin 表：[max_pos, half] */
void llm_rope_build(float *cos_tab, float *sin_tab, int half, int max_pos, float theta);

/* 对 [n_heads, head_dim] 应用 rotate-half RoPE（位置 pos）。 */
void llm_rope_apply(float *v, int n_heads, int head_dim, int pos,
                    const float *cos_tab, const float *sin_tab);

/* GQA 单 token 因果注意力（pos 为当前写入位置，KV 按环形槽 t%ctx 存放）。
 * k_cache / v_cache 布局：[n_kv, ctx, head_dim]。out: [n_heads*head_dim]。
 * t_start：注意力窗口起点（含），完整上下文传 0；滑动窗口传 max(0, pos-win+1)。
 * 只读逻辑位置 t∈[t_start,pos]，物理槽位 slot=t%ctx；scores 按窗口内下标 [0,n) 写入。 */
void llm_attention(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                   int pos, int t_start, int ctx, const float *k_cache, const float *v_cache,
                   float *scores);

void llm_relu2_mul(float *out, const float *gate, const float *up, int n);

/* f16 KV cache：写入时 f32→f16（F16C 向量化），注意力对 heads [h0,h1) 计算。
 * scores 至少 (pos-t_start+1) 个 float（调用方按线程提供独立缓冲）。 */
void llm_kv_store_f16(uint16_t *dst, const float *src, int n);
void llm_attention_f16_slice(float *out, const float *q, int n_heads, int n_kv, int head_dim,
                             int h0, int h1, int pos, int t_start, int ctx,
                             const uint16_t *k_cache, const uint16_t *v_cache, float *scores);

/* ---------------------------------------------------------------- */
/* 验证辅助（transformer.c）：用最近一次前向的归一化 hidden（m->h）比较  */
/* 当前 lm_head（int4+重排）与精确 BF16 lm_head 的 argmax / top-K 一致率 */
/* ---------------------------------------------------------------- */
typedef struct {
    int32_t arg_cur;
    int32_t arg_exact;
    float max_abs_diff;   /* 当前 logits 与精确值的最大绝对差 */
    float max_exact_abs;  /* 精确 logits 的最大绝对值 */
    int32_t top1_exact;   /* 当前 top-1 的 logit 是否与精确值逐位相等 */
    int32_t top64_hit;    /* 精确 top-64 中当前 logit 与精确值逐位相等的个数（重排覆盖数） */
} llm_lmhead_check;

int32_t llm_lmhead_check_run(bnn_llm *m, llm_lmhead_check *out);

#endif /* BNN_LLM_INTERNAL_H */
