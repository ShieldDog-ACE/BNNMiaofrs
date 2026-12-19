/*
 * bnn_llm.h — BitNet b1.58 Transformer 推理（纯 C 内核，纯 CPU）
 *
 * 目标：在 InferenceFramework 里端到端运行 microsoft/bitnet-b1.58-2B-4T
 * （safetensors 权重）。与 bnn_infer.h 的二值 CNN 图执行器并列，共用 pure-C /
 * 多架构约束；调用与编排（分词、采样、CLI）在 Rust 侧完成。
 *
 * 权重格式（已核实）：
 *   - 三值线性权重 U8 打包：逻辑 [out, in] → 存储 [out/4, in]，
 *     每字节 4 个 2-bit 码（低比特在前），第 k 段对应逻辑行 r + k*(out/4)；
 *     码 0/1/2 对应权重 -1/0/+1。
 *   - weight_scale 为每线性层一个 BF16 标量；norm 权重为 BF16。
 *   - 线性语义为 W1A8：x 先 per-token 对称 int8 量化（s = 127/max|x|），
 *     y = weight_scale * (W·x_q) / s。
 */
#ifndef BNN_LLM_H
#define BNN_LLM_H

#include "bnn_types.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct bnn_llm bnn_llm;

typedef struct bnn_llm_stats {
    int32_t n_layers;
    int32_t hidden;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t ffn;
    int32_t vocab;
    int32_t ctx;
    int32_t max_pos;
    int32_t threads;
    int32_t isa_avx2;
    uint64_t steps;
    double t_total_ms;   /* 累计耗时（ms） */
    double t_qlinear_ms; /* 三值线性 */
    double t_attn_ms;    /* 注意力 + 缓存 */
    double t_lmhead_ms;  /* tied lm_head（embed BF16 点积） */
    double t_other_ms;   /* embedding / norm / rope / relu2 */
} bnn_llm_stats;

/* 加载模型目录（需含 config.json、model.safetensors）。
 * ctx：KV cache 容量（token 数）；threads：计算线程数（<=0 用 1）。 */
BNN_API bnn_llm *bnn_llm_load(const char *model_dir, int32_t ctx, int32_t threads,
                              char *err, size_t errlen);

BNN_API void bnn_llm_free(bnn_llm *m);

/* 滑动窗口 KV 上下文开关（“连续滑动上下文” vs “无跨上下文”）。
 * win = 0（默认）：关闭，完整上下文，pos 须 < ctx（无跨上下文）。
 * win > 0：启用滑动窗口，只读最近 win 个 token（含当前），pos 可连续超过 ctx
 *         （上限 max_pos，KV 按 pos%ctx 环形复用）。win 会钳制到 ctx。
 * 可在加载后随时切换；加载时默认值可用环境变量 BNN_CTX_WINDOW=n 设置。 */
BNN_API int32_t bnn_llm_set_window(bnn_llm *m, int32_t win);
BNN_API int32_t bnn_llm_get_window(const bnn_llm *m);

/* 清空 KV cache 与统计。 */
BNN_API void bnn_llm_reset(bnn_llm *m);

/* 前向一个 token：写入位置 pos，并把 logits（vocab 个 f32）写到 out_logits。
 * out_logits 可为 NULL（结果留在内部缓冲，用 bnn_llm_logits 取）。 */
BNN_API int32_t bnn_llm_step(bnn_llm *m, int32_t token, int32_t pos, float *out_logits,
                             char *err, size_t errlen);

/* 批量前向 n 个 token（位置 pos..pos+n-1 连续写入 KV cache），
 * 只计算最后一个 token 的 logits（中间 token 不做 lm_head）。
 * 语义等价于对这些 token 逐次调用 bnn_llm_step 并取最后一次的 logits。 */
BNN_API int32_t bnn_llm_prefill(bnn_llm *m, const int32_t *tokens, int32_t n, int32_t pos,
                                float *out_logits, char *err, size_t errlen);

/* 最近一次 step 的 logits（vocab 个 f32）；无则 NULL。 */
BNN_API const float *bnn_llm_logits(const bnn_llm *m);

BNN_API int32_t bnn_llm_vocab(const bnn_llm *m);
BNN_API void bnn_llm_get_stats(const bnn_llm *m, bnn_llm_stats *out);
BNN_API void bnn_llm_reset_stats(bnn_llm *m);

/* 只读检查模型目录：打印张量统计、关键张量形状、打包校验。 */
BNN_API int32_t bnn_llm_inspect(const char *model_dir, char *buf, size_t buflen,
                                char *err, size_t errlen);

/* 把 model.safetensors 转成离线对齐格式 <out_path>.bnnllm（含 base-3 三值权重、
 * int2/int4 lm_head、f32 norm；lm_mode=2 或 4）。加载时若有 model.bnnllm 则
 * mmap 直读，免去转换与拷贝（加载时间从 ~1s → ~0.1s）。 */
BNN_API int32_t bnn_llm_convert(const char *model_dir, const char *out_path, int32_t lm_mode,
                                char *err, size_t errlen);

#ifdef __cplusplus
}
#endif

#endif /* BNN_LLM_H */
