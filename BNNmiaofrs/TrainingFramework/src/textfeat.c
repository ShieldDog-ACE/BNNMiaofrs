/*
 * textfeat.c — 文本 → ±1 特征（训练与推理共用同一套散列）
 *
 * 规则：
 *   1. 按 UTF-8 解码为码点序列；
 *   2. 每个码点、以及每个相邻码点对，各做一次 FNV-1a；
 *   3. 散列值 h 映射到 nbits 内的一个下标，符号取 h 的第 16 位。
 * 结果只取决于文本与 nbits，故训练（C 侧）与推理（Rust 经 FFI 调用）完全一致。
 *
 * 这是「极简词袋」，不是分词器：够用于意图分类的小模型，不追求覆盖率。
 */
#include "internal.h"

static uint32_t fnv1a32(const uint8_t *p, size_t n, uint32_t seed)
{
    uint32_t h = seed;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 16777619u;
    }
    return h;
}

/* 解码一个 UTF-8 码点，返回消耗字节数（非法字节按单字节处理） */
static int utf8_next(const uint8_t **pp, const uint8_t *end, uint32_t *cp)
{
    const uint8_t *p = *pp;
    if (p >= end) {
        return 0;
    }
    const uint8_t b = p[0];
    int len = 1;
    uint32_t v = b;
    if ((b & 0xE0) == 0xC0) {
        len = 2;
        v = b & 0x1Fu;
    } else if ((b & 0xF0) == 0xE0) {
        len = 3;
        v = b & 0x0Fu;
    } else if ((b & 0xF8) == 0xF0) {
        len = 4;
        v = b & 0x07u;
    }
    if (p + len > end) {
        len = 1;
    } else {
        for (int i = 1; i < len; ++i) {
            v = (v << 6) | (uint32_t)(p[i] & 0x3F);
        }
    }
    *pp = p + len;
    *cp = v;
    return len;
}

static void set_feature(int8_t *out, int32_t nbits, uint32_t h)
{
    const uint32_t idx = h % (uint32_t)nbits;
    out[idx] = ((h >> 16) & 1u) ? 1 : -1;
}

void bnn_text_features(const char *utf8, int32_t nbits, int8_t *out)
{
    if (utf8 == NULL || out == NULL || nbits <= 0) {
        return;
    }
    memset(out, -1, (size_t)nbits);

    const uint8_t *p = (const uint8_t *)utf8;
    const uint8_t *end = p + strlen(utf8);
    uint32_t prev = 0;
    int has_prev = 0;

    while (p < end) {
        uint32_t cp = 0;
        if (utf8_next(&p, end, &cp) == 0) {
            break;
        }
        const uint8_t *bytes = (const uint8_t *)&cp;
        set_feature(out, nbits, fnv1a32(bytes, sizeof(cp), 2166136261u));
        if (has_prev) {
            const uint32_t pair[2] = {prev, cp};
            set_feature(out, nbits,
                        fnv1a32((const uint8_t *)pair, sizeof(pair), 2166136261u));
        }
        prev = cp;
        has_prev = 1;
    }
}
