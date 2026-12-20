/*
 * bits_aarch64.c — ARM NEON 位运算内核（aarch64 / armv7）
 *
 * 128 位 XNOR：(~a ^ b) 的补码形式，即 vmvn(veor(a,b))；
 * popcount：vcntq_u8 逐字节计数后 vpadalq_u8 累加，末尾横向求和。
 * 该实现同时适用于 aarch64 与 32 位 ARMv7-A（NEON 可用时）。
 */
#if defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)

#include <arm_neon.h>

#include "internal.h"

/* uint16x8 累加器横向求和（aarch64 / armv7 通用写法） */
static inline uint64_t neon_hsum_u16x8(uint16x8_t acc)
{
    uint32x4_t s = vpaddlq_u16(acc);
    uint64x2_t t = vpaddlq_u32(s);
    return (uint64_t)vget_lane_u64(vget_low_u64(t), 0);
}

static uint64_t neon_popcount(const uint64_t *words, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint16x8_t acc = vdupq_n_u16(0);
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        uint8x16_t v = vld1q_u8((const uint8_t *)(const void *)(words + i));
        acc = vpadalq_u8(acc, vcntq_u8(v));
    }
    uint64_t total = neon_hsum_u16x8(acc);

    for (; i < full; ++i) {
        total += bnn_swar_popcount64(words[i]);
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        total += bnn_swar_popcount64(words[full] & mask);
    }
    return total;
}

static int neon_dot(const uint64_t *a, const uint64_t *b, size_t bits)
{
    size_t full = bits >> 6;
    size_t rem = bits & 63u;
    uint16x8_t acc = vdupq_n_u16(0);
    size_t i = 0;

    for (; i + 2 <= full; i += 2) {
        uint8x16_t va = vld1q_u8((const uint8_t *)(const void *)(a + i));
        uint8x16_t vb = vld1q_u8((const uint8_t *)(const void *)(b + i));
        uint8x16_t eq = vmvnq_u8(veorq_u8(va, vb)); /* 逐位相等 = 1 */
        acc = vpadalq_u8(acc, vcntq_u8(eq));
    }
    uint64_t same = neon_hsum_u16x8(acc);

    for (; i < full; ++i) {
        same += bnn_swar_popcount64(~(a[i] ^ b[i]));
    }
    if (rem != 0) {
        uint64_t mask = (1ull << rem) - 1ull;
        same += bnn_swar_popcount64((~(a[full] ^ b[full])) & mask);
    }
    return (int)((int64_t)(same << 1) - (int64_t)bits);
}

const bnn_bits_impl bnn_bits_neon = {
    "neon",
    BNN_ISA_NEON,
    128,
    neon_popcount,
    neon_dot,
    bnn_pack_signs_ref,
};

#else
/* 非 ARM 平台：保持翻译单元非空，避免 -Wpedantic 空单元告警 */
typedef int bnn_unused_aarch64_t;
#endif /* __aarch64__ || __ARM_NEON */
