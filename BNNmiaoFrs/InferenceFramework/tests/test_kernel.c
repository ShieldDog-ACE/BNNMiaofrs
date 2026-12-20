/*
 * test_kernel.c — 位运算内核测试
 *
 * 覆盖：
 *   1. 打包/解包往返
 *   2. 二值点积已知值（含完全相反、一半相同、跨字）
 *   3. 非 64 倍数位宽的尾部掩码
 *   4. popcount 部分字
 *   5. GEMM 行主序语义
 *   6. 当前 ISA 与标量参考实现的逐位一致性（随机数据）
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bnn_kernel.h"
#include "internal.h"
#include "tinytest.h"

/* 确定性伪随机（LCG），保证可复现 */
static uint64_t g_seed = 0x243F6A8885A308D3ull;
static uint64_t next_rand(void)
{
    g_seed = g_seed * 6364136223846793005ull + 1442695040888963407ull;
    return g_seed ^ (g_seed >> 33);
}

static void fill_random(uint64_t *w, size_t n)
{
    for (size_t i = 0; i < n; ++i) {
        w[i] = next_rand();
    }
}

static int get_bit(const uint64_t *w, size_t i)
{
    return (int)((w[i >> 6] >> (i & 63u)) & 1ull);
}

/* ---- 1. 打包往返 ---- */
static void test_pack_roundtrip(void)
{
    const int8_t signs[130] = {0};
    int8_t expect[130];
    uint64_t packed[3] = {0};

    for (int i = 0; i < 130; ++i) {
        expect[i] = ((i * 7 + 3) % 5 == 0) ? -1 : 1;
    }
    bnn_pack_signs(expect, packed, 130);

    for (int i = 0; i < 130; ++i) {
        CHECK_EQ_I(get_bit(packed, (size_t)i), expect[i] > 0 ? 1 : 0);
    }
    /* 尾部位（130..191）必须为 0 */
    for (int i = 130; i < 192; ++i) {
        CHECK_EQ_I(get_bit(packed, (size_t)i), 0);
    }
    (void)signs;
}

/* ---- 2. 已知点积 ---- */
static void test_dot_known(void)
{
    uint64_t a[1], b[1], c[1];
    const int8_t va[4] = {1, -1, 1, -1};
    const int8_t same[4] = {1, -1, 1, -1};
    const int8_t opp[4] = {-1, 1, -1, 1};
    const int8_t half[4] = {1, 1, -1, -1};

    bnn_pack_signs(va, a, 4);
    bnn_pack_signs(same, b, 4);
    bnn_pack_signs(opp, c, 4);
    CHECK_EQ_I(bnn_binary_dot(a, b, 4), 4);
    CHECK_EQ_I(bnn_binary_dot(a, c, 4), -4);

    bnn_pack_signs(half, b, 4);
    CHECK_EQ_I(bnn_binary_dot(a, b, 4), 0);

    /* 1 位与 65 位边界 */
    const int8_t one_pos[1] = {1};
    const int8_t one_neg[1] = {-1};
    bnn_pack_signs(one_pos, a, 1);
    bnn_pack_signs(one_neg, b, 1);
    CHECK_EQ_I(bnn_binary_dot(a, b, 1), -1);
    CHECK_EQ_I(bnn_binary_dot(a, a, 1), 1);
}

/* ---- 3. 跨字点积 ---- */
static void test_dot_cross_word(void)
{
    int8_t va[130];
    int8_t vb[130];
    uint64_t a[3], b[3];

    for (int i = 0; i < 130; ++i) {
        va[i] = (i % 3 == 0) ? 1 : -1;
        vb[i] = va[i];
    }
    bnn_pack_signs(va, a, 130);
    bnn_pack_signs(vb, b, 130);
    CHECK_EQ_I(bnn_binary_dot(a, b, 130), 130);

    for (int i = 0; i < 130; ++i) {
        vb[i] = (int8_t)-va[i];
    }
    bnn_pack_signs(vb, b, 130);
    CHECK_EQ_I(bnn_binary_dot(a, b, 130), -130);

    /* 一半相同 */
    for (int i = 0; i < 130; ++i) {
        vb[i] = (i < 65) ? va[i] : (int8_t)-va[i];
    }
    bnn_pack_signs(vb, b, 130);
    CHECK_EQ_I(bnn_binary_dot(a, b, 130), 0);
}

/* ---- 4. popcount ---- */
static void test_popcount(void)
{
    uint64_t w[2] = {0xBULL, ~0ull};
    CHECK_EQ_I(bnn_popcount(w, 4), 3);
    CHECK_EQ_I(bnn_popcount(w, 64), 3);
    CHECK_EQ_I(bnn_popcount(w, 68), 3 + 4);
    CHECK_EQ_I(bnn_popcount(w, 0), 0);
}

/* ---- 5. GEMM ---- */
static void test_gemm(void)
{
    const int8_t in[4] = {1, -1, 1, -1};
    const int8_t w0[4] = {1, -1, 1, -1};
    const int8_t w1[4] = {-1, 1, -1, 1};
    uint64_t packed_in[1], packed_w[2], row[1];
    int32_t out[2] = {0, 0};

    bnn_pack_signs(in, packed_in, 4);
    bnn_pack_signs(w0, row, 4);
    memcpy(packed_w, row, sizeof(row));
    bnn_pack_signs(w1, row, 4);
    memcpy(packed_w + 1, row, sizeof(row));

    bnn_binary_gemm(packed_in, packed_w, out, 4, 2);
    CHECK_EQ_I(out[0], 4);
    CHECK_EQ_I(out[1], -4);
}

/* ---- 6. ISA 一致性 ---- */
static void test_isa_consistency(void)
{
    static const size_t cases[] = {1, 7, 63, 64, 65, 127, 128, 129, 1000, 4096, 4097};
    uint64_t *a = (uint64_t *)malloc(80 * sizeof(uint64_t));
    uint64_t *b = (uint64_t *)malloc(80 * sizeof(uint64_t));

    CHECK(a != NULL && b != NULL);
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        return;
    }

    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const size_t bits = cases[c];
        const size_t words = bnn_words(bits);
        fill_random(a, words);
        fill_random(b, words);
        /* 尾部多余位清零，模拟真实打包数据 */
        const size_t rem = bits & 63u;
        if (rem != 0) {
            a[words - 1] &= (1ull << rem) - 1ull;
            b[words - 1] &= (1ull << rem) - 1ull;
        }

        const int expect_dot = bnn_bits_scalar.dot(a, b, bits);
        const uint64_t expect_pc = bnn_bits_scalar.popcount(a, bits);

        CHECK_EQ_I(g_bnn_bits.dot(a, b, bits), expect_dot);
        CHECK_EQ_I(g_bnn_bits.popcount(a, bits), expect_pc);
        CHECK_EQ_I(bnn_binary_dot(a, b, bits), expect_dot);
        CHECK_EQ_I(bnn_popcount(a, bits), (int)expect_pc);
    }
    free(a);
    free(b);
}

static void test_isa_report(void)
{
    printf("  活跃实现: %s (%d bit), 架构: %d, ABI v%u\n", bnn_isa_name(), bnn_isa_bits(),
           (int)bnn_arch_host(), bnn_abi_version());
    CHECK(bnn_isa_bits() == 64 || bnn_isa_bits() == 128 || bnn_isa_bits() == 256);
    CHECK(bnn_abi_version() == 1u);
}

int main(void)
{
    printf("[test_kernel]\n");
    test_isa_report();
    test_pack_roundtrip();
    test_dot_known();
    test_dot_cross_word();
    test_popcount();
    test_gemm();
    test_isa_consistency();
    TT_REPORT("test_kernel");
}
