/*
 * bench.c — 位运算与卷积吞吐基准
 *
 * 指标：
 *   binary_dot : Gbit/s（每纳秒处理的二值乘加位数）
 *   conv2d     : GMAC/s（每纳秒完成的二值乘加次数，1 bit 输入）
 *
 * 计时使用 CLOCK_MONOTONIC，始终累加结果防止被优化掉。
 */
#define _POSIX_C_SOURCE 199309L

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "bnn_kernel.h"
#include "bnn_ternary.h"
#include "internal.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b)
{
    const double x = *(const double *)a;
    const double y = *(const double *)b;
    return (x < y) ? -1 : (x > y);
}

static void bench_dot(size_t bits, int iters)
{
    const size_t wper = bnn_words(bits);
    uint64_t *a = (uint64_t *)malloc(wper * sizeof(uint64_t));
    uint64_t *b = (uint64_t *)malloc(wper * sizeof(uint64_t));
    if (a == NULL || b == NULL) {
        free(a);
        free(b);
        return;
    }
    for (size_t i = 0; i < wper; ++i) {
        a[i] = 0x9E3779B97F4A7C15ull * (i + 1);
        b[i] = 0xD1B54A32D192ED03ull * (i + 3);
    }

    /* 预热 */
    int acc = 0;
    for (int i = 0; i < 1000; ++i) {
        acc += bnn_binary_dot(a, b, bits);
    }

    const int reps = 7;
    double samples[reps];
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_sec();
        for (int i = 0; i < iters; ++i) {
            acc += bnn_binary_dot(a, b, bits);
        }
        samples[r] = now_sec() - t0;
    }
    qsort(samples, reps, sizeof(double), cmp_double);
    const double median = samples[reps / 2];
    const double ns_per = median * 1e9 / (double)iters;
    const double gbit = (double)bits / ns_per;

    printf("  binary_dot  bits=%-6zu iters=%-8d  %8.1f ns/次  %7.2f Gbit/s\n", bits, iters,
           ns_per, gbit);
    if (acc == 12345) {
        printf(" ");
    }
    free(a);
    free(b);
}

static void bench_ternary(size_t bits, int iters)
{
    const size_t wper = bnn_words(bits);
    uint64_t *ap = (uint64_t *)malloc(wper * 8), *an = (uint64_t *)malloc(wper * 8);
    uint64_t *bp = (uint64_t *)malloc(wper * 8), *bn = (uint64_t *)malloc(wper * 8);
    if (ap == NULL || an == NULL || bp == NULL || bn == NULL) {
        free(ap); free(an); free(bp); free(bn);
        return;
    }
    for (size_t i = 0; i < wper; ++i) {
        ap[i] = 0x9E3779B97F4A7C15ull * (i + 1);
        an[i] = 0xD1B54A32D192ED03ull * (i + 3);
        bp[i] = 0xA5A5A5A5A5A5A5A5ull * (i + 5);
        bn[i] = 0x5A5A5A5A5A5A5A5Aull * (i + 7);
    }
    int acc = 0;
    for (int i = 0; i < 500; ++i) {
        acc += bnn_ternary_dot(ap, an, bp, bn, bits);
    }

    const int reps = 5;
    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_sec();
        for (int i = 0; i < iters; ++i) {
            acc += bnn_ternary_dot(ap, an, bp, bn, bits);
        }
        const double dt = now_sec() - t0;
        if (dt < best) {
            best = dt;
        }
    }
    const double ns_per = best * 1e9 / (double)iters;
    printf("  ternary_dot  bits=%-6zu iters=%-8d  %8.1f ns/次  %7.2f Gop/s  (%s)\n", bits, iters,
           ns_per, (double)bits / ns_per, bnn_ternary_isa());
    if (acc == 12345) {
        printf(" ");
    }
    free(ap); free(an); free(bp); free(bn);
}

static void bench_conv(int32_t c, int32_t h, int32_t w, int32_t oc, int reps)
{
    const int32_t cg = (c + 63) / 64;
    const int32_t kh = 3, kw = 3, pad = 1;
    uint64_t *in = (uint64_t *)calloc((size_t)h * w * cg, sizeof(uint64_t));
    uint64_t *ker = (uint64_t *)calloc((size_t)oc * kh * kw * cg, sizeof(uint64_t));
    uint64_t *zeros = (uint64_t *)calloc((size_t)cg, sizeof(uint64_t));
    int32_t *out = (int32_t *)calloc((size_t)oc * h * w, sizeof(int32_t));
    if (in == NULL || ker == NULL || zeros == NULL || out == NULL) {
        free(in);
        free(ker);
        free(zeros);
        free(out);
        return;
    }
    for (size_t i = 0; i < (size_t)h * w * cg; ++i) {
        in[i] = 0xA5A5A5A5A5A5A5A5ull * (i + 1);
    }
    for (size_t i = 0; i < (size_t)oc * kh * kw * cg; ++i) {
        ker[i] = 0x5A5A5A5A5A5A5A5Aull * (i + 2);
    }

    bnn_conv2d_bin(in, c, h, w, ker, NULL, 0, oc, kh, kw, 1, 1, pad, zeros, out); /* 预热 */

    double best = 1e9;
    for (int r = 0; r < reps; ++r) {
        const double t0 = now_sec();
        bnn_conv2d_bin(in, c, h, w, ker, NULL, 0, oc, kh, kw, 1, 1, pad, zeros, out);
        const double dt = now_sec() - t0;
        if (dt < best) {
            best = dt;
        }
    }
    /* 二值乘加次数 = out_c * oh * ow * kh * kw * in_c */
    const double macs = (double)oc * h * w * kh * kw * c;
    printf("  conv2d      %dx%dx%-3d -> %-3d 3x3 pad1  %8.3f ms  %7.2f GMAC/s\n", c, h, w, oc,
           best * 1e3, macs / best / 1e9);
    if (out[0] == 12345) {
        printf(" ");
    }
    free(in);
    free(ker);
    free(zeros);
    free(out);
}

int main(void)
{
    printf("BNN 推理内核基准\n");
    printf("  架构 %d, 实现 %s (%d bit), ABI v%u\n\n", (int)bnn_arch_host(), bnn_isa_name(),
           bnn_isa_bits(), bnn_abi_version());

    bench_dot(256, 200000);
    bench_dot(1024, 100000);
    bench_dot(4096, 40000);
    bench_dot(65536, 3000);

    bench_ternary(1024, 100000);
    bench_ternary(4096, 40000);
    bench_ternary(65536, 3000);

    bench_conv(64, 32, 32, 64, 5);
    bench_conv(128, 16, 16, 64, 5);
    return 0;
}
