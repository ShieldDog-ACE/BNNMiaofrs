/*
 * cpu.c — 运行期 CPU 特性探测与内核选择
 *
 * 选择顺序（同架构内从高到低）：
 *   x86_64 : avx2 > ssse3 > popcnt > scalar
 *   i686   : sse2(SWAR 向量化) > scalar
 *   arm    : neon（aarch64 强制有 NEON）> scalar
 *
 * 说明：写 g_bnn_bits 只发生在初始化阶段，初始化幂等；
 *       多线程下最坏情况是重复探测一次，写入的是同一份结果，不产生数据竞争语义问题。
 */
#include "internal.h"

#if defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

bnn_bits_impl g_bnn_bits; /* 零初始化：由 bnn_bits_init 填充 */

static int g_bits_ready = 0;

#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
/* XGETBV(0)：读取 XCR0，判断操作系统是否保存 YMM 状态（AVX 可用性前提） */
static inline uint64_t bnn_xgetbv0(void)
{
    uint32_t lo = 0;
    uint32_t hi = 0;
    __asm__ __volatile__(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((uint64_t)hi << 32) | lo;
}
#endif

void bnn_bits_init(void)
{
    if (g_bits_ready) {
        return;
    }

    g_bnn_bits = bnn_bits_scalar; /* 先落最稳妥的兜底 */

#if defined(__x86_64__) || defined(_M_X64)
    {
        unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
        if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
            const int ssse3 = (int)((ecx >> 9) & 1u);
            const int popcnt = (int)((ecx >> 23) & 1u);
            const int osxsave = (int)((ecx >> 27) & 1u);
            const int avx = (int)((ecx >> 28) & 1u);

            if (popcnt) {
                g_bnn_bits = bnn_bits_popcnt;
            }
            if (popcnt && ssse3) {
                g_bnn_bits = bnn_bits_ssse3;
            }
            if (popcnt && ssse3 && avx && osxsave) {
                if ((bnn_xgetbv0() & 0x6u) == 0x6u) { /* XMM + YMM 均已保存 */
                    unsigned e7 = 0, b7 = 0, c7 = 0, d7 = 0;
                    if (__get_cpuid_count(7, 0, &e7, &b7, &c7, &d7) && ((b7 >> 5) & 1u)) {
                        g_bnn_bits = bnn_bits_avx2;
                    }
                }
            }
        }
    }
#elif defined(__i386__) || defined(_M_IX86)
    /* bnn_bits_sse2_32 在未开启 __SSE2__ 时内部已退回标量 SWAR */
    g_bnn_bits = bnn_bits_sse2_32;
#elif defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64)
    g_bnn_bits = bnn_bits_neon;
#endif

    g_bits_ready = 1;
}

/* 库加载即初始化，避免调用方遗漏（Rust 侧仍会显式调用 bnn_kernel_init_cpu 以保证顺序） */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((constructor)) static void bnn_bits_ctor(void)
{
    bnn_bits_init();
}
#endif

/* ------------------------------------------------------------------ */
/* 对外信息查询                                                        */
/* ------------------------------------------------------------------ */

bnn_arch_t bnn_arch_host(void)
{
#if defined(__x86_64__) || defined(_M_X64)
    return BNN_ARCH_X64;
#elif defined(__i386__) || defined(_M_IX86)
    return BNN_ARCH_X86;
#elif defined(__aarch64__) || defined(__ARM_NEON) || defined(_M_ARM64) || defined(__arm__)
    return BNN_ARCH_ARM;
#else
    return BNN_ARCH_UNKNOWN;
#endif
}

const char *bnn_isa_name(void)
{
    bnn_bits_init();
    return g_bnn_bits.name;
}

int bnn_isa_bits(void)
{
    bnn_bits_init();
    return g_bnn_bits.width;
}

uint32_t bnn_abi_version(void) { return 1u; }

void bnn_kernel_init_cpu(void) { bnn_bits_init(); }

/* 状态码字符串 */
const char *bnn_status_str(bnn_status st)
{
    switch (st) {
    case BNN_OK:
        return "ok";
    case BNN_ERR_ARG:
        return "参数非法";
    case BNN_ERR_IO:
        return "文件读写失败";
    case BNN_ERR_FORMAT:
        return "模型格式错误";
    case BNN_ERR_NOMEM:
        return "内存不足";
    case BNN_ERR_DIM:
        return "维度不匹配";
    case BNN_ERR_LAYOUT:
        return "位布局不匹配";
    case BNN_ERR_UNSUPPORTED:
        return "当前构建不支持";
    case BNN_ERR_OVERFLOW:
        return "数据长度越界";
    default:
        return "未知状态";
    }
}

/* 形状工具 */
size_t bnn_shape_count(bnn_shape s)
{
    if (s.c <= 0 || s.h <= 0 || s.w <= 0) {
        return 0;
    }
    size_t n = (size_t)s.c;
    if (n > SIZE_MAX / (size_t)s.h) {
        return 0;
    }
    n *= (size_t)s.h;
    if (n > SIZE_MAX / (size_t)s.w) {
        return 0;
    }
    return n * (size_t)s.w;
}

size_t bnn_words_for(size_t n) { return (n + 63u) >> 6; }
