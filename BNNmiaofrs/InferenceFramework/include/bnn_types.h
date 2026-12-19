/*
 * bnn_types.h — 推理框架公共类型与状态码
 *
 * 约束（见 ../../AI-BNN任务书/准则.md）：
 *   - 纯 CPU 计算，不使用 GPU / CUDA / TPU / NPU；
 *   - 仅 C / C++ / 汇编 实现，调用层由 Rust 经 FFI 驱动；
 *   - 兼容 x64 / arm / x86 三架构。
 *
 * 位约定与 Rust 调用层一致：bit = 1 表示 +1，bit = 0 表示 -1；每 64 位一个 uint64_t 词。
 */
#ifndef BNN_TYPES_H
#define BNN_TYPES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 导出修饰：静态库默认可见；如需共享库可定义 BNN_BUILD_SHARED。 */
#if defined(_WIN32)
#define BNN_API __declspec(dllexport)
#elif defined(__GNUC__)
#define BNN_API __attribute__((visibility("default")))
#else
#define BNN_API
#endif

/* 统一状态码（负数表示错误）。 */
typedef enum bnn_status {
    BNN_OK = 0,
    BNN_ERR_ARG = -1,         /* 参数非法（空指针、负数维度等） */
    BNN_ERR_IO = -2,          /* 文件读写失败 */
    BNN_ERR_FORMAT = -3,      /* 模型格式/魔数/版本不符 */
    BNN_ERR_NOMEM = -4,       /* 内存分配失败 */
    BNN_ERR_DIM = -5,         /* 维度不匹配或层间形状不连续 */
    BNN_ERR_LAYOUT = -6,      /* 位布局不匹配（线性 vs 通道分组） */
    BNN_ERR_UNSUPPORTED = -7, /* 当前构建/架构不支持该操作 */
    BNN_ERR_OVERFLOW = -8     /* 数据长度越界或超出上限 */
} bnn_status;

/* 状态码转可读字符串（返回静态常量，不释放）。 */
BNN_API const char *bnn_status_str(bnn_status st);

/* 架构族：与 Rust 侧 bnn_core::arch::Arch 对应。 */
typedef enum bnn_arch {
    BNN_ARCH_UNKNOWN = 0,
    BNN_ARCH_X64 = 1, /* x86_64 / AMD64 */
    BNN_ARCH_ARM = 2, /* aarch64 / armv7 */
    BNN_ARCH_X86 = 3  /* i686 32 位 */
} bnn_arch_t;

/* 实际选中的位运算实现（运行期探测结果）。 */
typedef enum bnn_isa {
    BNN_ISA_SCALAR = 0, /* 纯标量 SWAR，任何架构可用 */
    BNN_ISA_SSE2 = 1,   /* x64/x86 128 位 SSE2 */
    BNN_ISA_SSSE3 = 2,  /* x64 128 位 + pshufb 查表 popcount */
    BNN_ISA_AVX2 = 3,   /* x64 256 位 */
    BNN_ISA_NEON = 4    /* ARM NEON 128 位 */
} bnn_isa_t;

/* 张量形状（激活值布局：C 通道、H 高、W 宽；DENSE 层为 {n,1,1}）。 */
typedef struct bnn_shape {
    int32_t c;
    int32_t h;
    int32_t w;
} bnn_shape;

/* 打包位布局。同一位数据有两种解释方式，框架显式区分。 */
typedef enum bnn_layout {
    /* 线性布局：第 i 位对应线性下标 i，词下标 i/64。DENSE 层使用。 */
    BNN_LAYOUT_LINEAR = 0,
    /* 通道分组布局（空间主序、通道组最内）：词下标 = (h * W + w) * CG + cg，
       CG = ceil(C/64)，组内第 j 位对应通道 cg*64 + j，未用尾位恒为 0。
       该布局使同一空间位置的全部通道组词连续，卷积可对整段做一次 XNOR 点积。
       CONV2D / MAXPOOL / BINARIZE / FLATTEN 使用。 */
    BNN_LAYOUT_CHANNEL_GROUPED = 1
} bnn_layout;

/* 形状内元素总数（c*h*w），溢出时返回 0。 */
BNN_API size_t bnn_shape_count(bnn_shape s);

/* 打包 n 位所需的 64 位词数。 */
BNN_API size_t bnn_words_for(size_t n);

#ifdef __cplusplus
}
#endif

#endif /* BNN_TYPES_H */
