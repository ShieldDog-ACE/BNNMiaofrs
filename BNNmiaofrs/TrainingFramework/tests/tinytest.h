/* tinytest.h — 极简 C 测试宏（零依赖） */
#ifndef TINYTEST_H
#define TINYTEST_H

#include <stdio.h>

static int tt_fail = 0;
static int tt_pass = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (cond) {                                                       \
            ++tt_pass;                                                    \
        } else {                                                          \
            ++tt_fail;                                                    \
            printf("  FAIL %s:%d  %s\n", __func__, __LINE__, #cond);      \
        }                                                                 \
    } while (0)

#define CHECK_EQ_I(a, b)                                                  \
    do {                                                                  \
        long long va_ = (long long)(a);                                   \
        long long vb_ = (long long)(b);                                   \
        if (va_ == vb_) {                                                 \
            ++tt_pass;                                                    \
        } else {                                                          \
            ++tt_fail;                                                    \
            printf("  FAIL %s:%d  %s=%lld != %s=%lld\n", __func__,        \
                   __LINE__, #a, va_, #b, vb_);                           \
        }                                                                 \
    } while (0)

#define CHECK_NEAR(a, b)                                                  \
    do {                                                                  \
        double va_ = (double)(a);                                         \
        double vb_ = (double)(b);                                         \
        if ((va_ - vb_) < 1e-5 && (vb_ - va_) < 1e-5) {                   \
            ++tt_pass;                                                    \
        } else {                                                          \
            ++tt_fail;                                                    \
            printf("  FAIL %s:%d  %s=%.6f != %s=%.6f\n", __func__,        \
                   __LINE__, #a, va_, #b, vb_);                           \
        }                                                                 \
    } while (0)

#define TT_REPORT(name)                                                   \
    do {                                                                  \
        printf("%s: %d 通过, %d 失败\n", name, tt_pass, tt_fail);         \
        return tt_fail == 0 ? 0 : 1;                                      \
    } while (0)

#endif /* TINYTEST_H */
