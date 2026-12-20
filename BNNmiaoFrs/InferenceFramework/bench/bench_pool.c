/*
 * bench_pool.c — llm 线程池栅栏延迟微基准
 *
 * 空任务 llm_pool_run 平均耗时（µs/次），用于对比 mutex+condvar 栅栏与
 * 混合自旋栅栏的开销，并估算每 token 210/121 次同步的固定成本。
 */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>

#include "llm_internal.h"

static void empty_worker(void *arg, int tid, int nthreads)
{
    (void)arg;
    (void)tid;
    (void)nthreads;
}

int main(void)
{
    const int thr[] = {1, 2, 3, 4, 6, 8};
    const int nthr = (int)(sizeof thr / sizeof thr[0]);
    const int iters = 20000;
    printf("llm_pool_run 空任务栅栏延迟（%d 次平均）\n", iters);
    for (int k = 0; k < nthr; ++k) {
        const int n = thr[k];
        llm_pool *p = llm_pool_new(n);
        if (p == NULL) {
            printf("  threads=%d 创建失败\n", n);
            continue;
        }
        for (int i = 0; i < 1000; ++i) {
            llm_pool_run(p, empty_worker, NULL);
        }
        const double t0 = llm_now_ms();
        for (int i = 0; i < iters; ++i) {
            llm_pool_run(p, empty_worker, NULL);
        }
        const double dt = llm_now_ms() - t0;
        const double per = dt * 1e3 / (double)iters; /* µs */
        printf("  threads=%d  %7.2f µs/次   ×210 = %5.2f ms   ×121 = %5.2f ms\n", n, per,
               per * 210.0 / 1e3, per * 121.0 / 1e3);
        llm_pool_free(p);
    }
    return 0;
}
