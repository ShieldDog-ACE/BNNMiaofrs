/*
 * bench_membw.c — 本机内存读带宽上限测量（多线程流式读 850 MB）
 *
 * 用途：给 BitNet 2B-4T 的 decode 算 roofline：每 token 必须从 DRAM 读约
 * 0.85 GB 权重，因此 tok/s 上限 = 实测读带宽 / 每 token 字节数。
 *
 * 测量 1..8/12 线程、有无软件预取下的顺序读吞吐（纯流式，超出 L3 缓存）。
 */
#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

typedef struct {
    const uint8_t *buf;
    size_t off;
    size_t len;
    int prefetch;
    volatile uint64_t sum;
} worker_arg;

static void *worker(void *vp)
{
    worker_arg *a = (worker_arg *)vp;
    const uint8_t *b = a->buf + a->off;
    const size_t n = a->len;
    uint64_t s = 0;
    for (size_t i = 0; i < n; i += 8) {
        if (a->prefetch && i + 4096 < n) {
            __builtin_prefetch(b + i + 4096, 0, 0);
        }
        uint64_t v;
        memcpy(&v, b + i, 8);
        s += v;
    }
    a->sum = s;
    return NULL;
}

int main(void)
{
    const size_t bytes = 850ull << 20; /* 约等于每 token 权重访存量 */
    uint8_t *buf = NULL;
    if (posix_memalign((void **)&buf, 64, bytes) != 0 || buf == NULL) {
        return 1;
    }
    memset(buf, 1, bytes);

    const int thr[] = {1, 2, 3, 4, 5, 6, 8, 12};
    const int nthr = (int)(sizeof thr / sizeof thr[0]);
    printf("内存读带宽上限（%.0f MB 流式读，单/多线程、无/有预取）\n", (double)bytes / 1048576.0);
    for (int pf = 0; pf <= 1; ++pf) {
        for (int k = 0; k < nthr; ++k) {
            const int n = thr[k];
            pthread_t th[16];
            worker_arg ar[16];
            const size_t chunk = bytes / (size_t)n;
            for (int i = 0; i < n; ++i) {
                ar[i].buf = buf;
                ar[i].off = (size_t)i * chunk;
                ar[i].len = (i == n - 1) ? bytes - (size_t)i * chunk : chunk;
                ar[i].prefetch = pf;
                ar[i].sum = 0;
            }
            double best = 1e9;
            for (int r = 0; r < 4; ++r) {
                for (int i = 1; i < n; ++i) {
                    pthread_create(&th[i], NULL, worker, &ar[i]);
                }
                const double t0 = now_sec();
                worker(&ar[0]);
                for (int i = 1; i < n; ++i) {
                    pthread_join(th[i], NULL);
                }
                const double dt = now_sec() - t0;
                if (dt < best) {
                    best = dt;
                }
            }
            printf("  prefetch=%d  threads=%2d  %6.1f ms/pass  %5.2f GB/s\n", pf, n,
                   best * 1e3, (double)bytes / best / 1e9);
        }
    }
    free(buf);
    return 0;
}
