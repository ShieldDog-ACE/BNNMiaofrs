/*
 * qlinear.c — BitNet 三值线性（W1A8）与 tied lm_head 内核
 *
 * 三值权重以 2-bit 打包存储（P[out/4, in]，每字节 4 个逻辑行的码）：
 *   累加恒等式：  Σ_c W[r,c]·x[c] = Σ_c (code[r,c] − 1)·x[c]
 *             = Σ_c code[r,c]·x[c] − Σ_c x[c]
 * 因此用 vpmaddubsw（u8 × s8 → s16）直接乘「码」，全部行算完统一减去
 * 激活的整数和 sum_x，即可一次处理 4 个逻辑输出行（一个打包字节行）。
 *
 * AVX2 路径：每次取 32 个打包列字节，移位+掩码拆出 4 个 2-bit 平面，
 * 各与 32 个 int8 激活做 vpmaddubsw + vpmaddwd 累加进 4 个 int32 向量。
 * 非 AVX2：同一恒等式的标量版本（三架构可用）。
 *
 * 多线程：持久线程池（pthread），按打包行（或词表行）分块；主线程也参与计算。
 * 小矩阵（< 1 MiB 权重）单线程，避免调度开销。
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE 1 /* pthread_setaffinity_np / CPU_SET */
#endif
#include "llm_internal.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#if defined(__linux__)
#include <sched.h>
#endif

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define LLM_X86 1
#else
#define LLM_X86 0
#endif

/* ---------------------------------------------------------------- */
/* 线程池（混合自旋栅栏：忙等一小段时间，超时后再进 condvar 睡眠）      */
/* ---------------------------------------------------------------- */

/* 自旋等待次数：pause 约 30-100 周期，4000 次 ≈ 40-100 µs。
 * token 间空闲通常远超此值，睡眠后不占 CPU；decode 期间调用间隔 < 100 µs
 * （相邻矩阵/层），命中快路径（约 1-3 µs/次，而非 mutex+condvar 的 11.6 µs）。 */
#define LLM_POOL_SPIN 4000

static inline void llm_cpu_relax(void)
{
#if defined(__x86_64__) || defined(__i386__)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_ia32_pause();
#endif
#elif defined(__aarch64__) || defined(__arm__)
#if defined(__GNUC__) || defined(__clang__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
#else
    atomic_signal_fence(memory_order_seq_cst);
#endif
}

typedef struct {
    llm_pool *pool;
    int tid;
    int cpu;
    pthread_t thread;
} llm_worker;

struct llm_pool {
    int n;
    _Atomic unsigned seq;
    _Atomic int remaining;
    _Atomic int asleep;
    _Atomic int stop;
    llm_worker_fn fn;
    void *arg;
    pthread_mutex_t mu;
    pthread_cond_t wake;
    llm_worker *workers; /* n-1 个（下标 0..n-2，实际 tid = idx+1） */
    /* 线程亲和性（Linux）：每个线程固定到一个物理核，避免迁移与超线程争用 */
    int pinned;
    int main_cpu;
    pthread_t creator;
#if defined(__linux__)
    cpu_set_t orig_main_mask;
#endif
};

#if defined(__linux__)
/* 列出每个物理核的一个代表逻辑 CPU（读 thread_siblings_list 去重） */
static int llm_collect_cpus(int *cpus, int max)
{
    int cnt = 0;
    for (int cpu = 0; cpu < 1024 && cnt < max; ++cpu) {
        char path[96];
        snprintf(path, sizeof path,
                 "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        FILE *f = fopen(path, "r");
        if (f == NULL) {
            break; /* 没有该 CPU */
        }
        char line[64] = {0};
        if (fgets(line, sizeof line, f) == NULL) {
            fclose(f);
            continue;
        }
        fclose(f);
        const int rep = atoi(line);
        int dup = 0;
        for (int i = 0; i < cnt; ++i) {
            if (cpus[i] == rep) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            cpus[cnt++] = rep;
        }
    }
    return cnt;
}
static void llm_pin_current(int cpu)
{
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof set, &set);
}
#else
static int llm_collect_cpus(int *cpus, int max)
{
    (void)cpus;
    (void)max;
    return 0;
}
static void llm_pin_current(int cpu)
{
    (void)cpu;
}
#endif

static void *pool_worker_main(void *vp)
{
    llm_worker *w = (llm_worker *)vp;
    llm_pool *p = w->pool;
    if (w->cpu >= 0) {
        llm_pin_current(w->cpu);
    }
    /* 不能把 seen 初始化为当前 seq：若本线程晚于首次 llm_pool_run 才开跑，
     * 会错过第 1 次任务导致主线程永远等不到它。seq 从 0 起，seen 固定从 0 起。 */
    unsigned seen = 0u;
    for (;;) {
        unsigned cur = seen;
        int got = 0;
        for (int spin = 0; spin < LLM_POOL_SPIN; ++spin) {
            if (atomic_load_explicit(&p->stop, memory_order_acquire) != 0) {
                return NULL;
            }
            cur = atomic_load_explicit(&p->seq, memory_order_acquire);
            if (cur != seen) {
                got = 1;
                break;
            }
            llm_cpu_relax();
        }
        if (!got) {
            pthread_mutex_lock(&p->mu);
            atomic_fetch_add_explicit(&p->asleep, 1, memory_order_acq_rel);
            for (;;) {
                if (atomic_load_explicit(&p->stop, memory_order_acquire) != 0) {
                    atomic_fetch_sub_explicit(&p->asleep, 1, memory_order_acq_rel);
                    pthread_mutex_unlock(&p->mu);
                    return NULL;
                }
                cur = atomic_load_explicit(&p->seq, memory_order_acquire);
                if (cur != seen) {
                    break;
                }
                pthread_cond_wait(&p->wake, &p->mu);
            }
            atomic_fetch_sub_explicit(&p->asleep, 1, memory_order_acq_rel);
            pthread_mutex_unlock(&p->mu);
        }
        seen = cur;
        const llm_worker_fn fn = p->fn;
        void *arg = p->arg;
        fn(arg, w->tid, p->n);
        atomic_fetch_sub_explicit(&p->remaining, 1, memory_order_acq_rel);
    }
}

llm_pool *llm_pool_new(int nthreads)
{
    if (nthreads < 1) {
        nthreads = 1;
    }
    if (nthreads > 64) {
        nthreads = 64;
    }
    llm_pool *p = (llm_pool *)calloc(1, sizeof *p);
    if (p == NULL) {
        return NULL;
    }
    p->n = nthreads;
    atomic_init(&p->seq, 0u);
    atomic_init(&p->remaining, 0);
    atomic_init(&p->asleep, 0);
    atomic_init(&p->stop, 0);
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->wake, NULL);

    /* 亲和性：物理核数 >= 线程数时，主线程与 worker 各占一个物理核 */
    int cpus[64];
    int ncpu = llm_collect_cpus(cpus, 64);
    int pinned = 0;
    int main_cpu = -1;
    if (ncpu >= nthreads && nthreads >= 1 && getenv("BNN_NO_AFFINITY") == NULL) {
        p->creator = pthread_self();
#if defined(__linux__)
        if (sched_getaffinity(0, sizeof p->orig_main_mask, &p->orig_main_mask) == 0) {
            pinned = 1;
            main_cpu = cpus[0];
            llm_pin_current(main_cpu);
        }
#else
        (void)main_cpu;
#endif
    }
    p->pinned = pinned;
    p->main_cpu = main_cpu;
    if (nthreads > 1) {
        p->workers = (llm_worker *)calloc((size_t)(nthreads - 1), sizeof *p->workers);
        if (p->workers == NULL) {
            pthread_mutex_destroy(&p->mu);
            pthread_cond_destroy(&p->wake);
            free(p);
            return NULL;
        }
        int created = 0;
        for (int i = 0; i < nthreads - 1; ++i) {
            p->workers[i].pool = p;
            p->workers[i].tid = i + 1;
            p->workers[i].cpu = pinned ? cpus[i + 1] : -1;
            if (pthread_create(&p->workers[i].thread, NULL, pool_worker_main, &p->workers[i]) !=
                0) {
                break;
            }
            created++;
        }
        if (created != nthreads - 1) {
            /* 退化到已创建的线程数（至少主线程） */
            pthread_mutex_lock(&p->mu);
            atomic_store_explicit(&p->stop, 1, memory_order_release);
            pthread_cond_broadcast(&p->wake);
            pthread_mutex_unlock(&p->mu);
            for (int i = 0; i < created; ++i) {
                pthread_join(p->workers[i].thread, NULL);
            }
            free(p->workers);
            p->workers = NULL;
            p->n = 1;
            atomic_store_explicit(&p->stop, 0, memory_order_release);
        }
    }
    return p;
}

void llm_pool_free(llm_pool *p)
{
    if (p == NULL) {
        return;
    }
    if (p->workers != NULL) {
        pthread_mutex_lock(&p->mu);
        atomic_store_explicit(&p->stop, 1, memory_order_release);
        pthread_cond_broadcast(&p->wake);
        pthread_mutex_unlock(&p->mu);
        for (int i = 0; i < p->n - 1; ++i) {
            pthread_join(p->workers[i].thread, NULL);
        }
        free(p->workers);
    }
#if defined(__linux__)
    if (p->pinned && pthread_equal(p->creator, pthread_self())) {
        (void)sched_setaffinity(0, sizeof p->orig_main_mask, &p->orig_main_mask);
    }
#endif
    pthread_mutex_destroy(&p->mu);
    pthread_cond_destroy(&p->wake);
    free(p);
}

int llm_pool_threads(const llm_pool *p)
{
    return p != NULL ? p->n : 1;
}

void llm_pool_run(llm_pool *p, llm_worker_fn fn, void *arg)
{
    if (p == NULL || p->n <= 1) {
        fn(arg, 0, 1);
        return;
    }
    p->fn = fn;
    p->arg = arg;
    atomic_store_explicit(&p->remaining, p->n - 1, memory_order_release);
    atomic_fetch_add_explicit(&p->seq, 1u, memory_order_release);
    /* 唤醒可能处于 condvar 睡眠的 worker。
     * 不能只看 asleep==0 就跳过：worker「store asleep→load seq」与主线程
     * 「store seq→load asleep」构成 SB 重排，会丢失唤醒。拿锁顺序化两边的检查，
     * 无等待者时开销仅一次未竞争 mutex 锁（约 20–40 ns）。 */
    pthread_mutex_lock(&p->mu);
    pthread_cond_broadcast(&p->wake);
    pthread_mutex_unlock(&p->mu);

    fn(arg, 0, p->n);

    while (atomic_load_explicit(&p->remaining, memory_order_acquire) != 0) {
        llm_cpu_relax();
    }
}

/* ---------------------------------------------------------------- */
/* ISA 探测                                                          */
/* ---------------------------------------------------------------- */

int llm_has_avx2(void)
{
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    static int cached = -1;
    if (cached < 0) {
        cached = __builtin_cpu_supports("avx2") ? 1 : 0;
    }
    return cached;
#else
    return 0;
#endif
}

/* ---------------------------------------------------------------- */
/* 三值 qlinear                                                      */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *P;
    const int8_t *xq;
    int32_t sum_x;
    int in;
    int R;
    float mult;
    float *y;
} qlin_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static inline int32_t hsum_epi32_avx2(__m256i v)
{
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2")))
static void qlin_rows_avx2(const uint8_t *P, int in, int R, int r0, int r1, const int8_t *xq,
                           int32_t sum_x, float mult, float *y)
{
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const int nvec = in & ~31;

    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = P + (size_t)r * (size_t)in;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();
        int c = 0;
        /* 以 32 次迭代（1024 列）为一块：块内用 s16 累加 maddubs 结果
         * （|值| ≤ 32×512 = 16384，不溢出 int16），块末再 madd 成 s32。
         * 每 32 字节省去 4 条 madd_epi16 + 4 条 add_epi32 → 每块省 ~1/3 指令。 */
        while (c < nvec) {
            const int blk_end = (c + 1024 < nvec) ? (c + 1024) : nvec;
            __m256i a0 = _mm256_setzero_si256();
            __m256i a1 = _mm256_setzero_si256();
            __m256i a2 = _mm256_setzero_si256();
            __m256i a3 = _mm256_setzero_si256();
            for (; c < blk_end; c += 32) {
                if (c + 512 < in) {
                    _mm_prefetch((const char *)(const void *)(row + c + 512), _MM_HINT_T0);
                }
                const __m256i vw = _mm256_loadu_si256((const __m256i *)(const void *)(row + c));
                const __m256i vx = _mm256_loadu_si256((const __m256i *)(const void *)(xq + c));
                const __m256i p0 = _mm256_and_si256(vw, mask3);
                const __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(vw, 2), mask3);
                const __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask3);
                const __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(vw, 6), mask3);
                a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(p0, vx));
                a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(p1, vx));
                a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(p2, vx));
                a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(p3, vx));
            }
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0, ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1, ones16));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(a2, ones16));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(a3, ones16));
        }
        int32_t s0 = hsum_epi32_avx2(acc0);
        int32_t s1 = hsum_epi32_avx2(acc1);
        int32_t s2 = hsum_epi32_avx2(acc2);
        int32_t s3 = hsum_epi32_avx2(acc3);
        for (int c2 = nvec; c2 < in; ++c2) {
            const unsigned b = row[c2];
            const int xv = (int)xq[c2];
            s0 += (int)(b & 3u) * xv;
            s1 += (int)((b >> 2) & 3u) * xv;
            s2 += (int)((b >> 4) & 3u) * xv;
            s3 += (int)((b >> 6) & 3u) * xv;
        }
        y[r] = (float)(s0 - sum_x) * mult;
        y[r + R] = (float)(s1 - sum_x) * mult;
        y[r + 2 * R] = (float)(s2 - sum_x) * mult;
        y[r + 3 * R] = (float)(s3 - sum_x) * mult;
    }
}

#endif /* LLM_X86 */

static void qlin_rows_scalar(const uint8_t *P, int in, int R, int r0, int r1,
                             const int8_t *xq, int32_t sum_x, float mult, float *y)
{
    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = P + (size_t)r * (size_t)in;
        int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int c = 0; c < in; ++c) {
            const unsigned b = row[c];
            const int xv = (int)xq[c];
            s0 += (int)(b & 3u) * xv;
            s1 += (int)((b >> 2) & 3u) * xv;
            s2 += (int)((b >> 4) & 3u) * xv;
            s3 += (int)((b >> 6) & 3u) * xv;
        }
        y[r] = (float)(s0 - sum_x) * mult;
        y[r + R] = (float)(s1 - sum_x) * mult;
        y[r + 2 * R] = (float)(s2 - sum_x) * mult;
        y[r + 3 * R] = (float)(s3 - sum_x) * mult;
    }
}

static void qlin_worker(void *vp, int tid, int nt)
{
    qlin_arg *a = (qlin_arg *)vp;
    const int r0 = (int)(((int64_t)a->R * tid) / nt);
    const int r1 = (int)(((int64_t)a->R * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2()) {
        qlin_rows_avx2(a->P, a->in, a->R, r0, r1, a->xq, a->sum_x, a->mult, a->y);
        return;
    }
#endif
    qlin_rows_scalar(a->P, a->in, a->R, r0, r1, a->xq, a->sum_x, a->mult, a->y);
}

void llm_qlinear(llm_pool *pool, const uint8_t *packed, float weight_scale, const float *x,
                 float *y, int out, int in, int8_t *xq_buf)
{
    if (out <= 0 || in <= 0 || (out & 3) != 0) {
        return;
    }
    /* 1) per-token 对称 int8 量化：s = 127 / max(|x|)（下限 1e-5） */
    float amax = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float a = fabsf(x[i]);
        if (a > amax) {
            amax = a;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float s = 127.0f / amax;
    int32_t sum_x = 0;
    for (int i = 0; i < in; ++i) {
        long q = lrintf(x[i] * s); /* round-half-even，与 torch.round 对齐 */
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        xq_buf[i] = (int8_t)q;
        sum_x += (int32_t)q;
    }

    const int R = out / 4;
    qlin_arg a = {packed, xq_buf, sum_x, in, R, weight_scale / s, y};
    const int64_t bytes = (int64_t)R * (int64_t)in;
    if (pool != NULL && llm_pool_threads(pool) > 1 && bytes >= (256 << 10)) {
        llm_pool_run(pool, qlin_worker, &a);
    } else {
        qlin_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* 合并调用：多个共享输入的线性层一次栅栏（q/k/v、gate/up）             */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *P[LLM_QLIN_MAX_ITEMS];
    float *y[LLM_QLIN_MAX_ITEMS];
    float mult[LLM_QLIN_MAX_ITEMS];
    int R[LLM_QLIN_MAX_ITEMS];
    int n_items;
    int in;
    int total_R;
    const int8_t *xq;
    int32_t sum_x;
} qlin_multi_arg;

static void qlin_multi_worker(void *vp, int tid, int nt)
{
    const qlin_multi_arg *a = (const qlin_multi_arg *)vp;
    const int r0 = (int)(((int64_t)a->total_R * tid) / nt);
    const int r1 = (int)(((int64_t)a->total_R * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
    int off = 0;
    for (int i = 0; i < a->n_items; ++i) {
        const int Ri = a->R[i];
        const int lo = r0 > off ? r0 : off;
        const int hi = r1 < off + Ri ? r1 : off + Ri;
        if (hi > lo) {
            const int lr0 = lo - off;
            const int lr1 = hi - off;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
            if (llm_has_avx2()) {
                qlin_rows_avx2(a->P[i], a->in, Ri, lr0, lr1, a->xq, a->sum_x, a->mult[i],
                               a->y[i]);
            } else
#endif
            {
                qlin_rows_scalar(a->P[i], a->in, Ri, lr0, lr1, a->xq, a->sum_x, a->mult[i],
                                 a->y[i]);
            }
        }
        off += Ri;
    }
}

void llm_qlinear_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items, const float *x,
                       int in, int8_t *xq_buf)
{
    if (n_items <= 0 || n_items > LLM_QLIN_MAX_ITEMS || in <= 0) {
        return;
    }
    qlin_multi_arg a;
    memset(&a, 0, sizeof a);
    a.n_items = n_items;
    a.in = in;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].out <= 0 || (items[i].out & 3) != 0 || items[i].packed == NULL ||
            items[i].y == NULL) {
            return;
        }
        a.R[i] = items[i].out / 4;
        a.total_R += a.R[i];
    }

    /* 输入 per-token 对称 int8 量化只做一次（与 llm_qlinear 完全同式） */
    float amax = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float v = fabsf(x[i]);
        if (v > amax) {
            amax = v;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float s = 127.0f / amax;
    int32_t sum_x = 0;
    for (int i = 0; i < in; ++i) {
        long q = lrintf(x[i] * s);
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        xq_buf[i] = (int8_t)q;
        sum_x += (int32_t)q;
    }
    a.xq = xq_buf;
    a.sum_x = sum_x;
    for (int i = 0; i < n_items; ++i) {
        a.P[i] = items[i].packed;
        a.y[i] = items[i].y;
        a.mult[i] = items[i].weight_scale / s;
    }

    const int64_t bytes = (int64_t)a.total_R * (int64_t)in;
    if (pool != NULL && llm_pool_threads(pool) > 1 && bytes >= (256 << 10)) {
        llm_pool_run(pool, qlin_multi_worker, &a);
    } else {
        qlin_multi_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* tied lm_head：BF16 embedding 行与激活的点积                        */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *embed;
    const float *x;
    float *logits;
    int vocab;
    int hidden;
} lm_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static float bf16_dot_avx2(const float *x, const uint8_t *row, int n)
{
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i b = _mm256_loadu_si256((const __m256i *)(const void *)(row + 2 * i));
        const __m256i lo16 = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(b));
        const __m256i hi16 = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(b, 1));
        const __m256 flo = _mm256_castsi256_ps(_mm256_slli_epi32(lo16, 16));
        const __m256 fhi = _mm256_castsi256_ps(_mm256_slli_epi32(hi16, 16));
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(flo, _mm256_loadu_ps(x + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(fhi, _mm256_loadu_ps(x + i + 8)));
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_hadd_ps(lo, lo);
    lo = _mm_hadd_ps(lo, lo);
    float s = _mm_cvtss_f32(lo);
    for (; i < n; ++i) {
        s += x[i] * llm_bf16_at(row, (size_t)i);
    }
    return s;
}

#endif /* LLM_X86 */

static float bf16_dot_scalar(const float *x, const uint8_t *row, int n)
{
    float s = 0.0f;
    for (int i = 0; i < n; ++i) {
        s += x[i] * llm_bf16_at(row, (size_t)i);
    }
    return s;
}

static void lm_worker(void *vp, int tid, int nt)
{
    lm_arg *a = (lm_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
    const size_t row_bytes = (size_t)a->hidden * 2u;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->embed + (size_t)v * row_bytes;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            a->logits[v] = bf16_dot_avx2(a->x, row, a->hidden);
            continue;
        }
#endif
        a->logits[v] = bf16_dot_scalar(a->x, row, a->hidden);
    }
}

void llm_lm_head(llm_pool *pool, const uint8_t *embed_bf16, const float *x, float *logits,
                 int vocab, int hidden)
{
    lm_arg a = {embed_bf16, x, logits, vocab, hidden};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lm_worker, &a);
    } else {
        lm_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* int8 lm_head：逐行对称量化 + AVX2 点积                              */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *embed;
    int8_t *wq;
    float *scale;
    int vocab;
    int hidden;
} lmq_arg;

static void lmq_worker(void *vp, int tid, int nt)
{
    lmq_arg *a = (lmq_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
    const int hidden = a->hidden;
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->embed + (size_t)v * (size_t)hidden * 2u;
        float amax = 0.0f;
        for (int i = 0; i < hidden; ++i) {
            const float f = llm_bf16_at(row, (size_t)i);
            const float af = fabsf(f);
            if (af > amax) {
                amax = af;
            }
        }
        const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        int8_t *dst = a->wq + (size_t)v * (size_t)hidden;
        for (int i = 0; i < hidden; ++i) {
            long q = lrintf(llm_bf16_at(row, (size_t)i) * inv);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            dst[i] = (int8_t)q;
        }
        a->scale[v] = sc;
    }
}

void llm_lm_head_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                          int8_t *wq, float *wscale)
{
    lmq_arg a = {embed_bf16, wq, wscale, vocab, hidden};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lmq_worker, &a);
    } else {
        lmq_worker(&a, 0, 1);
    }
}

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static int32_t dot_s8_avx2(const int8_t *w, const int8_t *x, int n)
{
    const __m256i ones16 = _mm256_set1_epi16(1);
    __m256i acc = _mm256_setzero_si256();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i vw = _mm256_loadu_si256((const __m256i *)(const void *)(w + i));
        const __m256i vx = _mm256_loadu_si256((const __m256i *)(const void *)(x + i));
        /* w*x = |w| * (x * sign(w))；|w|≤127、x∈[-127,127] ⇒ 对和 ≤ 32258，不溢出 int16 */
        const __m256i ax = _mm256_sign_epi8(vx, vw);
        const __m256i aw = _mm256_abs_epi8(vw);
        acc = _mm256_add_epi32(
            acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, ax), ones16));
    }
    int32_t s = hsum_epi32_avx2(acc);
    for (; i < n; ++i) {
        s += (int32_t)w[i] * (int32_t)x[i];
    }
    return s;
}

#endif /* LLM_X86 */

static int32_t dot_s8_scalar(const int8_t *w, const int8_t *x, int n)
{
    int32_t s = 0;
    for (int i = 0; i < n; ++i) {
        s += (int32_t)w[i] * (int32_t)x[i];
    }
    return s;
}

typedef struct {
    const int8_t *wq;
    const float *wscale;
    const int8_t *qx;
    float *logits;
    int vocab;
    int hidden;
    float inv_sh;
} lm8_arg;

static void lm8_worker(void *vp, int tid, int nt)
{
    lm8_arg *a = (lm8_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int v = v0; v < v1; ++v) {
        const int8_t *row = a->wq + (size_t)v * (size_t)a->hidden;
        int32_t dot;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            dot = dot_s8_avx2(row, a->qx, a->hidden);
        } else {
            dot = dot_s8_scalar(row, a->qx, a->hidden);
        }
#else
        dot = dot_s8_scalar(row, a->qx, a->hidden);
#endif
        a->logits[v] = (float)dot * (a->wscale[v] * a->inv_sh);
    }
}

void llm_lm_head_q8(llm_pool *pool, const int8_t *wq, const float *wscale, const float *x,
                    float *logits, int vocab, int hidden, int8_t *qx_buf)
{
    float amax = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float sh = 127.0f / amax;
    for (int i = 0; i < hidden; ++i) {
        long q = lrintf(x[i] * sh);
        if (q > 127) {
            q = 127;
        } else if (q < -127) {
            q = -127;
        }
        qx_buf[i] = (int8_t)q;
    }
    lm8_arg a = {wq, wscale, qx_buf, logits, vocab, hidden, 1.0f / sh};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lm8_worker, &a);
    } else {
        lm8_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* 批量三值线性：2 个 token 共享一次权重读取（AVX2 / 标量）             */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *P;
    const int8_t *xq;
    const float *mult;
    const int32_t *sumx;
    int in;
    int out;
    int R;
    int B;
    float *y;
} qlin_batch_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static void qlin_batch_rows_avx2(const qlin_batch_arg *a, int r0, int r1)
{
    const uint8_t *P = a->P;
    const int in = a->in;
    const int out = a->out;
    const int R = a->R;
    const int B = a->B;
    const int nvec = in & ~31;
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);

    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = P + (size_t)r * (size_t)in;
        int b = 0;
        for (; b + 1 < B; b += 2) {
            const int8_t *xa = a->xq + (size_t)b * (size_t)in;
            const int8_t *xb = a->xq + (size_t)(b + 1) * (size_t)in;
            /* 8 个 int16 累加器（4 平面 ×2 token）+ 栈上 int32 累加器；
             * 每 32 块（1024 列）把 int16 折算进 int32，每块省 ~1/3 指令。 */
            __m256i acc[8];
            for (int k = 0; k < 8; ++k) {
                acc[k] = _mm256_setzero_si256();
            }
            int c = 0;
            while (c < nvec) {
                const int blk_end = (c + 1024 < nvec) ? (c + 1024) : nvec;
                __m256i a00 = _mm256_setzero_si256(), a10 = a00, a20 = a00, a30 = a00;
                __m256i a01 = a00, a11 = a00, a21 = a00, a31 = a00;
                for (; c < blk_end; c += 32) {
                    if (c + 512 < in) {
                        _mm_prefetch((const char *)(const void *)(row + c + 512), _MM_HINT_T0);
                    }
                    const __m256i vw =
                        _mm256_loadu_si256((const __m256i *)(const void *)(row + c));
                    const __m256i vxa =
                        _mm256_loadu_si256((const __m256i *)(const void *)(xa + c));
                    const __m256i vxb =
                        _mm256_loadu_si256((const __m256i *)(const void *)(xb + c));
                    __m256i p;
                    p = _mm256_and_si256(vw, mask3);
                    a00 = _mm256_add_epi16(a00, _mm256_maddubs_epi16(p, vxa));
                    a01 = _mm256_add_epi16(a01, _mm256_maddubs_epi16(p, vxb));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 2), mask3);
                    a10 = _mm256_add_epi16(a10, _mm256_maddubs_epi16(p, vxa));
                    a11 = _mm256_add_epi16(a11, _mm256_maddubs_epi16(p, vxb));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask3);
                    a20 = _mm256_add_epi16(a20, _mm256_maddubs_epi16(p, vxa));
                    a21 = _mm256_add_epi16(a21, _mm256_maddubs_epi16(p, vxb));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 6), mask3);
                    a30 = _mm256_add_epi16(a30, _mm256_maddubs_epi16(p, vxa));
                    a31 = _mm256_add_epi16(a31, _mm256_maddubs_epi16(p, vxb));
                }
                acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(a00, ones16));
                acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(a01, ones16));
                acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(a10, ones16));
                acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(a11, ones16));
                acc[4] = _mm256_add_epi32(acc[4], _mm256_madd_epi16(a20, ones16));
                acc[5] = _mm256_add_epi32(acc[5], _mm256_madd_epi16(a21, ones16));
                acc[6] = _mm256_add_epi32(acc[6], _mm256_madd_epi16(a30, ones16));
                acc[7] = _mm256_add_epi32(acc[7], _mm256_madd_epi16(a31, ones16));
            }
            int32_t sa0 = hsum_epi32_avx2(acc[0]), sa1 = hsum_epi32_avx2(acc[2]);
            int32_t sa2 = hsum_epi32_avx2(acc[4]), sa3 = hsum_epi32_avx2(acc[6]);
            int32_t sb0 = hsum_epi32_avx2(acc[1]), sb1 = hsum_epi32_avx2(acc[3]);
            int32_t sb2 = hsum_epi32_avx2(acc[5]), sb3 = hsum_epi32_avx2(acc[7]);
            for (int c2 = nvec; c2 < in; ++c2) {
                const unsigned v = row[c2];
                const int av = (int)xa[c2];
                const int bv = (int)xb[c2];
                const int c0 = (int)(v & 3u), c1 = (int)((v >> 2) & 3u);
                const int c2v = (int)((v >> 4) & 3u), c3 = (int)((v >> 6) & 3u);
                sa0 += c0 * av;
                sa1 += c1 * av;
                sa2 += c2v * av;
                sa3 += c3 * av;
                sb0 += c0 * bv;
                sb1 += c1 * bv;
                sb2 += c2v * bv;
                sb3 += c3 * bv;
            }
            const int32_t sx_a = a->sumx[b];
            const int32_t sx_b = a->sumx[b + 1];
            const float ma = a->mult[b];
            const float mb = a->mult[b + 1];
            float *ya = a->y + (size_t)b * (size_t)out;
            float *yb = a->y + (size_t)(b + 1) * (size_t)out;
            ya[r] = (float)(sa0 - sx_a) * ma;
            ya[r + R] = (float)(sa1 - sx_a) * ma;
            ya[r + 2 * R] = (float)(sa2 - sx_a) * ma;
            ya[r + 3 * R] = (float)(sa3 - sx_a) * ma;
            yb[r] = (float)(sb0 - sx_b) * mb;
            yb[r + R] = (float)(sb1 - sx_b) * mb;
            yb[r + 2 * R] = (float)(sb2 - sx_b) * mb;
            yb[r + 3 * R] = (float)(sb3 - sx_b) * mb;
        }
        if (b < B) {
            const int8_t *xa = a->xq + (size_t)b * (size_t)in;
            __m256i a00 = _mm256_setzero_si256(), a10 = a00, a20 = a00, a30 = a00;
            __m256i acc[4];
            for (int k = 0; k < 4; ++k) {
                acc[k] = _mm256_setzero_si256();
            }
            int c = 0;
            while (c < nvec) {
                const int blk_end = (c + 1024 < nvec) ? (c + 1024) : nvec;
                a00 = _mm256_setzero_si256();
                a10 = a00;
                a20 = a00;
                a30 = a00;
                for (; c < blk_end; c += 32) {
                    const __m256i vw =
                        _mm256_loadu_si256((const __m256i *)(const void *)(row + c));
                    const __m256i vx =
                        _mm256_loadu_si256((const __m256i *)(const void *)(xa + c));
                    __m256i p;
                    p = _mm256_and_si256(vw, mask3);
                    a00 = _mm256_add_epi16(a00, _mm256_maddubs_epi16(p, vx));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 2), mask3);
                    a10 = _mm256_add_epi16(a10, _mm256_maddubs_epi16(p, vx));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask3);
                    a20 = _mm256_add_epi16(a20, _mm256_maddubs_epi16(p, vx));
                    p = _mm256_and_si256(_mm256_srli_epi16(vw, 6), mask3);
                    a30 = _mm256_add_epi16(a30, _mm256_maddubs_epi16(p, vx));
                }
                acc[0] = _mm256_add_epi32(acc[0], _mm256_madd_epi16(a00, ones16));
                acc[1] = _mm256_add_epi32(acc[1], _mm256_madd_epi16(a10, ones16));
                acc[2] = _mm256_add_epi32(acc[2], _mm256_madd_epi16(a20, ones16));
                acc[3] = _mm256_add_epi32(acc[3], _mm256_madd_epi16(a30, ones16));
            }
            int32_t s0 = hsum_epi32_avx2(acc[0]), s1 = hsum_epi32_avx2(acc[1]);
            int32_t s2 = hsum_epi32_avx2(acc[2]), s3 = hsum_epi32_avx2(acc[3]);
            for (int c2 = nvec; c2 < in; ++c2) {
                const unsigned v = row[c2];
                const int xv = (int)xa[c2];
                s0 += (int)(v & 3u) * xv;
                s1 += (int)((v >> 2) & 3u) * xv;
                s2 += (int)((v >> 4) & 3u) * xv;
                s3 += (int)((v >> 6) & 3u) * xv;
            }
            const int32_t sx = a->sumx[b];
            const float m = a->mult[b];
            float *ya = a->y + (size_t)b * (size_t)out;
            ya[r] = (float)(s0 - sx) * m;
            ya[r + R] = (float)(s1 - sx) * m;
            ya[r + 2 * R] = (float)(s2 - sx) * m;
            ya[r + 3 * R] = (float)(s3 - sx) * m;
        }
    }
}

#endif /* LLM_X86 */

static void qlin_batch_rows_scalar(const qlin_batch_arg *a, int r0, int r1)
{
    const uint8_t *P = a->P;
    const int in = a->in;
    const int out = a->out;
    const int R = a->R;
    const int B = a->B;
    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = P + (size_t)r * (size_t)in;
        for (int b = 0; b < B; ++b) {
            const int8_t *x = a->xq + (size_t)b * (size_t)in;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int c = 0; c < in; ++c) {
                const unsigned v = row[c];
                const int xv = (int)x[c];
                s0 += (int)(v & 3u) * xv;
                s1 += (int)((v >> 2) & 3u) * xv;
                s2 += (int)((v >> 4) & 3u) * xv;
                s3 += (int)((v >> 6) & 3u) * xv;
            }
            const int32_t sx = a->sumx[b];
            const float m = a->mult[b];
            float *ya = a->y + (size_t)b * (size_t)out;
            ya[r] = (float)(s0 - sx) * m;
            ya[r + R] = (float)(s1 - sx) * m;
            ya[r + 2 * R] = (float)(s2 - sx) * m;
            ya[r + 3 * R] = (float)(s3 - sx) * m;
        }
    }
}

static void qlin_batch_worker(void *vp, int tid, int nt)
{
    const qlin_batch_arg *a = (const qlin_batch_arg *)vp;
    const int r0 = (int)(((int64_t)a->R * tid) / nt);
    const int r1 = (int)(((int64_t)a->R * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2()) {
        qlin_batch_rows_avx2(a, r0, r1);
        return;
    }
#endif
    qlin_batch_rows_scalar(a, r0, r1);
}

void llm_qlinear_batch(llm_pool *pool, const uint8_t *packed, float weight_scale,
                       const float *x_batch, float *y_batch, int B, int out, int in,
                       int8_t *xq_buf, float *mult_buf, int32_t *sum_buf)
{
    if (B <= 0 || out <= 0 || in <= 0 || (out & 3) != 0) {
        return;
    }
    if (B == 1) {
        llm_qlinear(pool, packed, weight_scale, x_batch, y_batch, out, in, xq_buf);
        return;
    }
    for (int b = 0; b < B; ++b) {
        const float *x = x_batch + (size_t)b * (size_t)in;
        float amax = 0.0f;
        for (int i = 0; i < in; ++i) {
            const float af = fabsf(x[i]);
            if (af > amax) {
                amax = af;
            }
        }
        if (amax < 1e-5f) {
            amax = 1e-5f;
        }
        const float s = 127.0f / amax;
        int32_t sx = 0;
        int8_t *xq = xq_buf + (size_t)b * (size_t)in;
        for (int i = 0; i < in; ++i) {
            long q = lrintf(x[i] * s);
            if (q > 127) {
                q = 127;
            } else if (q < -128) {
                q = -128;
            }
            xq[i] = (int8_t)q;
            sx += (int32_t)q;
        }
        sum_buf[b] = sx;
        mult_buf[b] = weight_scale / s;
    }
    qlin_batch_arg a = {packed, xq_buf, mult_buf, sum_buf, in, out, out / 4, B, y_batch};
    const int64_t bytes = (int64_t)(out / 4) * (int64_t)in;
    if (pool != NULL && llm_pool_threads(pool) > 1 &&
        (bytes >= (1 << 20) || B >= 4)) {
        llm_pool_run(pool, qlin_batch_worker, &a);
    } else {
        qlin_batch_worker(&a, 0, 1);
    }
}

/* ---------------------------------------------------------------- */
/* 批量合并调用（prefill 的 q/k/v、gate/up 一次栅栏 + 一次量化）        */
/* ---------------------------------------------------------------- */

typedef struct {
    const uint8_t *P[LLM_QLIN_MAX_ITEMS];
    float *y[LLM_QLIN_MAX_ITEMS];
    const float *mult[LLM_QLIN_MAX_ITEMS]; /* 每项 [B]：obj_scale[b] / s_b */
    int R[LLM_QLIN_MAX_ITEMS];
    int out[LLM_QLIN_MAX_ITEMS];
    int n_items;
    int in;
    int B;
    int total_R;
    const int8_t *xq;
    const int32_t *sumx;
} qlin_batch_multi_arg;

static void qlin_batch_multi_worker(void *vp, int tid, int nt)
{
    const qlin_batch_multi_arg *a = (const qlin_batch_multi_arg *)vp;
    const int r0 = (int)(((int64_t)a->total_R * tid) / nt);
    const int r1 = (int)(((int64_t)a->total_R * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
    int off = 0;
    for (int i = 0; i < a->n_items; ++i) {
        const int Ri = a->R[i];
        const int lo = r0 > off ? r0 : off;
        const int hi = r1 < off + Ri ? r1 : off + Ri;
        if (hi > lo) {
            const qlin_batch_arg sub = {a->P[i],      a->xq,    a->mult[i], a->sumx,
                                        a->in,        a->out[i], Ri,         a->B,
                                        a->y[i]};
            const int lr0 = lo - off;
            const int lr1 = hi - off;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
            if (llm_has_avx2()) {
                qlin_batch_rows_avx2(&sub, lr0, lr1);
            } else
#endif
            {
                qlin_batch_rows_scalar(&sub, lr0, lr1);
            }
        }
        off += Ri;
    }
}

void llm_qlinear_batch_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items,
                             const float *x_batch, int B, int in, int8_t *xq_buf,
                             float *mult_buf, int32_t *sum_buf)
{
    if (B <= 0 || n_items <= 0 || n_items > LLM_QLIN_MAX_ITEMS || in <= 0) {
        return;
    }
    qlin_batch_multi_arg a;
    memset(&a, 0, sizeof a);
    a.n_items = n_items;
    a.in = in;
    a.B = B;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].out <= 0 || (items[i].out & 3) != 0 || items[i].packed == NULL ||
            items[i].y == NULL) {
            return;
        }
        a.R[i] = items[i].out / 4;
        a.out[i] = items[i].out;
        a.P[i] = items[i].packed;
        a.y[i] = items[i].y;
        a.total_R += a.R[i];
    }
    if (B == 1) {
        llm_qlinear_multi(pool, items, n_items, x_batch, in, xq_buf);
        return;
    }
    /* mult_buf[B] 暂存 1/s_b，sum_buf[B] 存 Σxq；再展开成每项 [B] 的 weight_scale/s_b */
    float *mult_all = (float *)malloc((size_t)n_items * (size_t)B * sizeof(float));
    if (mult_all == NULL) {
        return;
    }
    for (int b = 0; b < B; ++b) {
        const float *x = x_batch + (size_t)b * (size_t)in;
        float amax = 0.0f;
        for (int i = 0; i < in; ++i) {
            const float af = fabsf(x[i]);
            if (af > amax) {
                amax = af;
            }
        }
        if (amax < 1e-5f) {
            amax = 1e-5f;
        }
        const float s = 127.0f / amax;
        int32_t sx = 0;
        int8_t *xq = xq_buf + (size_t)b * (size_t)in;
        for (int i = 0; i < in; ++i) {
            long q = lrintf(x[i] * s);
            if (q > 127) {
                q = 127;
            } else if (q < -128) {
                q = -128;
            }
            xq[i] = (int8_t)q;
            sx += (int32_t)q;
        }
        sum_buf[b] = sx;
        mult_buf[b] = s;
    }
    for (int i = 0; i < n_items; ++i) {
        for (int b = 0; b < B; ++b) {
            mult_all[(size_t)i * (size_t)B + (size_t)b] = items[i].weight_scale / mult_buf[b];
        }
        a.mult[i] = mult_all + (size_t)i * (size_t)B;
    }
    a.xq = xq_buf;
    a.sumx = sum_buf;

    const int64_t bytes = (int64_t)a.total_R * (int64_t)in;
    if (pool != NULL && llm_pool_threads(pool) > 1 && (bytes >= (1 << 20) || B >= 4)) {
        llm_pool_run(pool, qlin_batch_multi_worker, &a);
    } else {
        qlin_batch_multi_worker(&a, 0, 1);
    }
    free(mult_all);
}

/* ---------------------------------------------------------------- */
/* int4 lm_head：分组对称量化 + top-K BF16 重排                        */
/* ---------------------------------------------------------------- */
/* 量化：每 G 列（G 为 64 的倍数，整除 hidden）一组对称 int4（q∈[-7,7]，
 * 码=q+8∈[1,15]），每行 hidden/2 字节（低 nibble=偶列，高 nibble=奇列）。
 * 内核：x 量化后拆成奇偶两路 xe/xo，解包 nibble 为 u8 码直接
 * vpmaddubsw，按组汇总后减 8·Σxq、乘组 scale。粗排全词表后取 top-K，
 * 用原 BF16 embedding 行重算精确 logits 覆盖，保证 top-K 排名为精确值。 */

#define LLM_LM4_TOPK 128

typedef struct {
    const uint8_t *embed;
    uint8_t *w4;
    float *gscale;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
} lmq4_arg;

static void lmq4_worker(void *vp, int tid, int nt)
{
    lmq4_arg *a = (lmq4_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
    const int hidden = a->hidden;
    const int group = a->group;
    const int ng = a->ng;
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->embed + (size_t)v * (size_t)hidden * 2u;
        uint8_t *dst = a->w4 + (size_t)v * (size_t)a->rowbytes;
        memset(dst, 0, (size_t)a->rowbytes);
        float *sc = a->gscale + (size_t)v * (size_t)ng;
        for (int g = 0; g < ng; ++g) {
            const int c0 = g * group;
            const int c1 = c0 + group < hidden ? c0 + group : hidden;
            float amax = 0.0f;
            for (int c = c0; c < c1; ++c) {
                const float af = fabsf(llm_bf16_at(row, (size_t)c));
                if (af > amax) {
                    amax = af;
                }
            }
            const float ws = amax > 0.0f ? amax / 7.0f : 0.0f;
            const float inv = ws > 0.0f ? 1.0f / ws : 0.0f;
            sc[g] = ws;
            for (int c = c0; c < c1; ++c) {
                long q = lrintf(llm_bf16_at(row, (size_t)c) * inv);
                if (q > 7) {
                    q = 7;
                } else if (q < -7) {
                    q = -7;
                }
                const uint8_t code = (uint8_t)(q + 8);
                const size_t bi = (size_t)c >> 1;
                if ((c & 1) == 0) {
                    dst[bi] |= code;
                } else {
                    dst[bi] |= (uint8_t)(code << 4);
                }
            }
        }
    }
}

void llm_lm_head_q4_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w4, float *gscale)
{
    if (vocab <= 0 || hidden <= 0 || (hidden & 1) != 0 || group <= 0 || (group & 63) != 0) {
        return;
    }
    const int ng = (hidden + group - 1) / group;
    lmq4_arg a = {embed_bf16, w4, gscale, vocab, hidden, group, ng, hidden / 2};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lmq4_worker, &a);
    } else {
        lmq4_worker(&a, 0, 1);
    }
}

typedef struct {
    const uint8_t *w4;
    const float *gscale;
    const int8_t *xe;
    const int8_t *xo;
    const int8_t *xq;
    const int32_t *gsum;
    float *logits;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
    float inv_s;
} lm4_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static float lm4_row_avx2(const lm4_arg *a, const uint8_t *row, const float *sc)
{
    const int hidden = a->hidden;
    const int group = a->group;
    const int ng = a->ng;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const int c0 = g * group;
        const int c1 = c0 + group < hidden ? c0 + group : hidden;
        const int ncols = c1 - c0;
        const int nvec = ncols & ~63;
        const uint8_t *pw = row + (c0 >> 1);
        const int8_t *pe = a->xe + (c0 >> 1);
        const int8_t *po = a->xo + (c0 >> 1);
        __m256i acc = _mm256_setzero_si256();
        for (int v = 0; v < nvec; v += 64) {
            const int b = v >> 1;
            const __m256i vw = _mm256_loadu_si256((const __m256i *)(const void *)(pw + b));
            const __m256i lo = _mm256_and_si256(vw, mask0f);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask0f);
            const __m256i ve = _mm256_loadu_si256((const __m256i *)(const void *)(pe + b));
            const __m256i vo = _mm256_loadu_si256((const __m256i *)(const void *)(po + b));
            acc = _mm256_add_epi32(acc,
                                   _mm256_madd_epi16(_mm256_maddubs_epi16(lo, ve), ones16));
            acc = _mm256_add_epi32(acc,
                                   _mm256_madd_epi16(_mm256_maddubs_epi16(hi, vo), ones16));
        }
        int32_t d = hsum_epi32_avx2(acc);
        for (int c = nvec; c < ncols; ++c) {
            const int col = c0 + c;
            const uint8_t byte = row[col >> 1];
            const int code = (col & 1) ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
            d += code * (int32_t)a->xq[col];
        }
        d -= 8 * a->gsum[g];
        total += (float)d * sc[g];
    }
    return total;
}

#endif /* LLM_X86 */

static float lm4_row_scalar(const lm4_arg *a, const uint8_t *row, const float *sc)
{
    const int hidden = a->hidden;
    const int group = a->group;
    const int ng = a->ng;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const int c0 = g * group;
        const int c1 = c0 + group < hidden ? c0 + group : hidden;
        int32_t d = 0;
        for (int col = c0; col < c1; ++col) {
            const uint8_t byte = row[col >> 1];
            const int code = (col & 1) ? (int)(byte >> 4) : (int)(byte & 0x0Fu);
            d += (code - 8) * (int32_t)a->xq[col];
        }
        total += (float)d * sc[g];
    }
    return total;
}

static void lm4_worker(void *vp, int tid, int nt)
{
    lm4_arg *a = (lm4_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->w4 + (size_t)v * (size_t)a->rowbytes;
        const float *sc = a->gscale + (size_t)v * (size_t)a->ng;
        float s;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            s = lm4_row_avx2(a, row, sc);
        } else {
            s = lm4_row_scalar(a, row, sc);
        }
#else
        s = lm4_row_scalar(a, row, sc);
#endif
        a->logits[v] = s * a->inv_s;
    }
}

void llm_lm_head_q4(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w4,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf)
{
    if (vocab <= 0 || hidden <= 0 || (hidden & 1) != 0 || group <= 0 || (group & 63) != 0) {
        return;
    }
    const int ng = (hidden + group - 1) / group;
    /* 1) per-token 对称 int8 量化 + 奇偶拆分 xe/xo + 每组 Σxq */
    float amax = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float sh = 127.0f / amax;
    int8_t *xe = (int8_t *)malloc((size_t)(hidden / 2));
    int8_t *xo = (int8_t *)malloc((size_t)(hidden / 2));
    int32_t *gsum = (int32_t *)calloc((size_t)ng, sizeof(int32_t));
    if (xe == NULL || xo == NULL || gsum == NULL) {
        free(xe);
        free(xo);
        free(gsum);
        return;
    }
    for (int i = 0; i < hidden; i += 2) {
        long q0 = lrintf(x[i] * sh);
        if (q0 > 127) {
            q0 = 127;
        } else if (q0 < -127) {
            q0 = -127;
        }
        long q1 = lrintf(x[i + 1] * sh);
        if (q1 > 127) {
            q1 = 127;
        } else if (q1 < -127) {
            q1 = -127;
        }
        const int8_t a0 = (int8_t)q0;
        const int8_t a1 = (int8_t)q1;
        qx_buf[i] = a0;
        qx_buf[i + 1] = a1;
        xe[i >> 1] = a0;
        xo[i >> 1] = a1;
        const int g = i / group;
        gsum[g] += (int32_t)a0 + (int32_t)a1;
    }

    lm4_arg a = {w4,     gscale, xe,     xo,        qx_buf,  gsum, logits,
                 vocab,  hidden, group,  ng,        hidden / 2, 1.0f / sh};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lm4_worker, &a);
    } else {
        lm4_worker(&a, 0, 1);
    }

    /* 2) top-K 重排：用原 BF16 embedding 行重算精确 logits（含 argmax 保真） */
    if (embed_bf16 != NULL) {
        const int K = LLM_LM4_TOPK;
        int32_t hidx[LLM_LM4_TOPK];
        float hval[LLM_LM4_TOPK];
        int k = 0;
        for (int v = 0; v < vocab; ++v) {
            const float lv = logits[v];
            if (k < K) {
                /* 建小顶堆 */
                int pos = k++;
                hidx[pos] = v;
                hval[pos] = lv;
                while (pos > 0) {
                    const int par = (pos - 1) >> 1;
                    if (hval[par] <= hval[pos]) {
                        break;
                    }
                    const float tv = hval[par];
                    const int32_t ti = hidx[par];
                    hval[par] = hval[pos];
                    hidx[par] = hidx[pos];
                    hval[pos] = tv;
                    hidx[pos] = ti;
                    pos = par;
                }
            } else if (lv > hval[0]) {
                hidx[0] = v;
                hval[0] = lv;
                int pos = 0;
                for (;;) {
                    const int l = 2 * pos + 1;
                    if (l >= K) {
                        break;
                    }
                    int m = l;
                    if (l + 1 < K && hval[l + 1] < hval[l]) {
                        m = l + 1;
                    }
                    if (hval[pos] <= hval[m]) {
                        break;
                    }
                    const float tv = hval[pos];
                    const int32_t ti = hidx[pos];
                    hval[pos] = hval[m];
                    hidx[pos] = hidx[m];
                    hval[m] = tv;
                    hidx[m] = ti;
                    pos = m;
                }
            }
        }
        const size_t row_bytes = (size_t)hidden * 2u;
        for (int i = 0; i < k; ++i) {
            const int v = hidx[i];
            const uint8_t *row = embed_bf16 + (size_t)v * row_bytes;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
            if (llm_has_avx2()) {
                logits[v] = bf16_dot_avx2(x, row, hidden);
            } else
#endif
            {
                logits[v] = bf16_dot_scalar(x, row, hidden);
            }
        }
    }

    free(xe);
    free(xo);
    free(gsum);
}

/* ---------------------------------------------------------------- */
/* int2 lm_head：2-bit 分组 Lloyd-Max 非均匀 4 级 + top-K BF16 重排      */
/* ---------------------------------------------------------------- */
/* 每组 128/256 列按高斯 4 级 Lloyd-Max 量化：电平 ≈ ±0.44σ、±1.51σ（U 空间
 * 整数电平 {0,11,20,31}，中心 15.5，重构 w=(U−15.5)·scale，scale=1.51σ/15.5）。
 * 相比按 amax 的均匀 4 级，MSE 约降一半。字节 j 的低→高 2-bit 段依次是列
 * 4j..4j+3；x 量化后按列 mod 4 拆 4 路 xp[t][j]=xq[4j+t]，每 32 字节权重
 * （128 列）为一块：4 路 2-bit 平面用 pshufb 映射到 U 电平后 vpmaddubsw，
 * 组内减 15.5·Σxq 后乘 group scale。粗排全词表取 top-1024，用原 BF16
 * embedding 行并行重算精确 logits 覆盖（模型 hidden=2560 用 256 列/组）。 */

#define LLM_LM2_TOPK 1024

typedef struct {
    const uint8_t *embed;
    uint8_t *w2;
    float *gscale;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
} lmq2_arg;

static void lmq2_worker(void *vp, int tid, int nt)
{
    lmq2_arg *a = (lmq2_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
    const int hidden = a->hidden;
    const int group = a->group;
    const int ng = a->ng;
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->embed + (size_t)v * (size_t)hidden * 2u;
        uint8_t *dst = a->w2 + (size_t)v * (size_t)a->rowbytes;
        float *sc = a->gscale + (size_t)v * (size_t)ng;
        for (int g = 0; g < ng; ++g) {
            const int c0 = g * group;
            const int c1 = c0 + group < hidden ? c0 + group : hidden;
            float sumsq = 0.0f;
            for (int c = c0; c < c1; ++c) {
                const float w = llm_bf16_at(row, (size_t)c);
                sumsq += w * w;
            }
            const float var = sumsq / (float)(c1 - c0);
            const float sigma = sqrtf(var);
            /* 重构 (U−15.5)·scale，U∈{0,11,20,31}；外电平 15.5·scale = 1.51σ */
            const float ws = sigma > 0.0f ? (1.51f * sigma) / 15.5f : 0.0f;
            sc[g] = ws;
            const float thr = 0.975f * sigma;
            for (int c = c0; c < c1; c += 4) {
                uint8_t byte = 0;
                for (int k = 0; k < 4 && c + k < c1; ++k) {
                    const float w = llm_bf16_at(row, (size_t)(c + k));
                    int code;
                    if (w > thr) {
                        code = 3;
                    } else if (w < -thr) {
                        code = 0;
                    } else if (w >= 0.0f) {
                        code = 2;
                    } else {
                        code = 1;
                    }
                    byte |= (uint8_t)(code << (2 * k));
                }
                dst[((size_t)c) >> 2] = byte;
            }
        }
    }
}

void llm_lm_head_q2_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w2, float *gscale)
{
    if (vocab <= 0 || hidden <= 0 || group <= 0 || (group & 127) != 0 || (hidden % group) != 0) {
        return;
    }
    const int ng = hidden / group;
    lmq2_arg a = {embed_bf16, w2, gscale, vocab, hidden, group, ng, hidden / 4};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lmq2_worker, &a);
    } else {
        lmq2_worker(&a, 0, 1);
    }
}

typedef struct {
    const uint8_t *w2;
    const float *gscale;
    const int8_t *xp0;
    const int8_t *xp1;
    const int8_t *xp2;
    const int8_t *xp3;
    const int32_t *gsum;
    float *logits;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
    float inv_s;
} lm2_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static float lm2_row_avx2(const lm2_arg *a, const uint8_t *row, const float *sc)
{
    const int ng = a->ng;
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    /* U 电平 LUT：code 0..3 → {0,11,20,31}（约 -1.51,-0.44,+0.44,+1.51 σ，中心 15.5）。
     * U≤31 使 4 路 maddubs 结果之和 ≤ 4×2×31×128 = 31744 < 32767，可 int16 累加。 */
    const __m256i lut = _mm256_setr_epi8(0, 11, 20, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                                         0, 11, 20, 31, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    float total = 0.0f;
    const int cpg = a->group >> 7; /* 每组 128 列块数 */
    for (int g = 0; g < ng; ++g) {
        __m256i s16 = _mm256_setzero_si256();
        for (int j = 0; j < cpg; ++j) {
            const size_t bo = ((size_t)g * (size_t)cpg + (size_t)j) * 32u;
            const __m256i vw =
                _mm256_loadu_si256((const __m256i *)(const void *)(row + bo));
            __m256i vc = _mm256_and_si256(vw, mask3);
            const __m256i p0 = _mm256_shuffle_epi8(lut, vc);
            vc = _mm256_and_si256(_mm256_srli_epi16(vw, 2), mask3);
            const __m256i p1 = _mm256_shuffle_epi8(lut, vc);
            vc = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask3);
            const __m256i p2 = _mm256_shuffle_epi8(lut, vc);
            vc = _mm256_and_si256(_mm256_srli_epi16(vw, 6), mask3);
            const __m256i p3 = _mm256_shuffle_epi8(lut, vc);
            const __m256i x0 = _mm256_loadu_si256(
                (const __m256i *)(const void *)(a->xp0 + bo));
            const __m256i x1 = _mm256_loadu_si256(
                (const __m256i *)(const void *)(a->xp1 + bo));
            const __m256i x2 = _mm256_loadu_si256(
                (const __m256i *)(const void *)(a->xp2 + bo));
            const __m256i x3 = _mm256_loadu_si256(
                (const __m256i *)(const void *)(a->xp3 + bo));
            s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(p0, x0));
            s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(p1, x1));
            s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(p2, x2));
            s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(p3, x3));
        }
        const int32_t d = hsum_epi32_avx2(_mm256_madd_epi16(s16, ones16));
        total += ((float)d - 15.5f * (float)a->gsum[g]) * sc[g];
    }
    return total;
}

#endif /* LLM_X86 */

static float lm2_row_scalar(const lm2_arg *a, const uint8_t *row, const float *sc)
{
    const int ng = a->ng;
    const int hidden = a->hidden;
    const int group = a->group;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const int c0 = g * group;
        const int c1 = c0 + group < hidden ? c0 + group : hidden;
        int32_t d = 0;
        for (int c = c0; c < c1; ++c) {
            const uint8_t byte = row[c >> 2];
            const int code = (int)((byte >> (2 * (c & 3))) & 3u);
            static const int ulev[4] = {0, 11, 20, 31};
            const int j = c >> 2;
            int xv;
            switch (c & 3) {
            case 0: xv = a->xp0[j]; break;
            case 1: xv = a->xp1[j]; break;
            case 2: xv = a->xp2[j]; break;
            default: xv = a->xp3[j]; break;
            }
            d += ulev[code] * (int32_t)xv;
        }
        total += ((float)d - 15.5f * (float)a->gsum[g]) * sc[g];
    }
    return total;
}

static void lm2_worker(void *vp, int tid, int nt)
{
    lm2_arg *a = (lm2_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->w2 + (size_t)v * (size_t)a->rowbytes;
        const float *sc = a->gscale + (size_t)v * (size_t)a->ng;
        float s;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            s = lm2_row_avx2(a, row, sc);
        } else {
            s = lm2_row_scalar(a, row, sc);
        }
#else
        s = lm2_row_scalar(a, row, sc);
#endif
        a->logits[v] = s * a->inv_s;
    }
}

typedef struct {
    const uint8_t *embed;
    const float *x;
    float *logits;
    const int32_t *idx;
    int k;
    int hidden;
} lm_rerank_arg;

static void lm_rerank_worker(void *vp, int tid, int nt)
{
    lm_rerank_arg *a = (lm_rerank_arg *)vp;
    const int i0 = (int)(((int64_t)a->k * tid) / nt);
    const int i1 = (int)(((int64_t)a->k * (tid + 1)) / nt);
    const size_t row_bytes = (size_t)a->hidden * 2u;
    const int hidden = a->hidden;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int i = i0; i < i1; ++i) {
        const int v = a->idx[i];
        const uint8_t *row = a->embed + (size_t)v * row_bytes;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            a->logits[v] = bf16_dot_avx2(a->x, row, hidden);
        } else {
            a->logits[v] = bf16_dot_scalar(a->x, row, hidden);
        }
#else
        a->logits[v] = bf16_dot_scalar(a->x, row, hidden);
#endif
    }
}

void llm_lm_head_q2(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w2,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf)
{
    if (vocab <= 0 || hidden <= 0 || group <= 0 || (group & 127) != 0 || (hidden % group) != 0) {
        return;
    }
    const int ng = hidden / group;
    const int M = hidden / 4;
    float amax = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float sh = 127.0f / amax;
    int8_t *xp = (int8_t *)malloc((size_t)hidden);
    int32_t *gsum = (int32_t *)calloc((size_t)ng, sizeof(int32_t));
    if (xp == NULL || gsum == NULL) {
        free(xp);
        free(gsum);
        return;
    }
    for (int j = 0; j < M; ++j) {
        for (int t = 0; t < 4; ++t) {
            const int c = 4 * j + t;
            long q = lrintf(x[c] * sh);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            qx_buf[c] = (int8_t)q;
            xp[(size_t)t * (size_t)M + (size_t)j] = (int8_t)q;
            gsum[c / group] += (int32_t)q;
        }
    }

    lm2_arg a = {w2,    gscale, xp,     xp + M, xp + 2 * M, xp + 3 * M, gsum, logits,
                 vocab, hidden, group,  ng,     M,          1.0f / sh};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lm2_worker, &a);
    } else {
        lm2_worker(&a, 0, 1);
    }

    /* top-K 重排：原 BF16 embedding 行精确点积覆盖 */
    if (embed_bf16 != NULL) {
        const int K = LLM_LM2_TOPK;
        int32_t hidx[LLM_LM2_TOPK];
        float hval[LLM_LM2_TOPK];
        int k = 0;
        for (int v = 0; v < vocab; ++v) {
            const float lv = logits[v];
            if (k < K) {
                int pos = k++;
                hidx[pos] = v;
                hval[pos] = lv;
                while (pos > 0) {
                    const int par = (pos - 1) >> 1;
                    if (hval[par] <= hval[pos]) {
                        break;
                    }
                    const float tv = hval[par];
                    const int32_t ti = hidx[par];
                    hval[par] = hval[pos];
                    hidx[par] = hidx[pos];
                    hval[pos] = tv;
                    hidx[pos] = ti;
                    pos = par;
                }
            } else if (lv > hval[0]) {
                hidx[0] = v;
                hval[0] = lv;
                int pos = 0;
                for (;;) {
                    const int l = 2 * pos + 1;
                    if (l >= K) {
                        break;
                    }
                    int mi = l;
                    if (l + 1 < K && hval[l + 1] < hval[l]) {
                        mi = l + 1;
                    }
                    if (hval[pos] <= hval[mi]) {
                        break;
                    }
                    const float tv = hval[pos];
                    const int32_t ti = hidx[pos];
                    hval[pos] = hval[mi];
                    hidx[pos] = hidx[mi];
                    hval[mi] = tv;
                    hidx[mi] = ti;
                    pos = mi;
                }
            }
        }
        lm_rerank_arg ra = {embed_bf16, x, logits, hidx, k, hidden};
        if (pool != NULL && llm_pool_threads(pool) > 1 && k > 1) {
            llm_pool_run(pool, lm_rerank_worker, &ra);
        } else {
            lm_rerank_worker(&ra, 0, 1);
        }
    }
    free(xp);
    free(gsum);
}


/* ---------------------------------------------------------------- */
/* int3 lm_head：2-bit 低位 + 1-bit 高位平面（8 级对称）+ top-256 重排  */
/* ---------------------------------------------------------------- */
/* 每组 G 列（G 为 128 的倍数）一个 f32 scale；8 级电平（U 空间，中心 15.5）：
 * {0,6,10,14,17,21,25,31} → ±0.208, ±0.764, ±1.319, ±2.153 σ（高斯 Lloyd-Max 近似）。
 * 行布局每 128 列 48 字节：低 2-bit 32B（每个字节装 4 列 2-bit，列 4j..4j+3 在
 * 低→高 2-bit 段，同 int2）；高 1-bit 16B（4 个 u32，word k 的 bit j = 列 4j+k 的
 * code>>2）。内核用 vpsrlvd + 乘以 0x00204081 把 u32 展开成 32 个 0/1 字节，
 * 与低位 2-bit 合成 code 0..7，pshufb 查表得到 U 电平后 vpmaddubsw。 */

static const int lm3_ulev[8] = {0, 6, 10, 14, 17, 21, 25, 31};

typedef struct {
    const uint8_t *embed;
    uint8_t *w3;
    float *gscale;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
} lmq3_arg;

static int lm3_code_from_u(float u)
{
    if (u <= 3.0f) return 0;
    if (u <= 8.0f) return 1;
    if (u <= 12.0f) return 2;
    if (u <= 15.5f) return 3;
    if (u <= 19.0f) return 4;
    if (u <= 23.0f) return 5;
    if (u <= 28.0f) return 6;
    return 7;
}

static void lmq3_worker(void *vp, int tid, int nt)
{
    lmq3_arg *a = (lmq3_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
    const int hidden = a->hidden;
    const int group = a->group;
    const int ng = a->ng;
    const int bg = group / 128;
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->embed + (size_t)v * (size_t)hidden * 2u;
        uint8_t *dst = a->w3 + (size_t)v * (size_t)a->rowbytes;
        float *sc = a->gscale + (size_t)v * (size_t)ng;
        for (int g = 0; g < ng; ++g) {
            const int c0 = g * group;
            const int c1 = c0 + group < hidden ? c0 + group : hidden;
            float sumsq = 0.0f;
            for (int c = c0; c < c1; ++c) {
                const float w = llm_bf16_at(row, (size_t)c);
                sumsq += w * w;
            }
            const float sigma = sqrtf(sumsq / (float)(c1 - c0));
            const float ws = sigma > 0.0f ? (sigma * (2.153f / 15.5f)) : 0.0f;
            const float inv_ws = ws > 0.0f ? 1.0f / ws : 0.0f;
            sc[g] = ws;
            for (int b = 0; b < bg; ++b) {
                uint8_t *blk = dst + ((size_t)g * (size_t)bg + (size_t)b) * 48u;
                uint32_t hi[4] = {0u, 0u, 0u, 0u};
                const int cb = c0 + b * 128;
                for (int j = 0; j < 32; ++j) {
                    uint8_t byte = 0;
                    for (int k = 0; k < 4; ++k) {
                        const float w = llm_bf16_at(row, (size_t)(cb + 4 * j + k));
                        const float u = w * inv_ws + 15.5f;
                        const int code = lm3_code_from_u(u);
                        byte |= (uint8_t)((code & 3) << (2 * k));
                        hi[k] |= (uint32_t)((code >> 2) & 1) << j;
                    }
                    blk[j] = byte;
                }
                for (int k = 0; k < 4; ++k) {
                    blk[32 + 4 * k + 0] = (uint8_t)(hi[k] & 0xFFu);
                    blk[32 + 4 * k + 1] = (uint8_t)((hi[k] >> 8) & 0xFFu);
                    blk[32 + 4 * k + 2] = (uint8_t)((hi[k] >> 16) & 0xFFu);
                    blk[32 + 4 * k + 3] = (uint8_t)((hi[k] >> 24) & 0xFFu);
                }
            }
        }
    }
}

void llm_lm_head_q3_quantize(llm_pool *pool, const uint8_t *embed_bf16, int vocab, int hidden,
                             int group, uint8_t *w3, float *gscale)
{
    if (vocab <= 0 || hidden <= 0 || group <= 0 || (group & 127) != 0 || (hidden % group) != 0 ||
        (hidden % 128) != 0) {
        return;
    }
    const int ng = hidden / group;
    lmq3_arg a = {embed_bf16, w3, gscale, vocab, hidden, group, ng, (hidden / 128) * 48};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lmq3_worker, &a);
    } else {
        lmq3_worker(&a, 0, 1);
    }
}

#define LLM_LM3_TOPK 256

typedef struct {
    const uint8_t *w3;
    const float *gscale;
    const int8_t *xp0;
    const int8_t *xp1;
    const int8_t *xp2;
    const int8_t *xp3;
    const int32_t *gsum;
    float *logits;
    int vocab;
    int hidden;
    int group;
    int ng;
    int rowbytes;
    float inv_s;
} lm3_arg;

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

__attribute__((target("avx2")))
static float lm3_row_avx2(const lm3_arg *a, const uint8_t *row, const float *sc)
{
    const int ng = a->ng;
    const __m256i mask3 = _mm256_set1_epi8(3);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i sh4 = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i magic = _mm256_set1_epi32(0x00204081);
    const __m256i mask0101 = _mm256_set1_epi32(0x01010101);
    const __m256i mask15 = _mm256_set1_epi32(0xF);
    const __m256i lut3 = _mm256_setr_epi8(0, 6, 10, 14, 17, 21, 25, 31, 0, 0, 0, 0, 0, 0, 0, 0,
                                          0, 6, 10, 14, 17, 21, 25, 31, 0, 0, 0, 0, 0, 0, 0, 0);
    const int bg = a->group >> 7;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        __m256i acc32 = _mm256_setzero_si256();
        for (int b = 0; b < bg; ++b) {
            const size_t bi = (size_t)g * (size_t)bg + (size_t)b;
            const uint8_t *blk = row + bi * 48u;
            const __m256i vw = _mm256_loadu_si256((const __m256i *)(const void *)blk);
            __m256i p0 = _mm256_and_si256(vw, mask3);
            __m256i p1 = _mm256_and_si256(_mm256_srli_epi16(vw, 2), mask3);
            __m256i p2 = _mm256_and_si256(_mm256_srli_epi16(vw, 4), mask3);
            __m256i p3 = _mm256_and_si256(_mm256_srli_epi16(vw, 6), mask3);
            const size_t xo = bi * 32u;
            /* 高 1-bit 平面展开并与低位合成 code 0..7，查表到 U 电平 */
#define LM3_EXPAND_HI(WORD, PK)                                                                  \
    do {                                                                                         \
        __m256i hv = _mm256_set1_epi32((int)(WORD));                                             \
        hv = _mm256_srlv_epi32(hv, sh4);                                                         \
        hv = _mm256_and_si256(hv, mask15);                                                       \
        hv = _mm256_mullo_epi32(hv, magic);                                                      \
        hv = _mm256_and_si256(hv, mask0101);                                                     \
        hv = _mm256_slli_epi16(hv, 2);                                                           \
        (PK) = _mm256_add_epi8((PK), hv);                                                        \
        (PK) = _mm256_shuffle_epi8(lut3, (PK));                                                  \
    } while (0)
            uint32_t w0, w1, w2, w3;
            memcpy(&w0, blk + 32, 4);
            memcpy(&w1, blk + 36, 4);
            memcpy(&w2, blk + 40, 4);
            memcpy(&w3, blk + 44, 4);
            LM3_EXPAND_HI(w0, p0);
            LM3_EXPAND_HI(w1, p1);
            LM3_EXPAND_HI(w2, p2);
            LM3_EXPAND_HI(w3, p3);
            __m256i s16 = _mm256_maddubs_epi16(
                p0, _mm256_loadu_si256((const __m256i *)(const void *)(a->xp0 + xo)));
            s16 = _mm256_add_epi16(
                s16, _mm256_maddubs_epi16(
                         p1, _mm256_loadu_si256((const __m256i *)(const void *)(a->xp1 + xo))));
            s16 = _mm256_add_epi16(
                s16, _mm256_maddubs_epi16(
                         p2, _mm256_loadu_si256((const __m256i *)(const void *)(a->xp2 + xo))));
            s16 = _mm256_add_epi16(
                s16, _mm256_maddubs_epi16(
                         p3, _mm256_loadu_si256((const __m256i *)(const void *)(a->xp3 + xo))));
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(s16, ones16));
        }
        const int32_t d = hsum_epi32_avx2(acc32);
        total += ((float)d - 15.5f * (float)a->gsum[g]) * sc[g];
    }
    return total;
}

#undef LM3_EXPAND_HI

#endif /* LLM_X86 */

static float lm3_row_scalar(const lm3_arg *a, const uint8_t *row, const float *sc)
{
    const int ng = a->ng;
    const int hidden = a->hidden;
    const int group = a->group;
    float total = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const int c0 = g * group;
        const int c1 = c0 + group < hidden ? c0 + group : hidden;
        int32_t d = 0;
        for (int c = c0; c < c1; ++c) {
            const int blkidx = c / 128;
            const int lc = c % 128;
            const int j = lc >> 2;
            const int k = lc & 3;
            const uint8_t *blk = row + (size_t)blkidx * 48u;
            const int low2 = (int)((blk[j] >> (2 * k)) & 3u);
            const int hi = (int)((blk[32 + 4 * k + (j >> 3)] >> (j & 7)) & 1u);
            const int code = low2 | (hi << 2);
            const int level = lm3_ulev[code];
            const int jj = c >> 2;
            int xv;
            switch (k) {
            case 0: xv = a->xp0[jj]; break;
            case 1: xv = a->xp1[jj]; break;
            case 2: xv = a->xp2[jj]; break;
            default: xv = a->xp3[jj]; break;
            }
            d += level * (int32_t)xv;
        }
        total += ((float)d - 15.5f * (float)a->gsum[g]) * sc[g];
    }
    return total;
}

static void lm3_worker(void *vp, int tid, int nt)
{
    lm3_arg *a = (lm3_arg *)vp;
    const int v0 = (int)(((int64_t)a->vocab * tid) / nt);
    const int v1 = (int)(((int64_t)a->vocab * (tid + 1)) / nt);
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    const int avx2 = llm_has_avx2();
#else
    const int avx2 = 0;
#endif
    for (int v = v0; v < v1; ++v) {
        const uint8_t *row = a->w3 + (size_t)v * (size_t)a->rowbytes;
        const float *sc = a->gscale + (size_t)v * (size_t)a->ng;
        float s;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
        if (avx2) {
            s = lm3_row_avx2(a, row, sc);
        } else {
            s = lm3_row_scalar(a, row, sc);
        }
#else
        s = lm3_row_scalar(a, row, sc);
#endif
        a->logits[v] = s * a->inv_s;
    }
}

void llm_lm_head_q3(llm_pool *pool, const uint8_t *embed_bf16, const uint8_t *w3,
                    const float *gscale, const float *x, float *logits, int vocab, int hidden,
                    int group, int8_t *qx_buf)
{
    if (vocab <= 0 || hidden <= 0 || group <= 0 || (group & 127) != 0 || (hidden % group) != 0 ||
        (hidden % 128) != 0) {
        return;
    }
    const int ng = hidden / group;
    const int M = hidden / 4;
    float amax = 0.0f;
    for (int i = 0; i < hidden; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float sh = 127.0f / amax;
    int8_t *xp = (int8_t *)malloc((size_t)hidden);
    int32_t *gsum = (int32_t *)calloc((size_t)ng, sizeof(int32_t));
    if (xp == NULL || gsum == NULL) {
        free(xp);
        free(gsum);
        return;
    }
    for (int j = 0; j < M; ++j) {
        for (int t = 0; t < 4; ++t) {
            const int c = 4 * j + t;
            long q = lrintf(x[c] * sh);
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            qx_buf[c] = (int8_t)q;
            xp[(size_t)t * (size_t)M + (size_t)j] = (int8_t)q;
            gsum[c / group] += (int32_t)q;
        }
    }
    const int rowbytes3 = (hidden / 128) * 48;
    lm3_arg a = {w3,    gscale, xp,     xp + M, xp + 2 * M, xp + 3 * M, gsum, logits,
                 vocab, hidden, group,  ng,     rowbytes3,  1.0f / sh};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, lm3_worker, &a);
    } else {
        lm3_worker(&a, 0, 1);
    }

    /* top-K BF16 精确重排 */
    if (embed_bf16 != NULL) {
        const int K = LLM_LM3_TOPK;
        int32_t hidx[LLM_LM3_TOPK];
        float hval[LLM_LM3_TOPK];
        int k = 0;
        for (int v = 0; v < vocab; ++v) {
            const float lv = logits[v];
            if (k < K) {
                int pos = k++;
                hidx[pos] = v;
                hval[pos] = lv;
                while (pos > 0) {
                    const int par = (pos - 1) >> 1;
                    if (hval[par] <= hval[pos]) {
                        break;
                    }
                    const float tv = hval[par];
                    const int32_t ti = hidx[par];
                    hval[par] = hval[pos];
                    hidx[par] = hidx[pos];
                    hval[pos] = tv;
                    hidx[pos] = ti;
                    pos = par;
                }
            } else if (lv > hval[0]) {
                hidx[0] = v;
                hval[0] = lv;
                int pos = 0;
                for (;;) {
                    const int l = 2 * pos + 1;
                    if (l >= K) {
                        break;
                    }
                    int mi = l;
                    if (l + 1 < K && hval[l + 1] < hval[l]) {
                        mi = l + 1;
                    }
                    if (hval[pos] <= hval[mi]) {
                        break;
                    }
                    const float tv = hval[pos];
                    const int32_t ti = hidx[pos];
                    hval[pos] = hval[mi];
                    hidx[pos] = hidx[mi];
                    hval[mi] = tv;
                    hidx[mi] = ti;
                    pos = mi;
                }
            }
        }
        lm_rerank_arg ra = {embed_bf16, x, logits, hidx, k, hidden};
        if (pool != NULL && llm_pool_threads(pool) > 1 && k > 1) {
            llm_pool_run(pool, lm_rerank_worker, &ra);
        } else {
            lm_rerank_worker(&ra, 0, 1);
        }
    }
    free(xp);
    free(gsum);
}

/* ---------------------------------------------------------------- */
/* P2-A: base-3 打包（5 trit/字节，521 MB → 417 MB）三值线性           */
/* ---------------------------------------------------------------- */
/* 每行按 5 个 trit 一组编码成 1 字节：v = Σ code_k·3^k（code=weight+1）。
 * 行字节数 M = align32(ceil(in/5))，实际容量 5M 个 trit，列在打包时重排：
 * 原列 col = k·M + m（k=col/M, m=col%M）写入第 m/32 个 32B 块的 permutation
 * 位置、第 k 个 digit。这样 AVX2 解码 chunk 后经 vpackuswb 得到的 32 字节
 * digit 流正好对应连续激活 xq[k·M + c·32 + l]，无需逐列 shuffle。
 * 非 AVX2 路径按同一布局标量解码。 */

static const int b3_pow3[5] = {1, 3, 9, 27, 81};
static const int b3_perm[32] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23,
                                8, 9, 10, 11, 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31};

int llm_b3_rowbytes(int in)
{
    if (in <= 0) {
        return 0;
    }
    const int b = (in + 4) / 5;
    return (b + 31) & ~31;
}

/* -------------------- 2-bit packed → base-3 转换（加载期） -------------------- */

typedef struct {
    const uint8_t *src;
    uint8_t *dst;
    int out, in, R, M, nchunks;
} b3conv_arg;

static void b3conv_worker(void *vp, int tid, int nt)
{
    b3conv_arg *a = (b3conv_arg *)vp;
    const int o0 = (int)(((int64_t)a->out * tid) / nt);
    const int o1 = (int)(((int64_t)a->out * (tid + 1)) / nt);
    const int in = a->in;
    const int M = a->M;
    for (int o = o0; o < o1; ++o) {
        uint8_t *row = a->dst + (size_t)o * (size_t)M;
        memset(row, 121, (size_t)M); /* 全部 digit=1（权重 0） */
        const int r = o % a->R;
        const int shift = 2 * (o / a->R);
        const uint8_t *srow = a->src + (size_t)r * (size_t)in;
        for (int k = 0; k < 5; ++k) {
            const int base = k * M;
            if (base >= in) {
                break;
            }
            const int w3 = b3_pow3[k];
            int col = base;
            for (int c = 0; c < a->nchunks && col < in; ++c, col += 32) {
                int n = in - col;
                if (n > 32) {
                    n = 32;
                }
                uint8_t *d = row + (size_t)c * 32u;
                for (int l = 0; l < n; ++l) {
                    const int code = (int)((srow[col + l] >> shift) & 3u);
                    const int idx = 32 * c + b3_perm[l];
                    d[b3_perm[l]] = (uint8_t)((int)row[idx] + (code - 1) * w3);
                }
            }
        }
    }
}

void llm_pack2_to_b3(llm_pool *pool, const uint8_t *src2, int out, int in, uint8_t *dst3)
{
    if (out <= 0 || (out & 3) != 0 || in <= 0 || src2 == NULL || dst3 == NULL) {
        return;
    }
    const int M = llm_b3_rowbytes(in);
    b3conv_arg a = {src2, dst3, out, in, out / 4, M, M / 32};
    if (pool != NULL && llm_pool_threads(pool) > 1) {
        llm_pool_run(pool, b3conv_worker, &a);
    } else {
        b3conv_worker(&a, 0, 1);
    }
}

/* -------------------- 激活量化（零填充到 5M） -------------------- */

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static int32_t b3_quantize_x_avx2(const float *x, int in, int M, int8_t *xbuf, float *s_out)
{
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    __m256 vmax = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= in; i += 8) {
        const __m256 v = _mm256_and_ps(_mm256_loadu_ps(x + i), absmask);
        vmax = _mm256_max_ps(vmax, v);
    }
    float tmp[8];
    _mm256_storeu_ps(tmp, vmax);
    float amax = 0.0f;
    for (int k = 0; k < 8; ++k) {
        if (tmp[k] > amax) {
            amax = tmp[k];
        }
    }
    for (; i < in; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float s = 127.0f / amax;
    const __m256 vs = _mm256_set1_ps(s);
    const __m256i v127 = _mm256_set1_epi32(127);
    const __m256i vm128 = _mm256_set1_epi32(-128);
    __m256i sumv = _mm256_setzero_si256();
    i = 0;
    for (; i + 8 <= in; i += 8) {
        __m256i vi = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
        vi = _mm256_min_epi32(vi, v127);
        vi = _mm256_max_epi32(vi, vm128);
        sumv = _mm256_add_epi32(sumv, vi);
        const __m128i lo = _mm256_castsi256_si128(vi);
        const __m128i hi = _mm256_extracti128_si256(vi, 1);
        const __m128i v16 = _mm_packs_epi32(lo, hi);
        const __m128i v8 = _mm_packs_epi16(v16, v16);
        _mm_storel_epi64((__m128i *)(void *)(xbuf + i), v8);
    }
    int32_t sum_x = hsum_epi32_avx2(sumv);
    for (; i < in; ++i) {
        long q = lrintf(x[i] * s);
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        xbuf[i] = (int8_t)q;
        sum_x += (int32_t)q;
    }
    const int plen = 5 * M;
    if (in < plen) {
        memset(xbuf + in, 0, (size_t)(plen - in));
    }
    *s_out = s;
    return sum_x;
}
#endif

static int32_t b3_quantize_x(const float *x, int in, int M, int8_t *xbuf, float *s_out)
{
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
    if (llm_has_avx2()) {
        return b3_quantize_x_avx2(x, in, M, xbuf, s_out);
    }
#endif
    float amax = 0.0f;
    for (int i = 0; i < in; ++i) {
        const float af = fabsf(x[i]);
        if (af > amax) {
            amax = af;
        }
    }
    if (amax < 1e-5f) {
        amax = 1e-5f;
    }
    const float s = 127.0f / amax;
    int32_t sum_x = 0;
    for (int i = 0; i < in; ++i) {
        long q = lrintf(x[i] * s);
        if (q > 127) {
            q = 127;
        } else if (q < -128) {
            q = -128;
        }
        xbuf[i] = (int8_t)q;
        sum_x += (int32_t)q;
    }
    const int plen = 5 * M;
    if (in < plen) {
        memset(xbuf + in, 0, (size_t)(plen - in));
    }
    *s_out = s;
    return sum_x;
}

/* -------------------- AVX2 解码与点积 -------------------- */

#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))

/* 解码一个 32B packed chunk（A/B 各 16 个 u16 车道），逐 digit 打包、立刻与
 * 激活 digit 流 vpmaddubsw 累积到 s0..s4。逐位解码避免同时存活 10 个 digit
 * 向量（原 da[5]/db[5] 数组易溢出寄存器），降低寄存器压力。 */
#define B3_ROW_STAGE(ACC, XOFF)                                                                  \
    do {                                                                                         \
        const __m256i qa = _mm256_mulhi_epu16(a, cm);                                            \
        const __m256i dA = _mm256_sub_epi16(a, _mm256_mullo_epi16(qa, c3));                      \
        const __m256i qb = _mm256_mulhi_epu16(b, cm);                                            \
        const __m256i dB = _mm256_sub_epi16(b, _mm256_mullo_epi16(qb, c3));                      \
        const __m256i pk = _mm256_packus_epi16(dA, dB);                                          \
        (ACC) = _mm256_add_epi16(                                                                \
            (ACC), _mm256_maddubs_epi16(                                                         \
                       pk, _mm256_loadu_si256(                                                   \
                               (const __m256i *)(const void *)(xp + (size_t)(XOFF) + xoff))));  \
        a = qa;                                                                                  \
        b = qb;                                                                                  \
    } while (0)

__attribute__((target("avx2")))
static void b3_rows_avx2(const uint8_t *W, int M, int r0, int r1, const int8_t *xp,
                         int32_t sum_x, float mult, float *y)
{
    const int nchunks = M >> 5;
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i c3 = _mm256_set1_epi16(3);
    const __m256i cm = _mm256_set1_epi16((short)21846);
    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = W + (size_t)r * (size_t)M;
        __m256i acc = _mm256_setzero_si256();
        /* 每 32 个 chunk（1024 字节 packed = 5120 权重列）一块，块内 int16 累加
         * maddubs 结果（|每块和| ≤ 32×512 = 16384），块末 madd 成 int32。 */
        for (int c0 = 0; c0 < nchunks; c0 += 32) {
            const int c1 = (c0 + 32 < nchunks) ? (c0 + 32) : nchunks;
            __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0, s4 = s0;
            for (int c = c0; c < c1; ++c) {
                const uint8_t *p = row + (size_t)c * 32u;
                __m256i a =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)p));
                __m256i b =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(p + 16)));
                const size_t xoff = (size_t)c * 32u;
                B3_ROW_STAGE(s0, 0);
                B3_ROW_STAGE(s1, M);
                B3_ROW_STAGE(s2, 2 * M);
                B3_ROW_STAGE(s3, 3 * M);
                {
                    const __m256i pk = _mm256_packus_epi16(a, b);
                    s4 = _mm256_add_epi16(
                        s4, _mm256_maddubs_epi16(
                                pk, _mm256_loadu_si256(
                                        (const __m256i *)(const void *)(xp + 4 * (size_t)M +
                                                                        xoff))));
                }
            }
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s0, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s1, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s2, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s3, ones16));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s4, ones16));
        }
        const int32_t s = hsum_epi32_avx2(acc) - sum_x;
        y[r] = (float)s * mult;
    }
}

#undef B3_ROW_STAGE

__attribute__((target("avx2")))
static void b3_decode_row_avx2(const uint8_t *row, int M, uint8_t *dec)
{
    const int nchunks = M >> 5;
    const __m256i c3 = _mm256_set1_epi16(3);
    const __m256i cm = _mm256_set1_epi16((short)21846);
    for (int c = 0; c < nchunks; ++c) {
        const uint8_t *p = row + (size_t)c * 32u;
        __m256i a = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)p));
        __m256i b =
            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)(const void *)(p + 16)));
        const size_t xoff = (size_t)c * 32u;
#define B3_DEC_STAGE(K)                                                                          \
    do {                                                                                         \
        const __m256i qa = _mm256_mulhi_epu16(a, cm);                                            \
        const __m256i dA = _mm256_sub_epi16(a, _mm256_mullo_epi16(qa, c3));                      \
        const __m256i qb = _mm256_mulhi_epu16(b, cm);                                            \
        const __m256i dB = _mm256_sub_epi16(b, _mm256_mullo_epi16(qb, c3));                      \
        const __m256i pk = _mm256_packus_epi16(dA, dB);                                          \
        _mm256_storeu_si256(                                                                     \
            (__m256i *)(void *)(dec + (size_t)(K) * (size_t)M + xoff), pk);                      \
        a = qa;                                                                                  \
        b = qb;                                                                                  \
    } while (0)
        B3_DEC_STAGE(0);
        B3_DEC_STAGE(1);
        B3_DEC_STAGE(2);
        B3_DEC_STAGE(3);
        {
            const __m256i pk = _mm256_packus_epi16(a, b);
            _mm256_storeu_si256((__m256i *)(void *)(dec + 4 * (size_t)M + xoff), pk);
        }
#undef B3_DEC_STAGE
    }
}

/* 已解码权重行（dec，长度 plen=5M）对 B 个 token 做点积（4/2/1 分组）。 */
__attribute__((target("avx2")))
static void b3_row_dot_tokens_avx2(const uint8_t *dec, int plen, const int8_t *xbase,
                                   size_t xstride, const int32_t *sumx, const float *mult,
                                   float *ybase, size_t ystride, int B)
{
    const __m256i ones16 = _mm256_set1_epi16(1);
    int b = 0;
    for (; b + 3 < B; b += 4) {
        const int8_t *x0 = xbase + (size_t)b * xstride;
        const int8_t *x1 = x0 + xstride;
        const int8_t *x2 = x1 + xstride;
        const int8_t *x3 = x2 + xstride;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
        int p = 0;
        while (p < plen) {
            const int pend = (p + 1024 < plen) ? (p + 1024) : plen;
            __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0, s3 = s0;
            for (; p < pend; p += 32) {
                const __m256i vd =
                    _mm256_loadu_si256((const __m256i *)(const void *)(dec + p));
                s0 = _mm256_add_epi16(
                    s0, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x0 + p))));
                s1 = _mm256_add_epi16(
                    s1, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x1 + p))));
                s2 = _mm256_add_epi16(
                    s2, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x2 + p))));
                s3 = _mm256_add_epi16(
                    s3, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x3 + p))));
            }
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s0, ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(s1, ones16));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(s2, ones16));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(s3, ones16));
        }
        int32_t d0 = hsum_epi32_avx2(acc0), d1 = hsum_epi32_avx2(acc1);
        int32_t d2 = hsum_epi32_avx2(acc2), d3 = hsum_epi32_avx2(acc3);
        ybase[(size_t)(b + 0) * ystride] = (float)(d0 - sumx[b + 0]) * mult[b + 0];
        ybase[(size_t)(b + 1) * ystride] = (float)(d1 - sumx[b + 1]) * mult[b + 1];
        ybase[(size_t)(b + 2) * ystride] = (float)(d2 - sumx[b + 2]) * mult[b + 2];
        ybase[(size_t)(b + 3) * ystride] = (float)(d3 - sumx[b + 3]) * mult[b + 3];
    }
    for (; b + 1 < B; b += 2) {
        const int8_t *x0 = xbase + (size_t)b * xstride;
        const int8_t *x1 = x0 + xstride;
        __m256i acc0 = _mm256_setzero_si256(), acc1 = acc0;
        int p = 0;
        while (p < plen) {
            const int pend = (p + 1024 < plen) ? (p + 1024) : plen;
            __m256i s0 = _mm256_setzero_si256(), s1 = s0;
            for (; p < pend; p += 32) {
                const __m256i vd =
                    _mm256_loadu_si256((const __m256i *)(const void *)(dec + p));
                s0 = _mm256_add_epi16(
                    s0, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x0 + p))));
                s1 = _mm256_add_epi16(
                    s1, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x1 + p))));
            }
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s0, ones16));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(s1, ones16));
        }
        const int32_t d0 = hsum_epi32_avx2(acc0), d1 = hsum_epi32_avx2(acc1);
        ybase[(size_t)(b + 0) * ystride] = (float)(d0 - sumx[b + 0]) * mult[b + 0];
        ybase[(size_t)(b + 1) * ystride] = (float)(d1 - sumx[b + 1]) * mult[b + 1];
    }
    if (b < B) {
        const int8_t *x0 = xbase + (size_t)b * xstride;
        __m256i acc0 = _mm256_setzero_si256();
        int p = 0;
        while (p < plen) {
            const int pend = (p + 1024 < plen) ? (p + 1024) : plen;
            __m256i s0 = _mm256_setzero_si256();
            for (; p < pend; p += 32) {
                const __m256i vd =
                    _mm256_loadu_si256((const __m256i *)(const void *)(dec + p));
                s0 = _mm256_add_epi16(
                    s0, _mm256_maddubs_epi16(
                            vd, _mm256_loadu_si256((const __m256i *)(const void *)(x0 + p))));
            }
            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(s0, ones16));
        }
        const int32_t d0 = hsum_epi32_avx2(acc0);
        ybase[(size_t)b * ystride] = (float)(d0 - sumx[b]) * mult[b];
    }
}

#endif /* LLM_X86 */

static void b3_rows_scalar(const uint8_t *W, int M, int r0, int r1, const int8_t *xp,
                           int32_t sum_x, float mult, float *y)
{
    const int nchunks = M >> 5;
    for (int r = r0; r < r1; ++r) {
        const uint8_t *row = W + (size_t)r * (size_t)M;
        int32_t acc = 0;
        for (int c = 0; c < nchunks; ++c) {
            const uint8_t *p = row + (size_t)c * 32u;
            for (int l = 0; l < 32; ++l) {
                const int byte = (int)p[b3_perm[l]];
                for (int k = 0; k < 5; ++k) {
                    const int code = (byte / b3_pow3[k]) % 3;
                    acc += code * (int32_t)xp[(size_t)k * (size_t)M + (size_t)c * 32u + (size_t)l];
                }
            }
        }
        y[r] = (float)(acc - sum_x) * mult;
    }
}

static void b3_decode_row_scalar(const uint8_t *row, int M, uint8_t *dec)
{
    const int nchunks = M >> 5;
    for (int c = 0; c < nchunks; ++c) {
        const uint8_t *p = row + (size_t)c * 32u;
        for (int l = 0; l < 32; ++l) {
            const int byte = (int)p[b3_perm[l]];
            for (int k = 0; k < 5; ++k) {
                dec[(size_t)k * (size_t)M + (size_t)c * 32u + (size_t)l] =
                    (uint8_t)((byte / b3_pow3[k]) % 3);
            }
        }
    }
}

static void b3_row_dot_tokens_scalar(const uint8_t *dec, int plen, const int8_t *xbase,
                                     size_t xstride, const int32_t *sumx, const float *mult,
                                     float *ybase, size_t ystride, int B)
{
    for (int b = 0; b < B; ++b) {
        const int8_t *x = xbase + (size_t)b * xstride;
        int32_t d = 0;
        for (int p = 0; p < plen; ++p) {
            d += (int32_t)dec[p] * (int32_t)x[p];
        }
        ybase[(size_t)b * ystride] = (float)(d - sumx[b]) * mult[b];
    }
}

/* -------------------- 单 token / 合并调用 -------------------- */

typedef struct {
    const uint8_t *W[LLM_QLIN_MAX_ITEMS];
    float *y[LLM_QLIN_MAX_ITEMS];
    float mult[LLM_QLIN_MAX_ITEMS];
    int out[LLM_QLIN_MAX_ITEMS];
    int n_items;
    int M;
    int total_out;
    const int8_t *xp;
    int32_t sum_x;
} qlin_b3_arg;

static void qlin_b3_worker(void *vp, int tid, int nt)
{
    const qlin_b3_arg *a = (const qlin_b3_arg *)vp;
    const int r0 = (int)(((int64_t)a->total_out * tid) / nt);
    const int r1 = (int)(((int64_t)a->total_out * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
    int off = 0;
    for (int i = 0; i < a->n_items; ++i) {
        const int lo = r0 > off ? r0 : off;
        const int hi = r1 < off + a->out[i] ? r1 : off + a->out[i];
        if (hi > lo) {
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
            if (llm_has_avx2()) {
                b3_rows_avx2(a->W[i], a->M, lo - off, hi - off, a->xp, a->sum_x, a->mult[i],
                             a->y[i]);
            } else
#endif
            {
                b3_rows_scalar(a->W[i], a->M, lo - off, hi - off, a->xp, a->sum_x, a->mult[i],
                               a->y[i]);
            }
        }
        off += a->out[i];
    }
}

void llm_qlinear_b3_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items, const float *x,
                          int in, int8_t *xbuf)
{
    if (n_items <= 0 || n_items > LLM_QLIN_MAX_ITEMS || in <= 0) {
        return;
    }
    const int M = llm_b3_rowbytes(in);
    qlin_b3_arg a;
    memset(&a, 0, sizeof a);
    a.n_items = n_items;
    a.M = M;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].out <= 0 || items[i].packed == NULL || items[i].y == NULL) {
            return;
        }
        a.W[i] = items[i].packed;
        a.y[i] = items[i].y;
        a.out[i] = items[i].out;
        a.total_out += items[i].out;
    }
    float s = 1.0f;
    a.sum_x = b3_quantize_x(x, in, M, xbuf, &s);
    a.xp = xbuf;
    for (int i = 0; i < n_items; ++i) {
        a.mult[i] = items[i].weight_scale / s;
    }
    const int64_t bytes = (int64_t)a.total_out * (int64_t)M;
    if (pool != NULL && llm_pool_threads(pool) > 1 && bytes >= (256 << 10)) {
        llm_pool_run(pool, qlin_b3_worker, &a);
    } else {
        qlin_b3_worker(&a, 0, 1);
    }
}

void llm_qlinear_b3(llm_pool *pool, const uint8_t *w3, float weight_scale, const float *x,
                    float *y, int out, int in, int8_t *xbuf)
{
    const llm_qlin_spec sp = {w3, weight_scale, y, out};
    llm_qlinear_b3_multi(pool, &sp, 1, x, in, xbuf);
}

/* -------------------- 批量（prefill） -------------------- */

typedef struct {
    const uint8_t *W[LLM_QLIN_MAX_ITEMS];
    float *y[LLM_QLIN_MAX_ITEMS];
    const float *mult[LLM_QLIN_MAX_ITEMS];
    int out[LLM_QLIN_MAX_ITEMS];
    int n_items;
    int M;
    int plen;
    int total_out;
    int B;
    const int8_t *xbuf;
    const int32_t *sumx;
    uint8_t *scratch; /* nt * plen */
} qlin_b3_batch_arg;

static void qlin_b3_batch_worker(void *vp, int tid, int nt)
{
    const qlin_b3_batch_arg *a = (const qlin_b3_batch_arg *)vp;
    const int r0 = (int)(((int64_t)a->total_out * tid) / nt);
    const int r1 = (int)(((int64_t)a->total_out * (tid + 1)) / nt);
    if (r1 <= r0) {
        return;
    }
    uint8_t *dec = a->scratch + (size_t)tid * (size_t)a->plen;
    const size_t xstride = (size_t)a->plen;
    int off = 0;
    for (int i = 0; i < a->n_items; ++i) {
        const int lo = r0 > off ? r0 : off;
        const int hi = r1 < off + a->out[i] ? r1 : off + a->out[i];
        for (int r = lo; r < hi; ++r) {
            const int lr = r - off;
            const uint8_t *row = a->W[i] + (size_t)lr * (size_t)a->M;
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
            const int avx2 = llm_has_avx2();
#else
            const int avx2 = 0;
#endif
            if (avx2) {
#if LLM_X86 && (defined(__GNUC__) || defined(__clang__))
                b3_decode_row_avx2(row, a->M, dec);
                b3_row_dot_tokens_avx2(dec, a->plen, a->xbuf, xstride, a->sumx, a->mult[i],
                                       a->y[i] + lr, (size_t)a->out[i], a->B);
#endif
            } else {
                b3_decode_row_scalar(row, a->M, dec);
                b3_row_dot_tokens_scalar(dec, a->plen, a->xbuf, xstride, a->sumx, a->mult[i],
                                         a->y[i] + lr, (size_t)a->out[i], a->B);
            }
        }
        off += a->out[i];
    }
}

void llm_qlinear_b3_batch_multi(llm_pool *pool, const llm_qlin_spec *items, int n_items,
                                const float *x_batch, int B, int in, int8_t *xbuf,
                                float *mult_buf, int32_t *sum_buf)
{
    if (B <= 0 || n_items <= 0 || n_items > LLM_QLIN_MAX_ITEMS || in <= 0) {
        return;
    }
    if (B == 1) {
        llm_qlinear_b3_multi(pool, items, n_items, x_batch, in, xbuf);
        return;
    }
    const int M = llm_b3_rowbytes(in);
    const int plen = 5 * M;
    qlin_b3_batch_arg a;
    memset(&a, 0, sizeof a);
    a.n_items = n_items;
    a.M = M;
    a.plen = plen;
    a.B = B;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].out <= 0 || items[i].packed == NULL || items[i].y == NULL) {
            return;
        }
        a.W[i] = items[i].packed;
        a.y[i] = items[i].y;
        a.out[i] = items[i].out;
        a.total_out += items[i].out;
    }
    float *mult_all = (float *)malloc((size_t)n_items * (size_t)B * sizeof(float));
    if (mult_all == NULL) {
        return;
    }
    for (int b = 0; b < B; ++b) {
        float s = 1.0f;
        sum_buf[b] = b3_quantize_x(x_batch + (size_t)b * (size_t)in, in, M,
                                   xbuf + (size_t)b * (size_t)plen, &s);
        mult_buf[b] = s;
    }
    for (int i = 0; i < n_items; ++i) {
        for (int b = 0; b < B; ++b) {
            mult_all[(size_t)i * (size_t)B + (size_t)b] = items[i].weight_scale / mult_buf[b];
        }
        a.mult[i] = mult_all + (size_t)i * (size_t)B;
    }
    a.xbuf = xbuf;
    a.sumx = sum_buf;
    const int nt = (pool != NULL) ? llm_pool_threads(pool) : 1;
    void *sbuf = NULL;
    if (posix_memalign(&sbuf, 64, (size_t)nt * (size_t)plen) != 0 || sbuf == NULL) {
        free(mult_all);
        return;
    }
    a.scratch = (uint8_t *)sbuf;
    const int64_t bytes = (int64_t)a.total_out * (int64_t)M;
    if (pool != NULL && nt > 1 && (bytes >= (1 << 20) || B >= 4)) {
        llm_pool_run(pool, qlin_b3_batch_worker, &a);
    } else {
        qlin_b3_batch_worker(&a, 0, 1);
    }
    free(sbuf);
    free(mult_all);
}
