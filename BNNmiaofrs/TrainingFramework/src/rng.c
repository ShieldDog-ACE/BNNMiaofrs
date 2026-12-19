/*
 * rng.c — 确定性随机（xorshift64* + Box-Muller）
 */
#include "internal.h"

void tr_rng_init(tr_rng *r, uint64_t seed)
{
    r->s = seed ? seed : 0x9E3779B97F4A7C15ull;
}

uint64_t tr_rng_u64(tr_rng *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

float tr_rng_f32(tr_rng *r) { return (float)((tr_rng_u64(r) >> 40) * (1.0 / 16777216.0)); }

float tr_rng_gauss(tr_rng *r)
{
    /* Box-Muller，避免 log(0) */
    float u1 = tr_rng_f32(r);
    float u2 = tr_rng_f32(r);
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    const float pi = 3.14159265358979323846f;
    return sqrtf(-2.0f * logf(u1)) * cosf(2.0f * pi * u2);
}

void tr_err(char *err, size_t errlen, const char *fmt, ...)
{
    if (err == NULL || errlen == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}
