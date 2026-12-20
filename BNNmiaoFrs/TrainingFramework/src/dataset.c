/*
 * dataset.c — 数据集构造（合成数据 + 外部数组）
 *
 * 合成集（特征均 ±1）：
 *   xor2    : 2 维，y = (x0·x1 > 0)；最小非线性问题，单隐藏层必须 100%
 *   blobs   : 64 维，y = (Σ_{i<8}x_i + 0.5·Σ_{8..15}x_i + N(0,1.5) > 0)
 *   parity8 : 64 维，y = 前 8 位中 +1 个数是否为奇数（偏难，仅作压力项）
 */
#include "internal.h"
#include <stdio.h>
#include <stdlib.h>

bnn_dataset *bnn_dataset_from_arrays(const float *x, const int32_t *y, int32_t n, int32_t dims,
                                     int32_t n_classes, char *err, size_t errlen)
{
    if (x == NULL || y == NULL || n <= 0 || dims <= 0 || n_classes < 2) {
        tr_err(err, errlen, "dataset: 参数非法");
        return NULL;
    }
    bnn_dataset *d = (bnn_dataset *)calloc(1, sizeof(bnn_dataset));
    if (d == NULL) {
        tr_err(err, errlen, "dataset: 分配失败");
        return NULL;
    }
    d->n = n;
    d->dims = dims;
    d->classes = n_classes;
    d->x = (float *)malloc((size_t)n * (size_t)dims * sizeof(float));
    d->y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (d->x == NULL || d->y == NULL) {
        free(d->x);
        free(d->y);
        free(d);
        tr_err(err, errlen, "dataset: 分配失败");
        return NULL;
    }
    memcpy(d->x, x, (size_t)n * (size_t)dims * sizeof(float));
    for (int32_t i = 0; i < n; ++i) {
        if (y[i] < 0 || y[i] >= n_classes) {
            free(d->x);
            free(d->y);
            free(d);
            tr_err(err, errlen, "dataset: 标签 %d 越界", y[i]);
            return NULL;
        }
        d->y[i] = y[i];
    }
    return d;
}

static bnn_dataset *make_xor2(int32_t n, uint64_t seed, char *err, size_t errlen)
{
    tr_rng r;
    tr_rng_init(&r, seed);
    float *x = (float *)malloc((size_t)n * 2 * sizeof(float));
    int32_t *y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        tr_err(err, errlen, "xor2: 分配失败");
        return NULL;
    }
    for (int32_t i = 0; i < n; ++i) {
        const float a = tr_rng_u64(&r) & 1u ? 1.0f : -1.0f;
        const float b = tr_rng_u64(&r) & 1u ? 1.0f : -1.0f;
        x[(size_t)i * 2 + 0] = a;
        x[(size_t)i * 2 + 1] = b;
        y[i] = (a * b > 0.0f) ? 1 : 0;
    }
    bnn_dataset *d = bnn_dataset_from_arrays(x, y, n, 2, 2, err, errlen);
    free(x);
    free(y);
    return d;
}

static bnn_dataset *make_blobs(int32_t n, uint64_t seed, char *err, size_t errlen)
{
    const int32_t dims = 64;
    tr_rng r;
    tr_rng_init(&r, seed);
    float *x = (float *)malloc((size_t)n * (size_t)dims * sizeof(float));
    int32_t *y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        tr_err(err, errlen, "blobs: 分配失败");
        return NULL;
    }
    for (int32_t i = 0; i < n; ++i) {
        float *xi = x + (size_t)i * dims;
        float score = 0.0f;
        for (int32_t k = 0; k < dims; ++k) {
            xi[k] = (tr_rng_u64(&r) & 1u) ? 1.0f : -1.0f;
            if (k < 8) {
                score += xi[k];
            } else if (k < 16) {
                score += 0.5f * xi[k];
            }
        }
        score += 1.5f * tr_rng_gauss(&r);
        y[i] = score > 0.0f ? 1 : 0;
    }
    bnn_dataset *d = bnn_dataset_from_arrays(x, y, n, dims, 2, err, errlen);
    free(x);
    free(y);
    return d;
}

static bnn_dataset *make_parity8(int32_t n, uint64_t seed, char *err, size_t errlen)
{
    const int32_t dims = 64;
    tr_rng r;
    tr_rng_init(&r, seed);
    float *x = (float *)malloc((size_t)n * (size_t)dims * sizeof(float));
    int32_t *y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        tr_err(err, errlen, "parity8: 分配失败");
        return NULL;
    }
    for (int32_t i = 0; i < n; ++i) {
        float *xi = x + (size_t)i * dims;
        int ones = 0;
        for (int32_t k = 0; k < dims; ++k) {
            xi[k] = (tr_rng_u64(&r) & 1u) ? 1.0f : -1.0f;
            if (k < 8 && xi[k] > 0.0f) {
                ++ones;
            }
        }
        y[i] = ones & 1;
    }
    bnn_dataset *d = bnn_dataset_from_arrays(x, y, n, dims, 2, err, errlen);
    free(x);
    free(y);
    return d;
}

bnn_dataset *bnn_dataset_make(const char *kind, int32_t n, uint64_t seed, char *err,
                             size_t errlen)
{
    if (kind == NULL || n <= 0) {
        tr_err(err, errlen, "dataset: 参数非法");
        return NULL;
    }
    if (strcmp(kind, "xor2") == 0) {
        return make_xor2(n, seed, err, errlen);
    }
    if (strcmp(kind, "blobs") == 0) {
        return make_blobs(n, seed, err, errlen);
    }
    if (strcmp(kind, "parity8") == 0) {
        return make_parity8(n, seed, err, errlen);
    }
    tr_err(err, errlen, "未知数据集 '%s'（可选 xor2 / blobs / parity8）", kind);
    return NULL;
}

void bnn_dataset_free(bnn_dataset *d)
{
    if (d == NULL) {
        return;
    }
    free(d->x);
    free(d->y);
    free(d);
}

int32_t bnn_dataset_len(const bnn_dataset *d) { return d ? d->n : 0; }
int32_t bnn_dataset_dims(const bnn_dataset *d) { return d ? d->dims : 0; }
int32_t bnn_dataset_classes(const bnn_dataset *d) { return d ? d->classes : 0; }
const float *bnn_dataset_x(const bnn_dataset *d) { return d ? d->x : NULL; }
const int32_t *bnn_dataset_y(const bnn_dataset *d) { return d ? d->y : NULL; }

/* ------------------------------------------------------------------ */
/* IDX（MNIST）读取                                                     */
/* ------------------------------------------------------------------ */

static uint32_t be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24) | ((uint32_t)p[1] << 16) | ((uint32_t)p[2] << 8) |
           (uint32_t)p[3];
}

static int slurp(const char *path, uint8_t **out, size_t *out_len, char *err, size_t errlen)
{
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        tr_err(err, errlen, "无法打开 %s", path);
        return 0;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        tr_err(err, errlen, "定位失败 %s", path);
        return 0;
    }
    const long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        tr_err(err, errlen, "文件为空 %s", path);
        return 0;
    }
    rewind(f);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (buf == NULL) {
        fclose(f);
        tr_err(err, errlen, "分配 %ld 字节失败", sz);
        return 0;
    }
    const size_t got = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (got != (size_t)sz) {
        free(buf);
        tr_err(err, errlen, "读取不完整 %s", path);
        return 0;
    }
    *out = buf;
    *out_len = got;
    return 1;
}

bnn_dataset *bnn_dataset_load_idx(const char *images_path, const char *labels_path,
                                  int32_t limit, char *err, size_t errlen)
{
    if (images_path == NULL || labels_path == NULL) {
        tr_err(err, errlen, "IDX: 路径为空");
        return NULL;
    }
    uint8_t *img = NULL, *lbl = NULL;
    size_t img_len = 0, lbl_len = 0;
    if (!slurp(images_path, &img, &img_len, err, errlen)) {
        return NULL;
    }
    if (!slurp(labels_path, &lbl, &lbl_len, err, errlen)) {
        free(img);
        return NULL;
    }

    bnn_dataset *d = NULL;
    if (img_len < 16 || be32(img) != 0x00000803u) {
        tr_err(err, errlen, "IDX 图像魔数/长度非法");
        goto out;
    }
    if (lbl_len < 8 || be32(lbl) != 0x00000801u) {
        tr_err(err, errlen, "IDX 标签魔数/长度非法");
        goto out;
    }

    int32_t n_img = (int32_t)be32(img + 4);
    int32_t rows = (int32_t)be32(img + 8);
    int32_t cols = (int32_t)be32(img + 12);
    int32_t n_lbl = (int32_t)be32(lbl + 4);
    const int32_t dims = rows * cols;
    if (n_img <= 0 || n_lbl <= 0 || dims <= 0) {
        tr_err(err, errlen, "IDX 头部维度非法");
        goto out;
    }
    if ((size_t)n_img * (size_t)dims > img_len - 16 || (size_t)n_lbl > lbl_len - 8) {
        tr_err(err, errlen, "IDX 数据长度与头部不符（文件被截断？）");
        goto out;
    }

    int32_t n = n_img < n_lbl ? n_img : n_lbl;
    if (limit > 0 && limit < n) {
        n = limit;
    }

    float *x = (float *)malloc((size_t)n * (size_t)dims * sizeof(float));
    int32_t *y = (int32_t *)malloc((size_t)n * sizeof(int32_t));
    if (x == NULL || y == NULL) {
        free(x);
        free(y);
        tr_err(err, errlen, "IDX: 分配失败");
        goto out;
    }
    int32_t classes = 1;
    for (int32_t i = 0; i < n; ++i) {
        const uint8_t *src = img + 16 + (size_t)i * (size_t)dims;
        float *dst = x + (size_t)i * (size_t)dims;
        for (int32_t p = 0; p < dims; ++p) {
            dst[p] = src[p] > 127 ? 1.0f : -1.0f;
        }
        y[i] = (int32_t)lbl[8 + i];
        if (y[i] + 1 > classes) {
            classes = y[i] + 1;
        }
    }

    d = bnn_dataset_from_arrays(x, y, n, dims, classes, err, errlen);
    free(x);
    free(y);

out:
    free(img);
    free(lbl);
    return d;
}
