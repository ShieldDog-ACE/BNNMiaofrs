/*
 * safetensors.c — safetensors 文件读取（mmap + 极简头 JSON 解析）
 *
 * 格式：8 字节小端头长 N + N 字节 JSON 头 + 原始张量数据。
 * 头内容为 { "<name>": {"dtype":"...","shape":[...],"data_offsets":[a,b]}, ... }。
 * 只在加载时解析一次；之后按张量表直接取指针，零拷贝。
 */
#include "llm_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ---------------------------------------------------------------- */
/* 极简 JSON 扫描（仅服务于 safetensors 头）                           */
/* ---------------------------------------------------------------- */

typedef struct {
    const char *p;
    const char *end;
} jscan;

static void js_ws(jscan *j)
{
    while (j->p < j->end &&
           (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) {
        j->p++;
    }
}

/* 解析 JSON 字符串到 out（可为 NULL）；返回 true 表示成功。 */
static int js_string(jscan *j, char *out, size_t outsz)
{
    js_ws(j);
    if (j->p >= j->end || *j->p != '"') {
        return 0;
    }
    j->p++;
    size_t n = 0;
    while (j->p < j->end) {
        unsigned char c = (unsigned char)*j->p++;
        if (c == '"') {
            if (out != NULL && outsz > 0) {
                out[n < outsz ? n : outsz - 1] = '\0';
            }
            return 1;
        }
        if (c == '\\') {
            if (j->p >= j->end) {
                return 0;
            }
            const char e = *j->p++;
            switch (e) {
            case '"':
            case '\\':
            case '/':
                c = (unsigned char)e;
                break;
            case 'b':
                c = '\b';
                break;
            case 'f':
                c = '\f';
                break;
            case 'n':
                c = '\n';
                break;
            case 'r':
                c = '\r';
                break;
            case 't':
                c = '\t';
                break;
            case 'u': {
                if (j->end - j->p < 4) {
                    return 0;
                }
                unsigned v = 0;
                for (int k = 0; k < 4; ++k) {
                    const char h = j->p[k];
                    v <<= 4;
                    if (h >= '0' && h <= '9') {
                        v |= (unsigned)(h - '0');
                    } else if (h >= 'a' && h <= 'f') {
                        v |= (unsigned)(h - 'a' + 10);
                    } else if (h >= 'A' && h <= 'F') {
                        v |= (unsigned)(h - 'A' + 10);
                    } else {
                        return 0;
                    }
                }
                j->p += 4;
                /* 张量名均为 ASCII；非 ASCII 转 UTF-8 占位即可 */
                if (v < 0x80) {
                    c = (unsigned char)v;
                } else {
                    char buf[3];
                    int bn = 0;
                    if (v < 0x800) {
                        buf[bn++] = (char)(0xC0 | (v >> 6));
                        buf[bn++] = (char)(0x80 | (v & 0x3F));
                    } else {
                        buf[bn++] = (char)(0xE0 | (v >> 12));
                        buf[bn++] = (char)(0x80 | ((v >> 6) & 0x3F));
                        buf[bn++] = (char)(0x80 | (v & 0x3F));
                    }
                    for (int k = 0; k < bn; ++k) {
                        if (out != NULL && n + 1 < outsz) {
                            out[n] = buf[k];
                        }
                        n++;
                    }
                    continue;
                }
                break;
            }
            default:
                return 0;
            }
        }
        if (out != NULL && n + 1 < outsz) {
            out[n] = (char)c;
        }
        n++;
    }
    return 0;
}

static int js_number(jscan *j, uint64_t *out_u, int *is_int)
{
    js_ws(j);
    const char *start = j->p;
    if (j->p < j->end && (*j->p == '-' || *j->p == '+')) {
        j->p++;
    }
    int digits = 0;
    int frac = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
        j->p++;
        digits++;
    }
    if (j->p < j->end && *j->p == '.') {
        frac = 1;
        j->p++;
        while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
            j->p++;
        }
    }
    if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
        frac = 1;
        j->p++;
        if (j->p < j->end && (*j->p == '-' || *j->p == '+')) {
            j->p++;
        }
        while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
            j->p++;
        }
    }
    if (digits == 0) {
        return 0;
    }
    if (is_int != NULL) {
        *is_int = !frac;
    }
    if (out_u != NULL) {
        /* 只接受非负整数 */
        if (frac || *start == '-') {
            return 0;
        }
        uint64_t v = 0;
        for (const char *q = start; q < j->p; ++q) {
            v = v * 10u + (uint64_t)(*q - '0');
        }
        *out_u = v;
    }
    return 1;
}

static int js_skip_value(jscan *j, int depth);

static int js_skip_value(jscan *j, int depth)
{
    if (depth > 32) {
        return 0;
    }
    js_ws(j);
    if (j->p >= j->end) {
        return 0;
    }
    const char c = *j->p;
    if (c == '"') {
        return js_string(j, NULL, 0);
    }
    if (c == '{') {
        j->p++;
        js_ws(j);
        if (j->p < j->end && *j->p == '}') {
            j->p++;
            return 1;
        }
        for (;;) {
            if (!js_string(j, NULL, 0)) {
                return 0;
            }
            js_ws(j);
            if (j->p >= j->end || *j->p != ':') {
                return 0;
            }
            j->p++;
            if (!js_skip_value(j, depth + 1)) {
                return 0;
            }
            js_ws(j);
            if (j->p >= j->end) {
                return 0;
            }
            if (*j->p == ',') {
                j->p++;
                continue;
            }
            if (*j->p == '}') {
                j->p++;
                return 1;
            }
            return 0;
        }
    }
    if (c == '[') {
        j->p++;
        js_ws(j);
        if (j->p < j->end && *j->p == ']') {
            j->p++;
            return 1;
        }
        for (;;) {
            if (!js_skip_value(j, depth + 1)) {
                return 0;
            }
            js_ws(j);
            if (j->p >= j->end) {
                return 0;
            }
            if (*j->p == ',') {
                j->p++;
                continue;
            }
            if (*j->p == ']') {
                j->p++;
                return 1;
            }
            return 0;
        }
    }
    if (c == 't') {
        if (j->end - j->p >= 4 && memcmp(j->p, "true", 4) == 0) {
            j->p += 4;
            return 1;
        }
        return 0;
    }
    if (c == 'f') {
        if (j->end - j->p >= 5 && memcmp(j->p, "false", 5) == 0) {
            j->p += 5;
            return 1;
        }
        return 0;
    }
    if (c == 'n') {
        if (j->end - j->p >= 4 && memcmp(j->p, "null", 4) == 0) {
            j->p += 4;
            return 1;
        }
        return 0;
    }
    return js_number(j, NULL, NULL);
}

static int js_u64_array(jscan *j, uint64_t *out, int max_n, int *n_out)
{
    js_ws(j);
    if (j->p >= j->end || *j->p != '[') {
        return 0;
    }
    j->p++;
    int n = 0;
    js_ws(j);
    if (j->p < j->end && *j->p == ']') {
        j->p++;
        *n_out = 0;
        return 1;
    }
    for (;;) {
        if (n >= max_n) {
            return 0;
        }
        uint64_t v = 0;
        if (!js_number(j, &v, NULL)) {
            return 0;
        }
        out[n++] = v;
        js_ws(j);
        if (j->p >= j->end) {
            return 0;
        }
        if (*j->p == ',') {
            j->p++;
            continue;
        }
        if (*j->p == ']') {
            j->p++;
            *n_out = n;
            return 1;
        }
        return 0;
    }
}

/* ---------------------------------------------------------------- */
/* 头解析                                                            */
/* ---------------------------------------------------------------- */

static int parse_tensor_obj(jscan *j, llm_tensor *t, uint64_t data_start, uint64_t fsize)
{
    js_ws(j);
    if (j->p >= j->end || *j->p != '{') {
        return 0;
    }
    j->p++;
    char key[64];
    uint64_t offs[2] = {0, 0};
    int have_offs = 0;
    t->ndim = 0;
    t->dtype[0] = '\0';
    for (;;) {
        js_ws(j);
        if (j->p < j->end && *j->p == '}') {
            j->p++;
            break;
        }
        if (!js_string(j, key, sizeof key)) {
            return 0;
        }
        js_ws(j);
        if (j->p >= j->end || *j->p != ':') {
            return 0;
        }
        j->p++;
        if (strcmp(key, "dtype") == 0) {
            if (!js_string(j, t->dtype, sizeof t->dtype)) {
                return 0;
            }
        } else if (strcmp(key, "shape") == 0) {
            uint64_t dims[8];
            int n = 0;
            if (!js_u64_array(j, dims, 8, &n) || n > 4) {
                return 0;
            }
            t->ndim = n;
            for (int k = 0; k < n; ++k) {
                t->shape[k] = (int64_t)dims[k];
            }
        } else if (strcmp(key, "data_offsets") == 0) {
            uint64_t o[4];
            int n = 0;
            if (!js_u64_array(j, o, 4, &n) || n != 2) {
                return 0;
            }
            offs[0] = o[0];
            offs[1] = o[1];
            have_offs = 1;
        } else {
            if (!js_skip_value(j, 0)) {
                return 0;
            }
        }
        js_ws(j);
        if (j->p < j->end && *j->p == ',') {
            j->p++;
            continue;
        }
        if (j->p < j->end && *j->p == '}') {
            j->p++;
            break;
        }
        return 0;
    }
    if (!have_offs || t->dtype[0] == '\0' || offs[1] < offs[0]) {
        return 0;
    }
    t->off = data_start + offs[0];
    t->len = offs[1] - offs[0];
    if (t->off > fsize || t->len > fsize - t->off) {
        return 0;
    }
    return 1;
}

static int parse_header(const char *js, size_t jslen, uint64_t data_start, uint64_t fsize,
                        llm_st *st, char *err, size_t errlen)
{
    jscan j = {js, js + jslen};
    js_ws(&j);
    if (j.p >= j.end || *j.p != '{') {
        llm_seterr(err, errlen, "safetensors: 头不是 JSON 对象");
        return 0;
    }
    j.p++;
    js_ws(&j);
    if (j.p < j.end && *j.p == '}') {
        j.p++;
        return 1;
    }
    int cap = 0;
    for (;;) {
        char name[160];
        if (!js_string(&j, name, sizeof name)) {
            llm_seterr(err, errlen, "safetensors: 解析张量名失败");
            return 0;
        }
        js_ws(&j);
        if (j.p >= j.end || *j.p != ':') {
            llm_seterr(err, errlen, "safetensors: 缺少 ':'");
            return 0;
        }
        j.p++;
        js_ws(&j);
        if (strcmp(name, "__metadata__") == 0) {
            if (!js_skip_value(&j, 0)) {
                llm_seterr(err, errlen, "safetensors: __metadata__ 非法");
                return 0;
            }
        } else {
            if (st->n_tensors == cap) {
                int ncap = cap == 0 ? 640 : cap * 2;
                llm_tensor *nt = (llm_tensor *)realloc(st->tensors, (size_t)ncap * sizeof *nt);
                if (nt == NULL) {
                    llm_seterr(err, errlen, "safetensors: 张量表分配失败");
                    return 0;
                }
                st->tensors = nt;
                cap = ncap;
            }
            llm_tensor *t = &st->tensors[st->n_tensors];
            memset(t, 0, sizeof *t);
            t->name = (char *)malloc(strlen(name) + 1);
            if (t->name == NULL) {
                llm_seterr(err, errlen, "safetensors: 张量名分配失败");
                return 0;
            }
            strcpy(t->name, name);
            if (!parse_tensor_obj(&j, t, data_start, fsize)) {
                llm_seterr(err, errlen, "safetensors: 张量 %s 定义非法", name);
                return 0;
            }
            st->n_tensors++;
        }
        js_ws(&j);
        if (j.p >= j.end) {
            llm_seterr(err, errlen, "safetensors: 头被截断");
            return 0;
        }
        if (*j.p == ',') {
            j.p++;
            continue;
        }
        if (*j.p == '}') {
            j.p++;
            break;
        }
        llm_seterr(err, errlen, "safetensors: 头对象分隔错误");
        return 0;
    }
    return 1;
}

/* ---------------------------------------------------------------- */
/* 打开/关闭                                                         */
/* ---------------------------------------------------------------- */

int llm_st_open(llm_st *st, const char *path, char *err, size_t errlen)
{
    memset(st, 0, sizeof *st);
    st->fd = -1;

    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        llm_seterr(err, errlen, "无法打开 %s: %s", path, strerror(errno));
        return 0;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 8) {
        llm_seterr(err, errlen, "无法获取 %s 大小", path);
        close(fd);
        return 0;
    }
    const size_t size = (size_t)sb.st_size;
    void *map = mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        /* 退化：整文件读入内存 */
        uint8_t *buf = (uint8_t *)malloc(size);
        if (buf == NULL) {
            llm_seterr(err, errlen, "safetensors: mmap 失败且内存不足");
            close(fd);
            return 0;
        }
        size_t got = 0;
        while (got < size) {
            ssize_t r = read(fd, buf + got, size - got);
            if (r <= 0) {
                break;
            }
            got += (size_t)r;
        }
        if (got != size) {
            llm_seterr(err, errlen, "safetensors: 读取不完整");
            free(buf);
            close(fd);
            return 0;
        }
        st->base = buf;
        st->is_mmap = 0;
    } else {
        st->base = (uint8_t *)map;
        st->is_mmap = 1;
    }
    st->size = size;
    st->fd = fd;

    uint64_t hlen = 0;
    for (int i = 0; i < 8; ++i) {
        hlen |= (uint64_t)st->base[i] << (8 * i);
    }
    if (hlen == 0 || hlen > size - 8 || hlen > (uint64_t)(256u * 1024u * 1024u)) {
        llm_seterr(err, errlen, "safetensors: 头长度非法 (%llu)", (unsigned long long)hlen);
        llm_st_close(st);
        return 0;
    }
    const uint64_t data_start = 8 + hlen;
    if (!parse_header((const char *)(st->base + 8), (size_t)hlen, data_start, size, st, err,
                      errlen)) {
        llm_st_close(st);
        return 0;
    }
    return 1;
}

void llm_st_close(llm_st *st)
{
    if (st == NULL) {
        return;
    }
    if (st->base != NULL) {
        if (st->is_mmap) {
            munmap(st->base, st->size);
        } else {
            free(st->base);
        }
        st->base = NULL;
    }
    if (st->fd >= 0) {
        close(st->fd);
        st->fd = -1;
    }
    if (st->tensors != NULL) {
        for (int i = 0; i < st->n_tensors; ++i) {
            free(st->tensors[i].name);
        }
        free(st->tensors);
        st->tensors = NULL;
    }
    st->n_tensors = 0;
}

const llm_tensor *llm_st_find(const llm_st *st, const char *name)
{
    for (int i = 0; i < st->n_tensors; ++i) {
        if (strcmp(st->tensors[i].name, name) == 0) {
            return &st->tensors[i];
        }
    }
    return NULL;
}
