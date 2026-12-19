#define _GNU_SOURCE
/* Bit-exact C11 implementation of core/sandbox_pool.py::_SNAPSHOT
 * (root HOME -> map, any other root -> SHA-256 digest). */
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <openssl/evp.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#define CHUNK_SIZE 262144u
#define HOME_PATH "/home/omarchy"
#define U(x) ((unsigned long long)(x))

typedef struct {
    char *path;
    char *hex;
} Entry;

typedef struct {
    Entry *items;
    size_t len, cap;
} EntryList;

typedef struct {
    char *data;
    size_t len, cap;
} StrBuf;

static void die(const char *msg, const char *path)
{
    fprintf(stderr, "omarchy-snap: %s%s%s\n", msg, path ? ": " : "", path ? path : "");
    exit(1);
}

static void *xrealloc(void *p, size_t n)
{
    void *q = realloc(p, n ? n : 1);
    if (!q)
        die("out of memory", NULL);
    return q;
}

static char *xstrdup(const char *s)
{
    size_t n = strlen(s) + 1;
    return memcpy(xrealloc(NULL, n), s, n);
}

static void sb_put(StrBuf *sb, const char *s, size_t n)
{
    if (sb->len + n + 1 > sb->cap) {
        sb->cap = sb->cap ? sb->cap : 64;
        while (sb->cap < sb->len + n + 1)
            sb->cap *= 2;
        sb->data = xrealloc(sb->data, sb->cap);
    }
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    sb->data[sb->len] = '\0';
}

/* Decode raw filesystem bytes as Python UTF-8 + surrogateescape. */
static uint32_t *py_decode_fs(const unsigned char *s, size_t n, size_t *out_len)
{
    uint32_t *cp = xrealloc(NULL, (n ? n : 1) * sizeof(*cp));
    size_t count = 0, i = 0;

    while (i < n) {
        unsigned char b = s[i], lo = 0x80, hi = 0xBF;
        size_t need;
        uint32_t v;

        if (b < 0x80) {
            cp[count++] = b;
            i++;
            continue;
        }
        if (b >= 0xC2 && b <= 0xDF) {
            v = b & 0x1F;
            need = 1;
        } else if (b >= 0xE0 && b <= 0xEF) {
            v = b & 0x0F;
            need = 2;
            lo = b == 0xE0 ? 0xA0 : 0x80;
            hi = b == 0xED ? 0x9F : 0xBF;
        } else if (b >= 0xF0 && b <= 0xF4) {
            v = b & 0x07;
            need = 3;
            lo = b == 0xF0 ? 0x90 : 0x80;
            hi = b == 0xF4 ? 0x8F : 0xBF;
        } else {
            cp[count++] = 0xDC00u + b;
            i++;
            continue;
        }

        bool ok = i + need < n;
        for (size_t k = 1; ok && k <= need; k++) {
            unsigned char c = s[i + k];
            if (c < (k == 1 ? lo : 0x80) || c > (k == 1 ? hi : 0xBF))
                ok = false;
            else
                v = (v << 6) | (c & 0x3F);
        }
        cp[count++] = ok ? v : 0xDC00u + b;
        i += ok ? need + 1 : 1;
    }

    *out_len = count;
    return cp;
}

static int py_str_cmp(const char *a, const char *b)
{
    size_t na, nb;
    uint32_t *ca = py_decode_fs((const unsigned char *)a, strlen(a), &na);
    uint32_t *cb = py_decode_fs((const unsigned char *)b, strlen(b), &nb);
    size_t n = na < nb ? na : nb, i = 0;

    while (i < n && ca[i] == cb[i])
        i++;
    int r = i < n ? (ca[i] < cb[i] ? -1 : 1) : (na > nb) - (na < nb);
    free(ca);
    free(cb);
    return r;
}

static int cmp_names(const void *a, const void *b)
{
    return py_str_cmp(*(const char *const *)a, *(const char *const *)b);
}

static int cmp_entries(const void *a, const void *b)
{
    return py_str_cmp(((const Entry *)a)->path, ((const Entry *)b)->path);
}

static void emit_json_string(StrBuf *sb, const char *raw)
{
    static const char esc[128] = {
        ['"'] = '"',
        ['\\'] = '\\',
        ['\b'] = 'b',
        ['\f'] = 'f',
        ['\n'] = 'n',
        ['\r'] = 'r',
        ['\t'] = 't',
    };
    size_t n;
    uint32_t *cp = py_decode_fs((const unsigned char *)raw, strlen(raw), &n);

    sb_put(sb, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        uint32_t c = cp[i];
        char tmp[16];

        if (c < 0x80 && esc[c]) {
            char e[2] = {'\\', esc[c]};
            sb_put(sb, e, 2);
        } else if (c >= 0x20u && c <= 0x7Eu) {
            char ch = (char)c;
            sb_put(sb, &ch, 1);
        } else if (c <= 0xFFFFu) {
            int k = snprintf(tmp, sizeof tmp, "\\u%04x", (unsigned int)c);
            sb_put(sb, tmp, (size_t)k);
        } else {
            uint32_t v = c - 0x10000u;
            int k = snprintf(tmp, sizeof tmp, "\\u%04x\\u%04x",
                             0xD800u + (v >> 10), 0xDC00u + (v & 0x3FFu));
            sb_put(sb, tmp, (size_t)k);
        }
    }
    free(cp);
    sb_put(sb, "\"", 1);
}

static char *hex_of_digest(const unsigned char *d, unsigned int n)
{
    static const char h[] = "0123456789abcdef";
    char *out = xrealloc(NULL, (size_t)n * 2 + 1);

    for (unsigned int i = 0; i < n; i++) {
        out[i * 2] = h[d[i] >> 4];
        out[i * 2 + 1] = h[d[i] & 15];
    }
    out[(size_t)n * 2] = '\0';
    return out;
}

static void list_push(EntryList *list, char *path, char *hex)
{
    if (list->len == list->cap) {
        list->cap = list->cap ? list->cap * 2 : 256;
        list->items = xrealloc(list->items, list->cap * sizeof(*list->items));
    }
    list->items[list->len++] = (Entry){path, hex};
}

static void list_free(EntryList *list)
{
    for (size_t i = 0; i < list->len; i++) {
        free(list->items[i].path);
        free(list->items[i].hex);
    }
    free(list->items);
}

static char *join_path(const char *base, const char *name)
{
    size_t bl = strlen(base), nl = strlen(name);
    char *out = xrealloc(NULL, bl + (bl && base[bl - 1] == '/' ? 0 : 1) + nl + 1);

    memcpy(out, base, bl);
    if (!bl || base[bl - 1] != '/')
        out[bl++] = '/';
    memcpy(out + bl, name, nl + 1);
    return out;
}

static int hash_regular_file(EVP_MD_CTX *ctx, const char *path)
{
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0)
        return -1;

    char *buf = xrealloc(NULL, CHUNK_SIZE);
    int rc = 0;

    for (;;) {
        ssize_t n = read(fd, buf, CHUNK_SIZE);
        if (n == 0)
            break;
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0 || EVP_DigestUpdate(ctx, buf, (size_t)n) != 1) {
            rc = -1;
            break;
        }
    }
    free(buf);
    return close(fd) == 0 ? rc : -1;
}

static int hash_symlink(EVP_MD_CTX *ctx, const char *path, off_t hint)
{
    size_t cap = hint > 255 ? (size_t)hint + 1 : 256;
    char *buf = xrealloc(NULL, cap);
    ssize_t n;

    while ((n = readlink(path, buf, cap)) == (ssize_t)cap) {
        if (cap > (1u << 20)) {
            free(buf);
            return -1;
        }
        cap *= 2;
        buf = xrealloc(buf, cap);
    }
    int rc = n < 0 ? -1 : EVP_DigestUpdate(ctx, buf, (size_t)n) == 1 ? 0 : -1;
    free(buf);
    return rc;
}

static int visit(const char *path, EntryList *list)
{
    struct stat st;
    char stamp[256], **names = NULL;
    int n;

    if (lstat(path, &st) != 0)
        return -1;

    if (S_ISDIR(st.st_mode)) {
        n = snprintf(stamp, sizeof stamp, "(%llu, %llu, %llu, %llu, %llu)",
                     U(st.st_mode), U(st.st_uid), U(st.st_gid), U(st.st_ino), U(st.st_nlink));
    } else {
        long long mt = (long long)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
        long long ct = (long long)st.st_ctim.tv_sec * 1000000000LL + st.st_ctim.tv_nsec;
        n = snprintf(stamp, sizeof stamp, "(%llu, %llu, %llu, %llu, %llu, %lld, %lld, %lld)",
                     U(st.st_mode), U(st.st_uid), U(st.st_gid), U(st.st_ino),
                     U(st.st_nlink), (long long)st.st_size, mt, ct);
    }
    if (n < 0 || (size_t)n >= sizeof stamp)
        return -1;

    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx || EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) != 1) {
        EVP_MD_CTX_free(ctx);
        return -1;
    }

    int rc = -1;
    if (EVP_DigestUpdate(ctx, stamp, (size_t)n) != 1)
        goto out;
    if (S_ISLNK(st.st_mode)) {
        if (hash_symlink(ctx, path, st.st_size) != 0)
            goto out;
    } else if (S_ISREG(st.st_mode)) {
        if (hash_regular_file(ctx, path) != 0)
            goto out;
    } else if (S_ISDIR(st.st_mode)) {
        DIR *dir = opendir(path);
        if (!dir)
            goto out;

        size_t count = 0, cap = 0;
        struct dirent *de;
        while ((de = readdir(dir)) != NULL) {
            if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
                continue;
            if (count == cap) {
                cap = cap ? cap * 2 : 32;
                names = xrealloc(names, cap * sizeof(*names));
            }
            names[count++] = xstrdup(de->d_name);
        }
        closedir(dir);
        if (count > 1)
            qsort(names, count, sizeof(*names), cmp_names);

        for (size_t i = 0; i < count; i++) {
            char *child = join_path(path, names[i]);
            int sub = visit(child, list);
            free(child);
            free(names[i]);
            if (sub != 0) {
                for (size_t j = i + 1; j < count; j++)
                    free(names[j]);
                free(names);
                goto out;
            }
        }
        free(names);
    }

    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int digest_len = 0;
    if (EVP_DigestFinal_ex(ctx, digest, &digest_len) != 1)
        goto out;
    list_push(list, xstrdup(path), hex_of_digest(digest, digest_len));
    rc = 0;

out:
    EVP_MD_CTX_free(ctx);
    return rc;
}

static char *build_result_json(const EntryList *list)
{
    Entry *sorted = xrealloc(NULL, (list->len ? list->len : 1) * sizeof(*sorted));
    if (list->len)
        memcpy(sorted, list->items, list->len * sizeof(*sorted));
    if (list->len > 1)
        qsort(sorted, list->len, sizeof(*sorted), cmp_entries);

    StrBuf sb = {0};
    sb_put(&sb, "{", 1);
    for (size_t i = 0; i < list->len; i++) {
        if (i)
            sb_put(&sb, ", ", 2);
        emit_json_string(&sb, sorted[i].path);
        sb_put(&sb, ": ", 2);
        emit_json_string(&sb, sorted[i].hex);
    }
    sb_put(&sb, "}", 1);
    free(sorted);
    return sb.data;
}

static char *sha256_hex_of_bytes(const char *data, size_t len)
{
    unsigned char digest[EVP_MAX_MD_SIZE];
    unsigned int digest_len = 0;

    if (EVP_Digest(data, len, digest, &digest_len, EVP_sha256(), NULL) != 1)
        die("EVP_Digest(SHA-256) failed", NULL);
    return hex_of_digest(digest, digest_len);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: omarchy-snap ROOT [ROOT ...]\n");
        return 2;
    }

    for (int i = 1; i < argc; i++) {
        EntryList list = {0};
        if (visit(argv[i], &list) != 0) {
            list_free(&list);
            die("snapshot failed", argv[i]);
        }
        char *json = build_result_json(&list);
        list_free(&list);
        if (strcmp(argv[i], HOME_PATH) == 0) {
            printf("%s\n", json);
        } else {
            char *hex = sha256_hex_of_bytes(json, strlen(json));
            printf("\"%s\"\n", hex);
            free(hex);
        }
        free(json);
    }
    return 0;
}
