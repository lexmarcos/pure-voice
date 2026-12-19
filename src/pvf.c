#define _GNU_SOURCE
#include "pvf.h"

#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

int pvf_open(pvf_file *f, const char *path, char *err, size_t errlen) {
    memset(f, 0, sizeof *f);
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        snprintf(err, errlen, "cannot open %s", path);
        return -1;
    }
    struct stat st;
    fstat(fd, &st);
    f->size = (size_t)st.st_size;
    f->map = mmap(NULL, f->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (f->map == MAP_FAILED) {
        f->map = NULL;
        snprintf(err, errlen, "mmap failed on %s", path);
        return -1;
    }
    const uint32_t *h = f->map;
    if (f->size < 16 || memcmp(h, "PVF1", 4) || h[1] != 1) {
        snprintf(err, errlen, "%s is not a .pvf v1 file", path);
        pvf_close(f);
        return -1;
    }
    f->n = h[2];
    f->t = (const pvf_tensor *)((const char *)f->map + 16);
    _Static_assert(sizeof(pvf_tensor) == 96, "table layout");
    if (16 + (size_t)f->n * sizeof(pvf_tensor) > f->size) {
        snprintf(err, errlen, "%s: truncated table", path);
        pvf_close(f);
        return -1;
    }
    for (uint32_t i = 0; i < f->n; i++)
        if (f->t[i].offset + f->t[i].nbytes > f->size) {
            snprintf(err, errlen, "tensor %.56s out of file bounds", f->t[i].name);
            pvf_close(f);
            return -1;
        }
    return 0;
}

void pvf_close(pvf_file *f) {
    if (f->map) munmap(f->map, f->size);
    memset(f, 0, sizeof *f);
}

const pvf_tensor *pvf_find(const pvf_file *f, const char *name) {
    for (uint32_t i = 0; i < f->n; i++)
        if (!strncmp(f->t[i].name, name, sizeof f->t[i].name)) return &f->t[i];
    return NULL;
}
