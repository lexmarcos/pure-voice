/* Reader for the .pvf container (written by tools/pvf.py): same format as vsflow's .vsf, with a different magic.
 *   header : "PVF1" | u32 version (1) | u32 n_tensors | u32 reserved
 *   table  : n x { char name[56] | u32 dtype | u32 ndim | u32 shape[4] | u64 offset | u64 nbytes }
 *   data   : each tensor aligned to 256 bytes, absolute offset in the file; the file stays mmapped. */
#ifndef PV_PVF_H
#define PV_PVF_H
#include <stddef.h>
#include <stdint.h>

enum { PVF_F32 = 0, PVF_F16 = 1, PVF_I8 = 2, PVF_U8 = 3, PVF_I32 = 7, PVF_I64 = 8, PVF_F64 = 9 };

typedef struct {
    char name[56];
    uint32_t dtype, ndim, shape[4];
    uint64_t offset, nbytes;
} pvf_tensor;

typedef struct {
    void *map;
    size_t size;
    uint32_t n;
    const pvf_tensor *t;
} pvf_file;

#ifdef __cplusplus
extern "C" {
#endif
int pvf_open(pvf_file *f, const char *path, char *err, size_t errlen);
void pvf_close(pvf_file *f);
const pvf_tensor *pvf_find(const pvf_file *f, const char *name);
#ifdef __cplusplus
}
#endif
static inline const void *pvf_data(const pvf_file *f, const pvf_tensor *t) {
    return (const char *)f->map + t->offset;
}
#endif
