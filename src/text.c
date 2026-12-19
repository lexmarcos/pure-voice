/* OmniVoice text front-end (see text.h). Port of:
 *   - HF tokenizers (Rust) with the snapshot's tokenizer.json: added tokens (leftmost-longest match, no
 *     normalization) -> NFC per segment -> Split by the Qwen2 regex (Isolated) -> ByteLevel -> BPE
 *     (priority queue by rank and position, like word.rs::merge_all, including the stale-entry check);
 *   - omnivoice.models.omnivoice._combine_text and _tokenize_with_nonverbal_tags;
 *   - omnivoice.utils.duration.RuleDurationEstimator.
 *
 * The pre-tokenizer regex, hand-written as ordered alternatives (the first one that matches wins, with
 * Oniguruma's backtracking):
 *   1 (?i:'s|'t|'re|'ve|'m|'ll|'d)      2 [^\r\n\p{L}\p{N}]?\p{L}+      3 \p{N}
 *   4 " "?[^\s\p{L}\p{N}]+[\r\n]*        5 \s*[\r\n]+                    6 \s+(?!\S)        7 \s+
 * Every position matches some alternative (every code point is a letter, digit, space or "other"), so there is
 * no remainder.
 *
 * Memory: tables copied in pv_text_open (~100 KB of Unicode data and the hash table of the 151387 merges,
 * 2^18 x 16 B = 4 MiB, load factor 0.58);
 * each call allocates scratch proportional to the input (a few dozen bytes per code point) and frees it on exit.
 */
#define _GNU_SOURCE
#include "text.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* tok.ucd_prop bits (tools/tok_tensors.py) */
enum { P_DUR = 7, P_L = 8, P_N = 16, P_WS = 32, P_PYSPACE = 64, P_NFC = 128 };
enum { DUR_M = 1, DUR_PS = 2, DUR_Z = 3, DUR_N = 4 };
enum { W_LATIN, W_SPACE, W_MARK, W_PUNCT, W_DIGIT, W_CJK, W_DEFAULT };

#define NBLK (0x110000 / 256)
#define MAX_ADDED 64
#define MAX_NV 32

typedef struct {
    uint64_t key; /* left << 32 | right; UINT64_MAX = empty */
    int32_t rank, nid;
} merge_slot;

struct pv_text {
    int32_t ucd_idx[NBLK];
    uint8_t *prop, *ccc; /* [nblocks * 256] */
    int32_t *dec_cp, *dec_off, *dec_seq;
    int n_dec;
    int64_t *comp; /* [n_comp * 2]: key, composite */
    int n_comp;
    int32_t fold_cp[64];
    char fold_to[64];
    int n_fold;
    int32_t byte_id[256];
    merge_slot *mh;
    uint32_t mbits;
    int n_added;
    char *added[MAX_ADDED];
    int added_len[MAX_ADDED];
    int32_t added_id[MAX_ADDED];
    int n_nv;
    char *nv[MAX_NV];
    int nv_len[MAX_NV];
    double w[32];
    int wsp[7];
    int n_rng;
    int32_t *rng_end, *rng_w;
};

/* ------------------------------------------------------------------------------------------------------------ */
/* Opening                                                                                                      */
/* ------------------------------------------------------------------------------------------------------------ */
static const void *need(const pvf_file *f, const char *name, uint32_t dtype, size_t esz, size_t *n, char *err,
                        size_t errlen) {
    const pvf_tensor *t = pvf_find(f, name);
    if (!t) {
        snprintf(err, errlen, "tensor %s missing", name);
        return NULL;
    }
    if (t->dtype != dtype || t->nbytes % esz) {
        snprintf(err, errlen, "tensor %s has unexpected type", name);
        return NULL;
    }
    *n = t->nbytes / esz;
    return pvf_data(f, t);
}

static void *dup(const void *p, size_t nb) {
    void *q = malloc(nb ? nb : 1);
    if (q && nb) memcpy(q, p, nb);
    return q;
}

static inline uint32_t mhash(uint64_t k, uint32_t bits) {
    return (uint32_t)((k * 0x9E3779B97F4A7C15ull) >> (64 - bits));
}

static int split_strings(const uint8_t *b, size_t n, char **out, int *len, int max) {
    int k = 0;
    size_t s = 0;
    for (size_t i = 0; i < n; i++)
        if (!b[i]) {
            if (k == max) return -1;
            out[k] = dup(b + s, i - s + 1);
            if (!out[k]) return -1;
            len[k++] = (int)(i - s);
            s = i + 1;
        }
    return k;
}

pv_text *pv_text_open(const pvf_file *f, char *err, size_t errlen) {
    pv_text *t = calloc(1, sizeof *t);
    if (!t) {
        snprintf(err, errlen, "out of memory");
        return NULL;
    }
    size_t n, nb, m;
    const void *p;
#define NEED(var, name, dt, ty)                                                                                    \
    if (!(var = (const ty *)need(f, name, dt, sizeof(ty), &n, err, errlen))) goto fail;
    const int32_t *idx, *byte_id, *merges, *dec_cp, *dec_off, *dec_seq, *fold, *aid, *wsp, *rend, *rw;
    const uint8_t *prop, *ccc, *added, *nv;
    const int64_t *comp, *wbits;

    NEED(idx, "tok.ucd_idx", PVF_I32, int32_t);
    if (n != NBLK) goto bad;
    memcpy(t->ucd_idx, idx, sizeof t->ucd_idx);
    NEED(prop, "tok.ucd_prop", PVF_U8, uint8_t);
    nb = n;
    NEED(ccc, "tok.ucd_ccc", PVF_U8, uint8_t);
    if (n != nb || nb % 256) goto bad;
    for (int i = 0; i < NBLK; i++)
        if (idx[i] < 0 || (size_t)idx[i] >= nb / 256) goto bad;
    t->prop = dup(prop, nb);
    t->ccc = dup(ccc, nb);

    NEED(dec_cp, "tok.dec_cp", PVF_I32, int32_t);
    t->n_dec = (int)n;
    NEED(dec_off, "tok.dec_off", PVF_I32, int32_t);
    if (n != (size_t)t->n_dec + 1) goto bad;
    NEED(dec_seq, "tok.dec_seq", PVF_I32, int32_t);
    if (dec_off[0] != 0 || (size_t)dec_off[t->n_dec] != n) goto bad;
    t->dec_cp = dup(dec_cp, (size_t)t->n_dec * 4);
    t->dec_off = dup(dec_off, ((size_t)t->n_dec + 1) * 4);
    t->dec_seq = dup(dec_seq, n * 4);
    NEED(comp, "tok.comp", PVF_I64, int64_t);
    if (n % 2) goto bad;
    t->n_comp = (int)(n / 2);
    t->comp = dup(comp, n * 8);

    NEED(fold, "tok.fold", PVF_I32, int32_t);
    if (n % 2 || n / 2 > 64) goto bad;
    t->n_fold = (int)(n / 2);
    for (int i = 0; i < t->n_fold; i++) {
        t->fold_cp[i] = fold[2 * i];
        t->fold_to[i] = (char)fold[2 * i + 1];
    }

    NEED(byte_id, "tok.byte_id", PVF_I32, int32_t);
    if (n != 256) goto bad;
    memcpy(t->byte_id, byte_id, sizeof t->byte_id);

    NEED(merges, "tok.merges", PVF_I32, int32_t);
    if (n % 3) goto bad;
    m = n / 3;
    t->mbits = 1;
    while ((1ull << t->mbits) < m + m / 2 + 1) t->mbits++;
    t->mh = malloc(sizeof(merge_slot) << t->mbits);
    if (!t->mh) goto oom;
    memset(t->mh, 0xff, sizeof(merge_slot) << t->mbits);
    for (size_t i = 0; i < m; i++) {
        const uint64_t k = (uint64_t)(uint32_t)merges[3 * i] << 32 | (uint32_t)merges[3 * i + 1];
        const uint32_t mask = (1u << t->mbits) - 1;
        uint32_t h = mhash(k, t->mbits);
        while (t->mh[h].key != UINT64_MAX && t->mh[h].key != k) h = (h + 1) & mask;
        /* duplicate pair: HF's HashMap keeps the last one */
        t->mh[h] = (merge_slot){k, (int32_t)i, merges[3 * i + 2]};
    }

    NEED(added, "tok.added", PVF_U8, uint8_t);
    t->n_added = split_strings(added, n, t->added, t->added_len, MAX_ADDED);
    NEED(aid, "tok.added_id", PVF_I32, int32_t);
    if (t->n_added < 0 || n != (size_t)t->n_added) goto bad;
    memcpy(t->added_id, aid, n * 4);
    NEED(nv, "tok.nonverbal", PVF_U8, uint8_t);
    t->n_nv = split_strings(nv, n, t->nv, t->nv_len, MAX_NV);
    if (t->n_nv < 0) goto bad;

    NEED(wbits, "dur.weights", PVF_I64, int64_t);
    if (n > 32) goto bad;
    const size_t nw = n;
    memcpy(t->w, wbits, n * 8); /* bits of the doubles */
    NEED(wsp, "dur.special", PVF_I32, int32_t);
    if (n != 7) goto bad;
    for (int i = 0; i < 7; i++) {
        if (wsp[i] < 0 || (size_t)wsp[i] >= nw) goto bad;
        t->wsp[i] = wsp[i];
    }
    NEED(rend, "dur.rng_end", PVF_I32, int32_t);
    t->n_rng = (int)n;
    NEED(rw, "dur.rng_w", PVF_I32, int32_t);
    if (n != (size_t)t->n_rng) goto bad;
    for (size_t i = 0; i < n; i++)
        if (rw[i] < 0 || (size_t)rw[i] >= nw) goto bad;
    t->rng_end = dup(rend, n * 4);
    t->rng_w = dup(rw, n * 4);
    (void)p;
    if (!t->prop || !t->ccc || !t->dec_cp || !t->dec_off || !t->dec_seq || !t->comp || !t->rng_end || !t->rng_w)
        goto oom;
    return t;
#undef NEED
bad:
    snprintf(err, errlen, "inconsistent text tables in the .pvf");
    goto fail;
oom:
    snprintf(err, errlen, "out of memory");
fail:
    pv_text_close(t);
    return NULL;
}

void pv_text_close(pv_text *t) {
    if (!t) return;
    free(t->prop);
    free(t->ccc);
    free(t->dec_cp);
    free(t->dec_off);
    free(t->dec_seq);
    free(t->comp);
    free(t->mh);
    for (int i = 0; i < t->n_added; i++) free(t->added[i]);
    for (int i = 0; i < t->n_nv; i++) free(t->nv[i]);
    free(t->rng_end);
    free(t->rng_w);
    free(t);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Utilities                                                                                                    */
/* ------------------------------------------------------------------------------------------------------------ */
static inline unsigned prop(const pv_text *t, uint32_t c) {
    return t->prop[(size_t)t->ucd_idx[c >> 8] * 256 + (c & 255)];
}
static inline unsigned cccof(const pv_text *t, uint32_t c) {
    return t->ccc[(size_t)t->ucd_idx[c >> 8] * 256 + (c & 255)];
}

/* Strict UTF-8 (the same that Python's codec accepts): returns the number of code points or -1. out may be NULL. */
static int utf8_decode(const char *s, uint32_t *out) {
    const unsigned char *p = (const unsigned char *)s;
    int n = 0;
    while (*p) {
        uint32_t c = *p;
        int k;
        if (c < 0x80) {
            k = 0;
        } else if (c >= 0xC2 && c <= 0xDF) {
            c &= 0x1F;
            k = 1;
        } else if (c >= 0xE0 && c <= 0xEF) {
            c &= 0x0F;
            k = 2;
        } else if (c >= 0xF0 && c <= 0xF4) {
            c &= 0x07;
            k = 3;
        } else {
            return -1;
        }
        const unsigned char lead = *p++;
        for (int i = 0; i < k; i++, p++) {
            if ((*p & 0xC0) != 0x80) return -1; /* includes the \0 of truncated text */
            if (i == 0 && ((lead == 0xE0 && *p < 0xA0) || (lead == 0xED && *p > 0x9F) ||
                           (lead == 0xF0 && *p < 0x90) || (lead == 0xF4 && *p > 0x8F)))
                return -1;
            c = c << 6 | (*p & 0x3F);
        }
        if (out) out[n] = c;
        n++;
    }
    return n;
}

static int utf8_encode(uint32_t c, unsigned char *o) {
    if (c < 0x80) {
        o[0] = (unsigned char)c;
        return 1;
    }
    if (c < 0x800) {
        o[0] = (unsigned char)(0xC0 | c >> 6);
        o[1] = (unsigned char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        o[0] = (unsigned char)(0xE0 | c >> 12);
        o[1] = (unsigned char)(0x80 | (c >> 6 & 0x3F));
        o[2] = (unsigned char)(0x80 | (c & 0x3F));
        return 3;
    }
    o[0] = (unsigned char)(0xF0 | c >> 18);
    o[1] = (unsigned char)(0x80 | (c >> 12 & 0x3F));
    o[2] = (unsigned char)(0x80 | (c >> 6 & 0x3F));
    o[3] = (unsigned char)(0x80 | (c & 0x3F));
    return 4;
}

/* scratch for one call: grows on demand, freed at the end */
typedef struct {
    uint32_t *nfc, *dec;
    uint8_t *dccc;
    size_t cap_nfc;
    unsigned char *bytes;
    int32_t *sid, *sprev, *snext, *slen;
    size_t cap_sym;
    int32_t (*heap)[3];
    size_t cap_heap;
    int32_t *ids; /* output */
    int cap, n;
    int fail; /* out of memory or invalid input */
} work;

static void work_free(work *w) {
    free(w->nfc);
    free(w->dec);
    free(w->dccc);
    free(w->bytes);
    free(w->sid);
    free(w->sprev);
    free(w->snext);
    free(w->slen);
    free(w->heap);
}

static int grow(void **p, size_t *cap, size_t need, size_t esz) {
    if (need <= *cap) return 0;
    size_t c = *cap ? *cap : 64;
    while (c < need) c *= 2;
    void *q = realloc(*p, c * esz);
    if (!q) return -1;
    *p = q;
    *cap = c;
    return 0;
}

static inline void emit(work *w, int32_t id) {
    if (w->n < w->cap) w->ids[w->n] = id;
    w->n++;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* NFC                                                                                                          */
/* ------------------------------------------------------------------------------------------------------------ */
enum { SB = 0xAC00, LB = 0x1100, VB = 0x1161, TB = 0x11A7, LC = 19, VC = 21, TC = 28, NC = VC * TC, SC = LC * NC };

static const int32_t *decomp(const pv_text *t, uint32_t c, int *len) {
    int lo = 0, hi = t->n_dec;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if ((uint32_t)t->dec_cp[mid] < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < t->n_dec && (uint32_t)t->dec_cp[lo] == c) {
        *len = t->dec_off[lo + 1] - t->dec_off[lo];
        return t->dec_seq + t->dec_off[lo];
    }
    return NULL;
}

static uint32_t compose(const pv_text *t, uint32_t a, uint32_t b) {
    if (a - LB < LC && b - VB < VC) return SB + ((a - LB) * VC + (b - VB)) * TC;
    if (a - SB < SC && (a - SB) % TC == 0 && b - TB - 1 < TC - 1) return a + (b - TB);
    const int64_t k = (int64_t)a << 21 | b;
    int lo = 0, hi = t->n_comp;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (t->comp[2 * mid] < k)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo < t->n_comp && t->comp[2 * lo] == k ? (uint32_t)t->comp[2 * lo + 1] : 0;
}

/* NFC of s[0..n) -> *out (or s itself, if nothing can change). Returns the new length or -1. */
static int nfc(const pv_text *t, const uint32_t *s, int n, const uint32_t **out, work *w) {
    int i = 0;
    while (i < n && !(prop(t, s[i]) & P_NFC)) i++;
    if (i == n) {
        *out = s;
        return n;
    }
    size_t cap = (size_t)n * 4 + 4, c2 = w->cap_nfc;
    if (grow((void **)&w->dec, &c2, cap, 4)) return -1;
    c2 = w->cap_nfc;
    if (grow((void **)&w->dccc, &c2, cap, 1)) return -1;
    if (grow((void **)&w->nfc, &w->cap_nfc, cap, 4)) return -1;
    uint32_t *d = w->dec;
    uint8_t *k = w->dccc;
    int m = 0;
    /* full canonical decomposition */
    for (int j = 0; j < n; j++) {
        const uint32_t c = s[j];
        int len;
        const int32_t *q;
        if (c - SB < SC) {
            const uint32_t si = c - SB;
            d[m++] = LB + si / NC;
            d[m++] = VB + si % NC / TC;
            if (si % TC) d[m++] = TB + si % TC;
        } else if ((prop(t, c) & P_NFC) && (q = decomp(t, c, &len))) {
            for (int x = 0; x < len; x++) d[m++] = (uint32_t)q[x];
        } else {
            d[m++] = c;
        }
    }
    /* canonical ordering: stable sort of the runs with class != 0 */
    for (int j = 0; j < m; j++) k[j] = (uint8_t)cccof(t, d[j]);
    for (int j = 1; j < m; j++) {
        if (!k[j]) continue;
        const uint32_t c = d[j];
        const uint8_t cc = k[j];
        int x = j;
        while (x > 0 && k[x - 1] > cc) {
            d[x] = d[x - 1];
            k[x] = k[x - 1];
            x--;
        }
        d[x] = c;
        k[x] = cc;
    }
    /* canonical composition */
    uint32_t *o = w->nfc;
    int on = 0, starter = -1;
    unsigned last = 0;
    for (int j = 0; j < m; j++) {
        const uint32_t c = d[j];
        const unsigned cc = k[j];
        if (starter >= 0 && (on - 1 == starter || (last != 0 && last < cc))) {
            const uint32_t r = compose(t, o[starter], c);
            if (r) {
                o[starter] = r;
                continue;
            }
        }
        if (!cc) starter = on;
        last = cc;
        o[on++] = c;
    }
    *out = o;
    return on;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* BPE                                                                                                          */
/* ------------------------------------------------------------------------------------------------------------ */
static inline const merge_slot *merge_find(const pv_text *t, int32_t a, int32_t b) {
    const uint64_t k = (uint64_t)(uint32_t)a << 32 | (uint32_t)b;
    const uint32_t mask = (1u << t->mbits) - 1;
    uint32_t h = mhash(k, t->mbits);
    for (;;) {
        const merge_slot *s = &t->mh[h];
        if (s->key == k) return s;
        if (s->key == UINT64_MAX) return NULL;
        h = (h + 1) & mask;
    }
}

/* min-heap by (rank, pos): the Ord of Merge in word.rs */
static inline int hless(const int32_t *a, const int32_t *b) {
    return a[0] != b[0] ? a[0] < b[0] : a[1] < b[1];
}
static void hpush(int32_t (*h)[3], int *n, int32_t rank, int32_t pos, int32_t nid) {
    int i = (*n)++;
    const int32_t e[3] = {rank, pos, nid};
    while (i > 0) {
        const int p = (i - 1) / 2;
        if (!hless(e, h[p])) break;
        memcpy(h[i], h[p], sizeof h[i]);
        i = p;
    }
    memcpy(h[i], e, sizeof e);
}
static void hpop(int32_t (*h)[3], int *n, int32_t *top) {
    memcpy(top, h[0], 3 * sizeof(int32_t));
    const int m = --(*n);
    if (!m) return;
    int32_t e[3];
    memcpy(e, h[m], sizeof e);
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= m) break;
        if (c + 1 < m && hless(h[c + 1], h[c])) c++;
        if (!hless(h[c], e)) break;
        memcpy(h[i], h[c], sizeof h[i]);
        i = c;
    }
    memcpy(h[i], e, sizeof e);
}

static void bpe(const pv_text *t, const unsigned char *b, int n, work *w) {
    if (n == 1) {
        emit(w, t->byte_id[b[0]]);
        return;
    }
    size_t c = w->cap_sym;
    if (grow((void **)&w->sid, &c, (size_t)n, 4) || (c = w->cap_sym, grow((void **)&w->sprev, &c, (size_t)n, 4)) ||
        (c = w->cap_sym, grow((void **)&w->snext, &c, (size_t)n, 4)) ||
        grow((void **)&w->slen, &w->cap_sym, (size_t)n, 4) ||
        grow((void **)&w->heap, &w->cap_heap, (size_t)n * 3 + 3, sizeof *w->heap)) {
        w->fail = 1;
        return;
    }
    int32_t *id = w->sid, *prev = w->sprev, *next = w->snext, *len = w->slen;
    int32_t(*h)[3] = w->heap;
    int hn = 0;
    for (int i = 0; i < n; i++) {
        id[i] = t->byte_id[b[i]];
        prev[i] = i - 1;
        next[i] = i + 1 < n ? i + 1 : -1;
        len[i] = 1;
    }
    for (int i = 0; i + 1 < n; i++) {
        const merge_slot *m = merge_find(t, id[i], id[i + 1]);
        if (m) hpush(h, &hn, m->rank, i, m->nid);
    }
    while (hn) {
        int32_t top[3];
        hpop(h, &hn, top);
        const int pos = top[1];
        if (!len[pos] || next[pos] < 0) continue;
        const int r = next[pos];
        const merge_slot *m = merge_find(t, id[pos], id[r]);
        if (!m || m->nid != top[2]) continue; /* stale entry */
        id[pos] = top[2];
        len[pos] += len[r];
        len[r] = 0;
        next[pos] = next[r];
        if (next[r] >= 0) prev[next[r]] = pos;
        if (prev[pos] >= 0) {
            const merge_slot *q = merge_find(t, id[prev[pos]], id[pos]);
            if (q) hpush(h, &hn, q->rank, prev[pos], q->nid);
        }
        if (next[pos] >= 0) {
            const merge_slot *q = merge_find(t, id[pos], id[next[pos]]);
            if (q) hpush(h, &hn, q->rank, pos, q->nid);
        }
    }
    for (int i = 0; i < n; i++)
        if (len[i]) emit(w, id[i]);
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Pre-tokenizer (Qwen2 regex) and tokenization of a segment                                                    */
/* ------------------------------------------------------------------------------------------------------------ */
static inline int fold(const pv_text *t, uint32_t c) {
    if (c < 128) return (c >= 'A' && c <= 'Z') ? (int)(c + 32) : (int)c;
    for (int i = 0; i < t->n_fold; i++)
        if ((uint32_t)t->fold_cp[i] == c) return t->fold_to[i];
    return 0;
}

/* end of the piece that starts at i */
static int piece_end(const pv_text *t, const uint32_t *s, int n, int i) {
    const uint32_t c = s[i];
    const unsigned p = prop(t, c);
    /* 1: contractions (case-insensitive, with Unicode casefold: 'ſ matches 's) */
    if (c == '\'' && i + 1 < n) {
        const int a = fold(t, s[i + 1]);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if (i + 2 < n) {
            const int b = fold(t, s[i + 2]);
            if ((a == 'r' || a == 'v') && b == 'e') return i + 3;
            if (a == 'l' && b == 'l') return i + 3;
        }
    }
    /* 2: [^\r\n\p{L}\p{N}]?\p{L}+ */
    {
        int j = -1;
        if (p & P_L)
            j = i + 1;
        else if (!(p & P_N) && c != '\r' && c != '\n' && i + 1 < n && (prop(t, s[i + 1]) & P_L))
            j = i + 2;
        if (j >= 0) {
            while (j < n && (prop(t, s[j]) & P_L)) j++;
            return j;
        }
    }
    /* 3: \p{N} */
    if (p & P_N) return i + 1;
    /* 4: " "?[^\s\p{L}\p{N}]+[\r\n]* */
    {
        int j = i;
        if (c == ' ' && i + 1 < n && !(prop(t, s[i + 1]) & (P_L | P_N | P_WS))) j = i + 1;
        if (!(prop(t, s[j]) & (P_L | P_N | P_WS))) {
            while (j < n && !(prop(t, s[j]) & (P_L | P_N | P_WS))) j++;
            while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
            return j;
        }
    }
    /* from here on s[i] is \s */
    int e = i + 1, last_nl = (c == '\r' || c == '\n') ? i : -1;
    while (e < n && (prop(t, s[e]) & P_WS)) {
        if (s[e] == '\r' || s[e] == '\n') last_nl = e;
        e++;
    }
    /* 5: \s*[\r\n]+ (the greedy \s* backtracks to the last \r or \n of the run) */
    if (last_nl >= 0) return last_nl + 1;
    /* 6: \s+(?!\S) */
    if (e == n) return e;
    if (e - 1 > i) return e - 1;
    /* 7: \s+ */
    return e;
}

/* segment without added tokens: NFC -> pieces -> bytes -> BPE */
static void tok_plain(const pv_text *t, const uint32_t *s0, int n0, work *w) {
    if (n0 <= 0 || w->fail) return;
    const uint32_t *s;
    const int n = nfc(t, s0, n0, &s, w);
    if (n < 0) {
        w->fail = 1;
        return;
    }
    size_t cb = 0;
    int i = 0;
    while (i < n) {
        const int e = piece_end(t, s, n, i);
        if (grow((void **)&w->bytes, &cb, (size_t)(e - i) * 4, 1)) {
            w->fail = 1;
            return;
        }
        int nb = 0;
        for (int j = i; j < e; j++) nb += utf8_encode(s[j], w->bytes + nb);
        bpe(t, w->bytes, nb, w);
        i = e;
    }
    free(w->bytes);
    w->bytes = NULL;
}

/* full tokenizer over code points: splits off the added tokens (leftmost, longest) */
static void tok_cps(const pv_text *t, const uint32_t *s, int n, work *w) {
    int seg = 0;
    for (int i = 0; i < n;) {
        int best = -1, blen = 0;
        if (s[i] == '<')
            for (int k = 0; k < t->n_added; k++) {
                const int L = t->added_len[k];
                if (L <= blen || i + L > n) continue;
                int j = 0;
                while (j < L && s[i + j] == (unsigned char)t->added[k][j]) j++;
                if (j == L) {
                    best = k;
                    blen = L;
                }
            }
        if (best < 0) {
            i++;
            continue;
        }
        tok_plain(t, s + seg, i - seg, w);
        emit(w, t->added_id[best]);
        i += blen;
        seg = i;
    }
    tok_plain(t, s + seg, n - seg, w);
}

static uint32_t *decode_alloc(const char *s, int *n, int extra) {
    *n = utf8_decode(s, NULL);
    if (*n < 0) return NULL;
    uint32_t *c = malloc(((size_t)*n + (size_t)extra + 1) * 4);
    if (c) utf8_decode(s, c);
    return c;
}

int pv_tokenize(const pv_text *t, const char *utf8, int32_t *ids, int cap) {
    if (!t || !utf8) return -1;
    int n;
    uint32_t *s = decode_alloc(utf8, &n, 0);
    if (!s) return -1;
    work w = {0};
    w.ids = ids;
    w.cap = cap;
    tok_cps(t, s, n, &w);
    free(s);
    work_free(&w);
    return w.fail || w.n > cap ? -1 : w.n;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Conditioning sequence                                                                                        */
/* ------------------------------------------------------------------------------------------------------------ */
static inline int cjk(uint32_t c) { return c >= 0x4E00 && c <= 0x9FFF; }

/* Python's str.strip(): returns [a, b) */
static void pystrip(const pv_text *t, const uint32_t *s, int n, int *a, int *b) {
    int i = 0, j = n;
    while (i < j && (prop(t, s[i]) & P_PYSPACE)) i++;
    while (j > i && (prop(t, s[j - 1]) & P_PYSPACE)) j--;
    *a = i;
    *b = j;
}

/* _combine_text over code points, in place in s (fits: it only shrinks). Returns the length. */
static int combine(const pv_text *t, uint32_t *s, int n) {
    int m = 0;
    /* re.sub(r"[\r\n]+", "") and the fullwidth parentheses */
    for (int i = 0; i < n; i++) {
        uint32_t c = s[i];
        if (c == '\r' || c == '\n') continue;
        if (c == 0xFF08) c = '(';
        if (c == 0xFF09) c = ')';
        s[m++] = c;
    }
    /* re.sub(r"[ \t]+", " ") */
    n = m;
    m = 0;
    for (int i = 0; i < n;) {
        if (s[i] == ' ' || s[i] == '\t') {
            while (i < n && (s[i] == ' ' || s[i] == '\t')) i++;
            s[m++] = ' ';
        } else {
            s[m++] = s[i++];
        }
    }
    /* (?<=[\u4e00-\u9fff])\s+|\s+(?=[\u4e00-\u9fff]): each maximal run of \s (str.isspace) is dropped if the
     * preceding or the following code point (in the text before this substitution) is CJK */
    n = m;
    m = 0;
    for (int i = 0; i < n;) {
        if (prop(t, s[i]) & P_PYSPACE) {
            int j = i;
            while (j < n && (prop(t, s[j]) & P_PYSPACE)) j++;
            const int drop = (i > 0 && cjk(s[i - 1])) || (j < n && cjk(s[j]));
            if (!drop)
                for (int x = i; x < j; x++) s[m++] = s[x];
            i = j;
        } else {
            s[m++] = s[i++];
        }
    }
    return m;
}

/* length of the non-verbal tag "[name]" at s[i..], or 0 */
static int nonverbal_at(const pv_text *t, const uint32_t *s, int n, int i) {
    if (s[i] != '[') return 0;
    for (int k = 0; k < t->n_nv; k++) {
        const int L = t->nv_len[k];
        if (i + L + 2 > n || s[i + L + 1] != ']') continue;
        int j = 0;
        while (j < L && s[i + 1 + j] == (unsigned char)t->nv[k][j]) j++;
        if (j == L) return L + 2;
    }
    return 0;
}

static int append_ascii(uint32_t *d, int n, const char *a) {
    while (*a) d[n++] = (unsigned char)*a++;
    return n;
}

int pv_build_prompt(const pv_text *t, const char *lang, const char *ref_text, const char *text, int denoise,
                    int32_t *ids, int cap) {
    if (!t || !text) return -1;
    if (!lang || !*lang) lang = "None";
    const int has_ref = ref_text && *ref_text;
    const int nl = utf8_decode(lang, NULL), nt = utf8_decode(text, NULL), nr = has_ref ? utf8_decode(ref_text, NULL) : 0;
    if (nl < 0 || nt < 0 || nr < 0) return -1;
    const size_t need = (size_t)nl + (size_t)nt + (size_t)nr + 128;
    uint32_t *buf = malloc(need * 4);
    if (!buf) return -1;
    work w = {0};
    w.ids = ids;
    w.cap = cap;

    /* style */
    int m = 0;
    if (denoise) m = append_ascii(buf, m, "<|denoise|>");
    m = append_ascii(buf, m, "<|lang_start|>");
    m += utf8_decode(lang, buf + m);
    m = append_ascii(buf, m, "<|lang_end|><|instruct_start|>None<|instruct_end|>");
    tok_cps(t, buf, m, &w);

    /* <|text_start|> + _combine_text(ref_text, text) + <|text_end|> */
    m = append_ascii(buf, 0, "<|text_start|>");
    const int body = m;
    int a, b;
    if (has_ref) {
        uint32_t *r = buf + m;
        utf8_decode(ref_text, r);
        pystrip(t, r, nr, &a, &b);
        memmove(r, r + a, (size_t)(b - a) * 4);
        m += b - a;
        buf[m++] = ' ';
    }
    uint32_t *x = buf + m;
    utf8_decode(text, x);
    pystrip(t, x, nt, &a, &b);
    memmove(x, x + a, (size_t)(b - a) * 4);
    m += b - a;
    m = body + combine(t, buf + body, m - body);
    m = append_ascii(buf, m, "<|text_end|>");

    /* non-verbal tags tokenized in isolation; the rest, segment by segment */
    int seg = 0;
    for (int i = 0; i < m;) {
        const int L = nonverbal_at(t, buf, m, i);
        if (!L) {
            i++;
            continue;
        }
        tok_cps(t, buf + seg, i - seg, &w);
        tok_cps(t, buf + i, L, &w);
        i += L;
        seg = i;
    }
    tok_cps(t, buf + seg, m - seg, &w);
    free(buf);
    work_free(&w);
    return w.fail || w.n > cap ? -1 : w.n;
}

/* ------------------------------------------------------------------------------------------------------------ */
/* Duration                                                                                                     */
/* ------------------------------------------------------------------------------------------------------------ */
static double char_weight(const pv_text *t, uint32_t c) {
    if ((c >= 65 && c <= 90) || (c >= 97 && c <= 122)) return t->w[t->wsp[W_LATIN]];
    if (c == 32) return t->w[t->wsp[W_SPACE]];
    if (c == 0x0640) return t->w[t->wsp[W_MARK]];
    switch (prop(t, c) & P_DUR) {
    case DUR_M: return t->w[t->wsp[W_MARK]];
    case DUR_PS: return t->w[t->wsp[W_PUNCT]];
    case DUR_Z: return t->w[t->wsp[W_SPACE]];
    case DUR_N: return t->w[t->wsp[W_DIGIT]];
    }
    /* bisect_left over the range ends */
    int lo = 0, hi = t->n_rng;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if ((uint32_t)t->rng_end[mid] < c)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo < t->n_rng) return t->w[t->rng_w[lo]];
    if (c > 0x20000) return t->w[t->wsp[W_CJK]];
    return t->w[t->wsp[W_DEFAULT]];
}

/* Python 3.11 sum(): double sum from left to right */
static int total_weight(const pv_text *t, const char *s, double *out) {
    const unsigned char *p = (const unsigned char *)s;
    if (utf8_decode(s, NULL) < 0) return -1;
    double acc = 0.0;
    while (*p) {
        uint32_t c = *p;
        int k = c < 0x80 ? 0 : c < 0xE0 ? 1 : c < 0xF0 ? 2 : 3;
        if (k) c &= 0x3F >> k;
        p++;
        for (int i = 0; i < k; i++) c = c << 6 | (*p++ & 0x3F);
        acc += char_weight(t, c);
    }
    *out = acc;
    return 0;
}

double pv_estimate_duration(const pv_text *t, const char *text, const char *ref_text, int n_ref_tokens) {
    if (!t || !text) return -1.0;
    double tw;
    if (total_weight(t, text, &tw)) return -1.0;
    if (n_ref_tokens <= 0 || !ref_text || !*ref_text) return 0.0;
    double rw;
    if (total_weight(t, ref_text, &rw)) return -1.0;
    if (rw == 0) return 0.0;
    const double speed = rw / (double)n_ref_tokens;
    const double est = tw / speed;
    const double low = 50.0, alpha = 1.0 / 3.0;
    if (est < low) return low * pow(est / low, alpha);
    return est;
}
