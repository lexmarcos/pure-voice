/* OmniVoice post-processing (remove_silence via pydub, volume, fade+pad) and WAV I/O.
 * Exact references (bench venv): omnivoice/models/omnivoice.py:_post_process_audio,
 * omnivoice/utils/audio.py, pydub/silence.py, pydub/audio_segment.py, audioop.rms from CPython 3.11,
 * numpy 2.x (NEP 50: a python float scalar with a float32 array operates in float32; linspace in float64
 * converted to float32) and libsndfile 1.2.2 (f2les_clip_array, read from the binary).
 *
 * pydub model used here: an AudioSegment is an int16 buffer of n frames; len() in ms is
 * round-half-even(1000 * n / sr); the slice [a:b] in ms clamps a and b to len, converts each to a frame
 * with int(ms * (sr / 1000.0)), takes the available data and, if len was rounded up, pads with
 * zeros up to the expected size (only if the slice has any data). audioop's rms is
 * (unsigned)sqrt(sum_of_squares / count), with the sum in double — exact here, because all
 * partial sums are integers < 2^53; hence int64 prefix sums give the same value. */
#include "post.h"

#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__FAST_MATH__)
#error "post.c requires strict IEEE floating point: compile without -ffast-math"
#endif

/* -50 dBFS: db_to_float(-50) * 32768 = 103.6..., and 20*log10(rms/32768) < -50 also holds
   exactly for rms <= 103 (verified in Python for 100..106). rms is an integer in both tests. */
#define SIL_RMS_MAX 103u
#define MID_SIL_MS 500 /* split_on_silence's min_silence_len and keep_silence */
#define SEEK_MS 10     /* split_on_silence's seek_step */
#define CHUNK_MS 10    /* detect_leading_silence's chunk_size */
#define LEAD_MS 100
#define TRAIL_MS 100

/* Barrier against FMA contraction (mul + add must be rounded in two steps, as in numpy). */
static inline double opaque(double x) {
    __asm__ volatile("" : "+x"(x));
    return x;
}

static inline long lmin(long a, long b) { return a < b ? a : b; }
static inline long lmax(long a, long b) { return a > b ? a : b; }
static inline long floordiv2(long a) { return a >= 0 ? a / 2 : -((-a + 1) / 2); }

/* len(AudioSegment) = round(1000 * (frames / frame_rate)); Python's round = round half to even. */
static inline long seg_len_ms(long n, int sr) { return (long)rint(1000.0 * ((double)n / (double)sr)); }
/* _parse_position: int(ms * (frame_rate / 1000.0)), truncating. */
static inline long ms_to_frame(long ms, int sr) { return (long)((double)ms * ((double)sr / 1000.0)); }

/* Slice [ms_a:ms_b] of an n-frame segment: data src[lo:hi] followed by pad zeros. */
typedef struct {
    long lo, hi, pad;
} slice_t;

static slice_t seg_slice(long n, int sr, long len_ms, long ms_a, long ms_b) {
    long a = ms_to_frame(lmin(ms_a, len_ms), sr), b = ms_to_frame(lmin(ms_b, len_ms), sr);
    slice_t s;
    s.lo = lmin(a, n);
    s.hi = lmax(lmin(b, n), s.lo);
    long missing = (b - a) - (s.hi - s.lo);
    /* audioop.mul(data[:2], 2, 0) * missing: with no data at all, the "silence" is empty too. */
    s.pad = (s.hi > s.lo && missing > 0) ? missing : 0;
    return s;
}


static inline unsigned rms_of(int64_t sumsq, long count) {
    return count > 0 ? (unsigned)sqrt((double)sumsq / (double)count) : 0u;
}

/* (audio * 32768.0).clip(-32768, 32767).astype(np.int16): float32, saturate, truncate toward zero.
   NaN: numpy gives 0 (casting NaN in C would be undefined). Branchless, so it vectorizes. */
static inline int32_t to_i16(float x) {
    float v = x * 32768.0f;
    v = v == v ? v : 0.0f;
    v = v < -32768.0f ? -32768.0f : v;
    v = v > 32767.0f ? 32767.0f : v;
    return (int32_t)v;
}

#ifdef __AVX2__
static inline __m256i to_i16_x8(__m256 x) {
    __m256 v = _mm256_mul_ps(x, _mm256_set1_ps(32768.0f));
    v = _mm256_and_ps(v, _mm256_cmp_ps(v, v, _CMP_ORD_Q)); /* NaN -> 0 */
    v = _mm256_max_ps(v, _mm256_set1_ps(-32768.0f));
    v = _mm256_min_ps(v, _mm256_set1_ps(32767.0f));
    return _mm256_cvttps_epi32(v);
}
#endif

/* sum of squares of int16(in[lo:hi]); integer, so the order does not matter */
static int64_t sumsq_in(const float *in, long lo, long hi) {
    int64_t acc = 0;
    long i = lo;
#ifdef __AVX2__
    __m256i a = _mm256_setzero_si256();
    for (; i + 8 <= hi; i += 8) {
        __m256i q = to_i16_x8(_mm256_loadu_ps(in + i));
        __m256i s = _mm256_mullo_epi32(q, q); /* <= 2^30 */
        a = _mm256_add_epi64(a, _mm256_cvtepu32_epi64(_mm256_castsi256_si128(s)));
        a = _mm256_add_epi64(a, _mm256_cvtepu32_epi64(_mm256_extracti128_si256(s, 1)));
    }
    int64_t t[4];
    _mm256_storeu_si256((__m256i *)t, a);
    acc = t[0] + t[1] + t[2] + t[3];
#endif
    for (; i < hi; i++) {
        int32_t v = to_i16(in[i]);
        acc += v * v;
    }
    return acc;
}

/* dst[i] = int16(src[i]) / 32768 (audiosegment_to_numpy; division by 2^15 is exact as a product);
   returns max |int16|, which gives the exact peak of np.abs(audio).max(). */
static int32_t conv_range(const float *src, float *dst, long m) {
    int32_t mx = 0;
    long i = 0;
#ifdef __AVX2__
    __m256i vm = _mm256_setzero_si256();
    for (; i + 8 <= m; i += 8) {
        __m256i q = to_i16_x8(_mm256_loadu_ps(src + i));
        vm = _mm256_max_epi32(vm, _mm256_abs_epi32(q));
        _mm256_storeu_ps(dst + i, _mm256_mul_ps(_mm256_cvtepi32_ps(q), _mm256_set1_ps(1.0f / 32768.0f)));
    }
    int32_t t[8];
    _mm256_storeu_si256((__m256i *)t, vm);
    for (int j = 0; j < 8; j++) mx = t[j] > mx ? t[j] : mx;
#endif
    for (; i < m; i++) {
        int32_t v = to_i16(src[i]);
        dst[i] = (float)v / 32768.0f;
        v = v < 0 ? -v : v;
        mx = v > mx ? v : mx;
    }
    return mx;
}

/* The audio after split_on_silence is never materialized: it is the concatenation of pieces of the
   input, each = data in[lo:hi] (converted to int16) followed by pad zeros, starting at
   position off of the virtual sequence V. */
typedef struct {
    long lo, hi, pad, off;
} piece_t;

typedef struct {
    const float *in;
    const piece_t *p;
    long np;
} vseq_t;

/* sum of squares of V[a:b) */
static int64_t v_sumsq(const vseq_t *v, long a, long b) {
    long k0 = 0, k1 = v->np; /* first piece that ends after a */
    while (k0 < k1) {
        long m = (k0 + k1) / 2;
        const piece_t *p = &v->p[m];
        if (p->off + (p->hi - p->lo) + p->pad <= a)
            k0 = m + 1;
        else
            k1 = m;
    }
    int64_t acc = 0;
    for (long k = k0; k < v->np && v->p[k].off < b; k++) {
        const piece_t *p = &v->p[k];
        long d0 = p->off, x0 = lmax(a, d0), x1 = lmin(b, d0 + (p->hi - p->lo));
        if (x0 < x1) acc += sumsq_in(v->in, p->lo + (x0 - d0), p->lo + (x1 - d0));
    }
    return acc;
}

/* View over V: direct, or R = reverse(V[lo1:hi1] + pad1 zeros) = pad1 zeros + V[lo1:hi1] reversed. */
typedef struct {
    const vseq_t *v;
    int rev;
    long pad1, hi1;
} view_t;

static int64_t view_sumsq(const view_t *w, long a, long b) {
    if (!w->rev) return v_sumsq(w->v, a, b);
    a = lmax(a, w->pad1); /* R[j] = V[hi1 - 1 - (j - pad1)] for j >= pad1 */
    return a < b ? v_sumsq(w->v, w->hi1 - b + w->pad1, w->hi1 - a + w->pad1) : 0;
}

/* detect_leading_silence(sound, -50, chunk_size=10) over an n-frame view. */
static long leading_silence_ms(const view_t *w, long n, int sr) {
    long len = seg_len_ms(n, sr), t = 0;
    for (;;) {
        slice_t c = seg_slice(n, sr, len, t, t + CHUNK_MS);
        unsigned r = rms_of(view_sumsq(w, c.lo, c.hi), c.hi - c.lo + c.pad);
        if (!(r <= SIL_RMS_MAX && t < len)) break;
        t += CHUNK_MS;
    }
    return lmin(t, len);
}

/* split_on_silence(min_silence_len=500, -50, keep_silence=500, seek_step=10): returns the pieces
   (malloc) in *pc and their count in *np; -1 on allocation failure. */
static int split_pieces(const float *in, long n, int sr, piece_t **pc, long *np) {
    const long msl = MID_SIL_MS, step = SEEK_MS, keep = MID_SIL_MS;
    long len = seg_len_ms(n, sr);
    long cap = len / step + 4; /* bound on the number of ranges */
    long *sil = malloc(sizeof(long) * 2 * (size_t)cap), *rng = malloc(sizeof(long) * 2 * (size_t)cap);
    int64_t *q = NULL;
    piece_t *p = NULL;
    long nsil = 0, nrng = 0;
    int ret = -1;
    if (!sil || !rng) goto done;

    /* detect_silence */
    if (len >= msl) {
        /* q[m] = sum of squares of frames [0, min(frame(m), n)): the slices in 1 ms steps */
        q = malloc(sizeof(int64_t) * (size_t)(len + 1));
        if (!q) goto done;
        int64_t acc = 0;
        long f = 0;
        for (long m = 0; m <= len; m++) {
            long e = lmin(ms_to_frame(m, sr), n);
            if (e > f) acc += sumsq_in(in, f, e), f = e;
            q[m] = acc;
        }
        long last = len - msl, prev = 0, cur = 0;
        int have = 0;
        /* range(0, last + 1, step), plus last when last % step (itertools.chain) */
        long nst = last / step + 1 + (last % step ? 1 : 0);
        for (long k = 0; k < nst; k++) {
            long i = k * step <= last ? k * step : last;
            slice_t sl = seg_slice(n, sr, len, i, i + msl); /* i + msl <= len: boundaries = those of q */
            if (rms_of(q[i + msl] - q[i], sl.hi - sl.lo + sl.pad) <= SIL_RMS_MAX) {
                if (!have) {
                    have = 1;
                    cur = prev = i;
                } else {
                    int continuous = (i == prev + step);
                    int has_gap = i > prev + msl;
                    if (!continuous && has_gap) {
                        sil[2 * nsil] = cur, sil[2 * nsil + 1] = prev + msl, nsil++;
                        cur = i;
                    }
                    prev = i;
                }
            }
        }
        if (have) sil[2 * nsil] = cur, sil[2 * nsil + 1] = prev + msl, nsil++;
    }

    /* detect_nonsilent */
    if (nsil == 0) {
        rng[0] = 0, rng[1] = len, nrng = 1;
    } else if (!(sil[0] == 0 && sil[1] == len)) {
        long prev_end = 0;
        for (long r = 0; r < nsil; r++) {
            rng[2 * nrng] = prev_end, rng[2 * nrng + 1] = sil[2 * r], nrng++;
            prev_end = sil[2 * r + 1];
        }
        if (sil[2 * nsil - 1] != len) rng[2 * nrng] = prev_end, rng[2 * nrng + 1] = len, nrng++;
        if (rng[0] == 0 && rng[1] == 0) {
            memmove(rng, rng + 2, sizeof(long) * 2 * (size_t)(nrng - 1));
            nrng--;
        }
    }

    /* keep_silence and overlap resolution (pairwise, in order) */
    for (long r = 0; r < nrng; r++) rng[2 * r] -= keep, rng[2 * r + 1] += keep;
    for (long r = 0; r + 1 < nrng; r++) {
        long last_end = rng[2 * r + 1], next_start = rng[2 * r + 2];
        if (next_start < last_end) {
            rng[2 * r + 1] = floordiv2(last_end + next_start);
            rng[2 * r + 2] = rng[2 * r + 1];
        }
    }
    /* audio_segment[max(start, 0) : min(end, len)], concatenated */
    p = malloc(sizeof(piece_t) * (size_t)(nrng > 0 ? nrng : 1));
    if (!p) goto done;
    long off = 0;
    for (long r = 0; r < nrng; r++) {
        slice_t sl = seg_slice(n, sr, len, lmax(rng[2 * r], 0), lmin(rng[2 * r + 1], len));
        p[r] = (piece_t){sl.lo, sl.hi, sl.pad, off};
        off += sl.hi - sl.lo + sl.pad;
    }
    *pc = p, *np = nrng, p = NULL;
    ret = 0;
done:
    free(sil);
    free(rng);
    free(q);
    free(p);
    return ret;
}

size_t pv_postprocess(const float *in, size_t n_, int sr, float ref_rms, float **out) {
    *out = NULL;
    piece_t *pc = NULL;
    long np = 0;
    if (split_pieces(in, (long)n_, sr, &pc, &np)) return 0;
    vseq_t v = {in, pc, np};
    long nw = np ? pc[np - 1].off + (pc[np - 1].hi - pc[np - 1].lo) + pc[np - 1].pad : 0;

    /* remove_silence_edges(lead 100, trail 100, -50):
       W = V[st:]          = V[s1.lo:s1.hi] + s1.pad zeros
       R = reverse(W)      = s1.pad zeros + V[s1.lo:s1.hi] reversed
       F = reverse(R[st2:]) = s2.pad zeros + R[s2.hi-1 .. s2.lo]  */
    view_t fw = {&v, 0, 0, 0};
    long len = seg_len_ms(nw, sr);
    slice_t s1 = seg_slice(nw, sr, len, lmax(0, leading_silence_ms(&fw, nw, sr) - LEAD_MS), len);
    long nb = s1.hi - s1.lo + s1.pad;
    view_t rv = {&v, 1, s1.pad, s1.hi};
    len = seg_len_ms(nb, sr);
    slice_t s2 = seg_slice(nb, sr, len, lmax(0, leading_silence_ms(&rv, nb, sr) - TRAIL_MS), len);
    /* R[j] with j >= s1.pad comes from V (in ascending order as j decreases); j < s1.pad are trailing zeros */
    long jlo = lmax(s2.lo, s1.pad), jhi = s2.hi, vs = 0, ve = 0;
    if (jlo < jhi) vs = s1.hi - jhi + s1.pad, ve = s1.hi - jlo + s1.pad;
    long zend = lmax(0, lmin(s2.hi, s1.pad) - s2.lo);
    long nf = s2.pad + (ve - vs) + zend;

    /* fade_and_pad_audio: empty audio is returned without padding */
    long fade = (long)(0.1 * (double)sr), pad = (long)(0.1 * (double)sr);
    long ntot = nf > 0 ? nf + 2 * pad : 0;
    float *y = malloc(sizeof(float) * (size_t)(ntot > 0 ? ntot : 1));
    if (!y || nf == 0) {
        /* nf == 0 with ref_rms None: Python raises ValueError (max of an empty array); here 0 samples */
        free(pc);
        *out = y;
        return 0;
    }
    float *x = y + pad;
    memset(y, 0, sizeof(float) * (size_t)(pad + s2.pad));
    /* V[vs:ve) -> float: int16 / 32768 (audiosegment_to_numpy) */
    long o = s2.pad;
    int32_t mx = 0;
    for (long k = 0; k < np && vs < ve; k++) {
        const piece_t *p = &pc[k];
        long d0 = p->off, d1 = d0 + (p->hi - p->lo), e1 = d1 + p->pad;
        if (e1 <= vs) continue;
        if (d0 >= ve) break;
        long a = lmax(vs, d0), b = lmin(ve, d1);
        if (a < b) {
            int32_t m = conv_range(in + p->lo + (a - d0), x + o, b - a);
            mx = m > mx ? m : mx;
            o += b - a;
        }
        for (long i = lmax(vs, d1); i < lmin(ve, e1); i++) x[o++] = 0.0f;
    }
    memset(x + o, 0, sizeof(float) * (size_t)(zend + pad));
    free(pc);

    /* volume: python float scalar with float32 array -> float32 operation (NEP 50) */
    if (!(ref_rms < 0.0f)) { /* NaN is neither None nor < 0.1: leave untouched, as in Python */
        if ((double)ref_rms < 0.1) {
            const float r = ref_rms, d = (float)0.1;
            for (long i = 0; i < nf; i++) x[i] = (x[i] * r) / d;
        }
    } else {
        float peak = (float)mx / 32768.0f; /* == np.abs(audio).max(), exact */
        if ((double)peak > 1e-6)
            for (long i = 0; i < nf; i++) x[i] = (x[i] / peak) * 0.5f;
    }

    /* fade: np.linspace(0, 1, k) and np.linspace(1, 0, k) in float64, converted to float32 */
    long k = lmin(fade, nf / 2);
    if (k > 0) {
        long div = k - 1;
        double sin_ = div > 0 ? 1.0 / (double)div : 0.0, sout = div > 0 ? -1.0 / (double)div : 0.0;
        for (long i = 0; i < k; i++) {
            float fi, fo;
            if (div > 0 && i == k - 1) {
                fi = 1.0f, fo = 0.0f; /* y[-1] = stop */
            } else if (div > 0) {
                fi = (float)(opaque((double)i * sin_) + 0.0);
                fo = (float)(opaque((double)i * sout) + 1.0);
            } else {
                fi = 0.0f, fo = 1.0f; /* k == 1: y = [0] * delta + start */
            }
            x[i] *= fi;
            x[nf - k + i] *= fo;
        }
    }
    *out = y;
    return (size_t)ntot;
}

/* ---------------------------------------------------------------------------------------------- */

static void put_u32(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)v, p[1] = (unsigned char)(v >> 8), p[2] = (unsigned char)(v >> 16),
    p[3] = (unsigned char)(v >> 24);
}
static void put_u16(unsigned char *p, unsigned v) { p[0] = (unsigned char)v, p[1] = (unsigned char)(v >> 8); }

/* libsndfile 1.2.2's f2les_clip_array with normalization (scale 0x80000000, output = int32 >> 16). */
static inline int16_t f2s_sndfile(float x) {
    float t = x * 2147483648.0f;
    if ((double)t >= 2147483647.0) return INT16_MAX;
    if (t <= -2147483648.0f) return INT16_MIN;
    int v = _mm_cvtss_si32(_mm_set_ss(t)); /* 32-bit lrintf: NaN -> INT32_MIN */
    return (int16_t)(v >> 16);
}

int pv_wav_write_pcm16(const char *path, const float *x, size_t n, int sr) {
    if (sr <= 0 || n > (0xFFFFFFFFu - 36u) / 2u) return -1;
    uint32_t bytes = (uint32_t)(n * 2);
    unsigned char h[44];
    memcpy(h, "RIFF", 4);
    put_u32(h + 4, 36u + bytes);
    memcpy(h + 8, "WAVEfmt ", 8);
    put_u32(h + 16, 16);
    put_u16(h + 20, 1); /* PCM */
    put_u16(h + 22, 1); /* mono */
    put_u32(h + 24, (uint32_t)sr);
    put_u32(h + 28, (uint32_t)sr * 2u);
    put_u16(h + 32, 2);
    put_u16(h + 34, 16);
    memcpy(h + 36, "data", 4);
    put_u32(h + 40, bytes);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(h, 1, 44, f) == 44;
    int16_t buf[4096];
    for (size_t i = 0; ok && i < n;) {
        size_t m = n - i < 4096 ? n - i : 4096;
        for (size_t j = 0; j < m; j++) buf[j] = f2s_sndfile(x[i + j]);
        ok = fwrite(buf, sizeof(int16_t), m, f) == m;
        i += m;
    }
    if (fclose(f)) ok = 0;
    return ok ? 0 : -1;
}

static uint32_t get_u32(const unsigned char *p) {
    return (uint32_t)p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}
static unsigned get_u16(const unsigned char *p) { return (unsigned)p[0] | (unsigned)p[1] << 8; }

long pv_wav_read(const char *path, float **out, int *sr) {
    *out = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    unsigned char h[12], ch[8], fmt[40];
    long res = -1;
    unsigned tag = 0, nch = 0, bits = 0;
    int have_fmt = 0;
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4)) goto done;
    while (fread(ch, 1, 8, f) == 8) {
        uint32_t sz = get_u32(ch + 4);
        if (!memcmp(ch, "fmt ", 4)) {
            if (sz < 16 || sz > sizeof fmt || fread(fmt, 1, sz, f) != sz) goto done;
            if (sz & 1) fseek(f, 1, SEEK_CUR);
            tag = get_u16(fmt), nch = get_u16(fmt + 2), bits = get_u16(fmt + 14);
            *sr = (int)get_u32(fmt + 4);
            if (tag == 0xFFFE && sz >= 26) tag = get_u16(fmt + 24); /* WAVE_FORMAT_EXTENSIBLE */
            have_fmt = 1;
        } else if (!memcmp(ch, "data", 4)) {
            if (!have_fmt || (nch != 1 && nch != 2)) goto done;
            int pcm16 = tag == 1 && bits == 16, f32 = tag == 3 && bits == 32;
            if (!pcm16 && !f32) goto done;
            size_t fw = (size_t)nch * (bits / 8), nfr = sz / fw;
            unsigned char *raw = malloc(nfr * fw + 1);
            float *y = malloc(sizeof(float) * (nfr ? nfr : 1));
            if (!raw || !y || fread(raw, 1, nfr * fw, f) != nfr * fw) {
                free(raw), free(y);
                goto done;
            }
            for (size_t i = 0; i < nfr; i++) {
                float c[2];
                for (unsigned k = 0; k < nch; k++) {
                    const unsigned char *p = raw + i * fw + k * (bits / 8);
                    if (pcm16) {
                        c[k] = (float)(int16_t)get_u16(p) * (1.0f / 32768.0f);
                    } else {
                        uint32_t u = get_u32(p);
                        memcpy(&c[k], &u, 4);
                    }
                }
                y[i] = nch == 2 ? (c[0] + c[1]) / 2.0f : c[0];
            }
            free(raw);
            *out = y;
            res = (long)nfr;
            goto done;
        } else {
            if (fseek(f, (long)sz + (sz & 1), SEEK_CUR)) goto done;
        }
    }
done:
    fclose(f);
    return res;
}
