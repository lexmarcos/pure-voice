/* Engine orchestration: weight loading, one MaskGIT step in a CUDA graph replayed through the last reveal, DAC decoder.
 *
 * One step: rows [0, Sc) are the conditional sequence and [Sc, Sc + T) the unconditional one (target only; HF's
 * generate pads it up to Sc with pads that only attend to themselves, which does not change the target positions).
 * The GEMMs pack both sequences together; attention handles them separately. The last layer only needs target
 * outputs after QKV. The residual stays in f32; the GEMM inputs are f16 in the f16 model.
 */
#define _GNU_SOURCE
#include "../include/purevoice.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "gemm.h"
#include "kernels.h"
#include "post.h"
#include "pvf.h"
#include "text.h"

#define NL 28
#define DAC_P 27 /* Snake buffer margin (rows): 3 * max dilation */
#define MAX_TXT 4096

typedef struct {
    const void *qkv, *o, *gu, *down;
    const float *in, *post, *qn, *kn;
} layer;

typedef struct {
    const float *a1, *b1, *a2, *b2, *w1, *w2;
} resunit;

struct pv_engine {
    pvf_file f;
    int f16, es; /* es: bytes per element of the GEMM inputs */
    cublasHandle_t blas; /* decoder (f32) */
    pv_gemm *lt;         /* backbone, with the benchmarked table (<model>.tune) */
    cudaStream_t st;
    void *wdev;
    size_t wbytes, *woff; /* woff[i]: offset of the file's tensor i in the GPU block */
    /* weights */
    const void *embed_host; /* mmap */
    const float *aemb, *norm, *inv;
    const void *heads;
    layer L[NL];
    const double *ts; /* sched.ts (65 x 65) on the host */
    const float *dac_tab, *dac_b0, *c1b, *dac_a, *c2w, *c2b, *c1w;
    const float *Ba[5], *Btb[5], *Btw[5];
    resunit RU[5][3];
    pv_text *text;
    /* step arena */
    int capM, capT, capR;
    float *h, *logits, *stat, *score, *rope;
    void *qkv, *gu, *xn, *Q, *K, *att, *act, *xf;
    int *tok, *pred, *codes, *sched, *step;
    /* decoder arena */
    int capDT;
    float *dx, *dy, *audio, *da;
};

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

#define CK(x)                                                                                                          \
    do {                                                                                                               \
        cudaError_t e_ = (x);                                                                                          \
        if (e_ != cudaSuccess) {                                                                                       \
            snprintf(err, errlen, "%s:%d: %s", __FILE__, __LINE__, cudaGetErrorString(e_));                            \
            return -1;                                                                                                 \
        }                                                                                                              \
    } while (0)

void pv_params_default(pv_params *p) {
    memset(p, 0, sizeof *p);
    p->num_step = 32;
    p->guidance = 2.0f;
    p->layer_penalty = 5.0f;
    p->position_temperature = 5.0f;
    p->speed = 1.0f;
    p->denoise = 1;
    p->postprocess = 1;
    p->lang = "pt";
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Loading                                                                                                          */
/* ---------------------------------------------------------------------------------------------------------------- */
static int skip_upload(const char *n) {
    return !strcmp(n, "embed") || !strcmp(n, "sched.ts") || !strncmp(n, "tok.", 4) || !strncmp(n, "dur.", 4) ||
           !strncmp(n, "arch.", 5);
}

static const void *W(pv_engine *e, const char *fmt, ...) {
    char name[64];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const pvf_tensor *t = pvf_find(&e->f, name);
    if (!t) {
        fprintf(stderr, "pure-voice: missing tensor: %s\n", name);
        return NULL;
    }
    return (const char *)e->wdev + e->woff[t - e->f.t];
}

pv_engine *pv_open(const char *path, char *err, size_t errlen) {
    pv_engine *e = calloc(1, sizeof *e);
    if (pvf_open(&e->f, path, err, errlen)) goto fail;
    const pvf_tensor *arch = pvf_find(&e->f, "arch.omnivoice");
    if (!arch) {
        snprintf(err, errlen, "%s is not a pure-voice OmniVoice model", path);
        goto fail;
    }
    const int *av = pvf_data(&e->f, arch);
    if (av[0] != 1) {
        snprintf(err, errlen, "%s: format %d, the engine reads 1 (redo with tools/convert.py)", path, av[0]);
        goto fail;
    }
    e->f16 = av[1] == 1;
    e->es = e->f16 ? 2 : 4;
    if (cudaStreamCreateWithFlags(&e->st, cudaStreamNonBlocking) != cudaSuccess) {
        snprintf(err, errlen, "no CUDA GPU");
        goto fail;
    }
    /* a single block for all GPU weights; offsets in a table parallel to the file's */
    size_t *offs = calloc(e->f.n, sizeof *offs), tot = 0;
    for (uint32_t i = 0; i < e->f.n; i++) {
        if (skip_upload(e->f.t[i].name)) continue;
        offs[i] = tot;
        tot += (e->f.t[i].nbytes + 255) & ~(size_t)255;
    }
    e->woff = offs;
    e->wbytes = tot;
    if (cudaMalloc(&e->wdev, tot) != cudaSuccess) {
        snprintf(err, errlen, "not enough VRAM for %.0f MiB of weights", tot / 1048576.0);
        goto fail;
    }
    for (uint32_t i = 0; i < e->f.n; i++) {
        if (skip_upload(e->f.t[i].name)) continue;
        if (cudaMemcpy((char *)e->wdev + offs[i], pvf_data(&e->f, &e->f.t[i]), e->f.t[i].nbytes,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            snprintf(err, errlen, "failed to copy %s", e->f.t[i].name);
            goto fail;
        }
        /* already on the GPU: drop the mmap pages from the process right away (read-only MAP_PRIVATE: they would
           come back from the file) */
        uintptr_t a0 = ((uintptr_t)e->f.map + e->f.t[i].offset) & ~(uintptr_t)4095;
        uintptr_t a1 = (uintptr_t)e->f.map + e->f.t[i].offset + e->f.t[i].nbytes;
        madvise((void *)a0, a1 - a0, MADV_DONTNEED);
    }
    const pvf_tensor *te = pvf_find(&e->f, "embed"), *tts = pvf_find(&e->f, "sched.ts");
    if (!te || !tts) {
        snprintf(err, errlen, "%s: missing embed/sched.ts", path);
        goto fail;
    }
    e->embed_host = pvf_data(&e->f, te);
    e->ts = pvf_data(&e->f, tts);
    e->aemb = W(e, "aemb");
    e->norm = W(e, "norm");
    e->inv = W(e, "rope.inv");
    e->heads = W(e, "heads");
    for (int l = 0; l < NL; l++) {
        layer *L = &e->L[l];
        L->qkv = W(e, "L%d.qkv", l), L->o = W(e, "L%d.o", l), L->gu = W(e, "L%d.gu", l);
        L->down = W(e, "L%d.down", l), L->in = W(e, "L%d.in", l), L->post = W(e, "L%d.post", l);
        L->qn = W(e, "L%d.qn", l), L->kn = W(e, "L%d.kn", l);
        if (!L->qkv || !L->o || !L->gu || !L->down || !L->in || !L->post || !L->qn || !L->kn) goto missing;
    }
    e->dac_tab = W(e, "dac.tab"), e->dac_b0 = W(e, "dac.b0"), e->c1w = W(e, "dac.c1.w"), e->c1b = W(e, "dac.c1.b");
    e->dac_a = W(e, "dac.a"), e->c2w = W(e, "dac.c2.w"), e->c2b = W(e, "dac.c2.b");
    for (int b = 0; b < 5; b++) {
        e->Ba[b] = W(e, "dac.B%d.a", b), e->Btw[b] = W(e, "dac.B%d.t.w", b), e->Btb[b] = W(e, "dac.B%d.t.b", b);
        for (int r = 0; r < 3; r++) {
            resunit *u = &e->RU[b][r];
            u->a1 = W(e, "dac.B%d.R%d.a1", b, r), u->w1 = W(e, "dac.B%d.R%d.w1", b, r);
            u->b1 = W(e, "dac.B%d.R%d.b1", b, r), u->a2 = W(e, "dac.B%d.R%d.a2", b, r);
            u->w2 = W(e, "dac.B%d.R%d.w2", b, r), u->b2 = W(e, "dac.B%d.R%d.b2", b, r);
            if (!u->a1 || !u->w1 || !u->b1 || !u->a2 || !u->w2 || !u->b2) goto missing;
        }
        if (!e->Ba[b] || !e->Btw[b] || !e->Btb[b]) goto missing;
    }
    if (!e->aemb || !e->norm || !e->inv || !e->heads || !e->dac_tab || !e->dac_b0 || !e->c1w || !e->c1b ||
        !e->dac_a || !e->c2w || !e->c2b)
        goto missing;
    if (pvf_find(&e->f, "tok.vocab") || pvf_find(&e->f, "tok.merges")) {
        e->text = pv_text_open(&e->f, err, errlen);
        if (!e->text) goto fail;
    }
    if (cublasCreate(&e->blas) != CUBLAS_STATUS_SUCCESS) {
        snprintf(err, errlen, "cublasCreate failed");
        goto fail;
    }
    cublasSetStream(e->blas, e->st);
    void *bws;
    size_t bwsn = 32u << 20;
    if (cudaMalloc(&bws, bwsn) != cudaSuccess) {
        snprintf(err, errlen, "not enough VRAM for the cuBLAS workspace");
        goto fail;
    }
    cublasSetWorkspace(e->blas, bws, bwsn);
    if (!(e->lt = pv_gemm_create(e->st, err, errlen))) goto fail;
    char tp[4096];
    snprintf(tp, sizeof tp, "%s.tune", path);
    if (pv_gemm_load(e->lt, tp) < 0) fprintf(stderr, "pure-voice: %s invalid or from another cuBLASLt; using the heuristic\n", tp);
    k_init();
    return e;
missing:
    snprintf(err, errlen, "%s: missing tensors (see stderr)", path);
fail:
    pv_close(e);
    return NULL;
}

static void free_arena(pv_engine *e) {
    void **p[] = {(void **)&e->h,    &e->qkv,           &e->gu,   (void **)&e->logits, (void **)&e->stat,
                  (void **)&e->score, (void **)&e->rope, &e->xn,   &e->Q,               &e->K,
                  &e->att,           &e->act,           &e->xf,   (void **)&e->tok,    (void **)&e->pred,
                  (void **)&e->codes, (void **)&e->sched, (void **)&e->step};
    for (size_t i = 0; i < sizeof p / sizeof *p; i++) {
        if (*p[i]) cudaFree(*p[i]);
        *p[i] = NULL;
    }
    e->capM = e->capT = e->capR = 0;
}

static void free_dac(pv_engine *e) {
    if (e->dx) cudaFree(e->dx);
    if (e->dy) cudaFree(e->dy);
    if (e->da) cudaFree(e->da);
    if (e->audio) cudaFree(e->audio);
    e->dx = e->dy = e->audio = e->da = NULL;
    e->capDT = 0;
}

void pv_close(pv_engine *e) {
    if (!e) return;
    free_arena(e);
    free_dac(e);
    if (e->text) pv_text_close(e->text);
    if (e->blas) cublasDestroy(e->blas);
    pv_gemm_destroy(e->lt);
    if (e->wdev) cudaFree(e->wdev);
    if (e->st) cudaStreamDestroy(e->st);
    free(e->woff);
    pvf_close(&e->f);
    free(e);
}

size_t pv_vram_weights(const pv_engine *e) { return e->wbytes; }
int pv_is_f16(const pv_engine *e) { return e->f16; }

/* ---------------------------------------------------------------------------------------------------------------- */
/* Voice                                                                                                            */
/* ---------------------------------------------------------------------------------------------------------------- */
struct pv_voice {
    int R;
    int32_t *codes; /* [8][R] */
    char *text;
    float rms;
};

pv_voice *pv_voice_open(const char *path, char *err, size_t errlen) {
    pvf_file f;
    if (pvf_open(&f, path, err, errlen)) return NULL;
    const pvf_tensor *tc = pvf_find(&f, "voice.tokens"), *tt = pvf_find(&f, "voice.text"),
                     *tr = pvf_find(&f, "voice.rms");
    if (!tc || !tt || !tr || tc->dtype != PVF_I32 || tc->shape[0] != 8) {
        snprintf(err, errlen, "%s is not a pure-voice voice (tools/voice.py)", path);
        pvf_close(&f);
        return NULL;
    }
    pv_voice *v = calloc(1, sizeof *v);
    v->R = (int)tc->shape[1];
    v->codes = malloc(tc->nbytes);
    memcpy(v->codes, pvf_data(&f, tc), tc->nbytes);
    v->text = calloc(1, tt->nbytes + 1);
    memcpy(v->text, pvf_data(&f, tt), tt->nbytes);
    v->rms = *(const float *)pvf_data(&f, tr);
    pvf_close(&f);
    return v;
}

void pv_voice_close(pv_voice *v) {
    if (!v) return;
    free(v->codes);
    free(v->text);
    free(v);
}
const char *pv_voice_text(const pv_voice *v) { return v->text; }
int pv_voice_frames(const pv_voice *v) { return v->R; }

/* ---------------------------------------------------------------------------------------------------------------- */
/* Step                                                                                                             */
/* ---------------------------------------------------------------------------------------------------------------- */
/* Y[M][N] (f32, ldy) = beta * Y + X[M][K] (ldx) * W[N][K]^T; f16: W and X in f16, otherwise f32 (no TF32) */
static void gemm_t(pv_engine *e, int f16, const void *Wt, int N, int K, const void *X, int ldx, int M, float *Y,
                   int ldy, float beta) {
    const float one = 1.0f;
    cudaDataType t = f16 ? CUDA_R_16F : CUDA_R_32F;
    cublasStatus_t s = cublasGemmEx(e->blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, Wt, t, K, X, t, ldx, &beta, Y,
                                    CUDA_R_32F, ldy, f16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC,
                                    CUBLAS_GEMM_DEFAULT);
    if (s != CUBLAS_STATUS_SUCCESS) fprintf(stderr, "pure-voice: cublasGemmEx %d (N %d K %d M %d)\n", s, N, K, M);
}

static int ensure_arena(pv_engine *e, int M, int T, int R, char *err, size_t errlen) {
    if (M <= e->capM && T <= e->capT && R <= e->capR) return 0;
    free_arena(e);
    M = M + M / 4 + 64, T = T + T / 4 + 16, R = R + 64; /* headroom to avoid reallocating for every text */
    size_t es = e->es;
#define AL(p, n) CK(cudaMalloc((void **)&(p), (n)))
    AL(e->h, (size_t)M * 1024 * 4);
    AL(e->qkv, (size_t)M * 4096 * es);
    if (!e->f16) AL(e->gu, (size_t)M * 6144 * es);
    AL(e->logits, (size_t)2 * T * 8200 * 4);
    AL(e->stat, (size_t)M * 1024 * 4);
    AL(e->score, (size_t)8 * T * 4);
    AL(e->rope, (size_t)M * 128 * 4);
    AL(e->xn, (size_t)M * 1024 * es);
    AL(e->Q, (size_t)M * 2048 * es);
    AL(e->K, (size_t)M * 1024 * es);
    AL(e->att, (size_t)M * 2048 * es);
    AL(e->act, (size_t)M * 3072 * es);
    AL(e->xf, (size_t)2 * T * 1024 * es);
    AL(e->tok, (size_t)8 * T * 4);
    AL(e->pred, (size_t)8 * T * 4);
    AL(e->codes, (size_t)8 * R * 4);
    AL(e->sched, 128 * 4);
    AL(e->step, 4);
#undef AL
    e->capM = M, e->capT = T, e->capR = R;
    return 0;
}

static void step_kernels(pv_engine *e, int Sc, int T, int M, int ns, const pv_params *p, int probe) {
    cudaStream_t s = e->st;
    int f16 = e->f16;
    k_embed(e->stat, ns, e->aemb, e->tok, Sc, T, M, e->h, s);
    for (int l = 0; l < NL; l++) {
        const layer *L = &e->L[l];
        k_rmsnorm(e->h, L->in, M, e->xn, f16, s);
        if (f16) k_gemm_h_f16(L->qkv, 4096, 1024, e->xn, M, e->qkv, s);
        else pv_gemm_run(e->lt, 0, L->qkv, 4096, 1024, e->xn, M, e->qkv, 0.f, M);
        k_qkv(e->qkv, M, Sc, L->qn, L->kn, e->rope, e->Q, e->K, f16, s);
        /* The last layer still needs every key and value, but only target queries
           can affect the logits. Both target segments are contiguous in h. */
        int first = l == NL - 1 ? ns : 0, rows = M - first;
        float *residual = e->h + (size_t)first * PV_D;
        k_attn(e->Q, e->K, e->qkv, M, Sc, first, e->att, f16, s);
        const void *att = (char *)e->att + (size_t)first * 2048 * e->es;
        /* Retain the full-M tuning bucket for the residuals. Changing the
           split-K reduction order here can change later MaskGIT decisions. */
        pv_gemm_run(e->lt, f16, L->o, 1024, 2048, att, rows, residual, 1.f, M);
        k_rmsnorm(residual, L->post, rows, e->xn, f16, s);
        if (f16) k_gemm_gu_swiglu_f16(L->gu, 3072, 1024, e->xn, rows, e->act, s);
        else {
            pv_gemm_run(e->lt, 0, L->gu, 6144, 1024, e->xn, rows, e->gu, 0.f, M);
            k_swiglu(e->gu, rows, e->act, f16, s);
        }
        pv_gemm_run(e->lt, f16, L->down, 1024, 3072, e->act, rows, residual, 1.f, M);
    }
    int cfg = M > Sc, nr = cfg ? 2 * T : T;
    k_rmsnorm(e->h + (size_t)(Sc - T) * 1024, e->norm, nr, e->xf, f16, s);
    pv_gemm_run(e->lt, f16, e->heads, 8200, 1024, e->xf, nr, e->logits, 0.f, nr);
    k_score(e->logits, cfg ? e->logits + (size_t)T * 8200 : NULL, T, p->guidance, p->layer_penalty,
            p->position_temperature, p->seed, e->step, probe ? NULL : e->tok, e->pred, e->score, s);
    if (!probe) k_select(e->score, e->pred, T, e->sched, e->step, e->tok, s);
}

/* Fill the reveal counts and return the number of steps through the last reveal. */
static int schedule(pv_engine *e, int T, int num_step, int *k) {
    if (num_step < 1 || num_step > 64) return -1;
    const double *ts = e->ts + (size_t)num_step * 65;
    long total = (long)T * 8, rem = total;
    int active = 0;
    for (int s = 0; s < num_step; s++) {
        long n = s == num_step - 1 ? rem : (long)ceil((double)total * (ts[s + 1] - ts[s]));
        if (n > rem) n = rem;
        k[s] = (int)n;
        rem -= n;
        if (n) active = s + 1;
    }
    return active;
}

/* static rows (text from the mmap, reference audio), initial target and schedule on the GPU */
static int prepare(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T,
                   const int32_t *state, const pv_params *p, int *Mo, int *active, char *err, size_t errlen) {
    if (T < 1 || n_txt < 1 || R < 0) {
        snprintf(err, errlen, "invalid input (T %d, text %d, ref %d)", T, n_txt, R);
        return -1;
    }
    int ns = n_txt + R, Sc = ns + T, cfg = p->guidance != 0, M = Sc + (cfg ? T : 0);
    if (Sc > 3000 && !e->f16) {
        snprintf(err, errlen, "sequence of %d positions: the f32 model (verification attention) goes up to 3000", Sc);
        return -1;
    }
    int k[64];
    int steps = schedule(e, T, p->num_step, k);
    if (steps < 0) {
        snprintf(err, errlen, "num_step %d out of 1..64", p->num_step);
        return -1;
    }
    if (ensure_arena(e, M, T, R, err, errlen)) return -1;
    cudaStream_t s = e->st;
    /* CUDA stages these short uploads internally. Pinning and unpinning host pages
       per utterance costs more than copying the prompt. */
    size_t text_bytes = (size_t)n_txt * PV_D * sizeof(float);
    size_t ref_bytes = (size_t)R * PV_C * sizeof(int32_t);
    size_t target_bytes = (size_t)T * PV_C * sizeof(int32_t);
    float *hs = malloc(text_bytes + ref_bytes + target_bytes);
    if (!hs) {
        snprintf(err, errlen, "out of memory for prompt");
        return -1;
    }
    for (int i = 0; i < n_txt; i++) {
        if (ids[i] < 0 || ids[i] >= 151676) {
            free(hs);
            snprintf(err, errlen, "invalid text id: %d", ids[i]);
            return -1;
        }
        if (e->f16) {
            const uint16_t *r = (const uint16_t *)e->embed_host + (size_t)ids[i] * 1024;
            for (int j = 0; j < PV_D; j += 8) {
                __m128i h = _mm_loadu_si128((const __m128i *)(r + j));
                _mm256_storeu_ps(hs + (size_t)i * PV_D + j, _mm256_cvtph_ps(h));
            }
        } else {
            memcpy(hs + (size_t)i * 1024, (const float *)e->embed_host + (size_t)ids[i] * 1024, 4096);
        }
    }
    int32_t *ct = (int32_t *)(hs + (size_t)n_txt * PV_D);
    int32_t *mk = ct + (size_t)R * PV_C;
    CK(cudaMemcpyAsync(e->stat, hs, text_bytes, cudaMemcpyHostToDevice, s));
    if (R) {
        /* [8][R] -> [R][8] */
        for (int c = 0; c < 8; c++)
            for (int r = 0; r < R; r++) ct[r * 8 + c] = codes[(size_t)c * R + r];
        CK(cudaMemcpyAsync(e->codes, ct, ref_bytes, cudaMemcpyHostToDevice, s));
        k_embed_audio(e->aemb, e->codes, R, e->stat + (size_t)n_txt * 1024, s);
    }
    for (int i = 0; i < T * 8; i++) mk[i] = state ? state[i] : PV_MASK;
    CK(cudaMemcpyAsync(e->tok, mk, target_bytes, cudaMemcpyHostToDevice, s));
    CK(cudaMemcpyAsync(e->sched, k, (size_t)p->num_step * 4, cudaMemcpyHostToDevice, s));
    CK(cudaMemsetAsync(e->step, 0, 4, s));
    k_rope_init(e->inv, Sc, e->rope, s);
    CK(cudaStreamSynchronize(s));
    free(hs);
    *Mo = M;
    if (active) *active = steps;
    return 0;
}

int pv_probe(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T, const int32_t *state,
             const pv_params *p, int32_t *pred, float *lpmax, char *err, size_t errlen) {
    int M;
    if (prepare(e, ids, n_txt, codes, R, T, state, p, &M, NULL, err, errlen)) return -1;
    pv_params q = *p;
    q.layer_penalty = 0, q.position_temperature = 0;
    step_kernels(e, n_txt + R + T, T, M, n_txt + R, &q, 1);
    CK(cudaMemcpyAsync(pred, e->pred, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost, e->st));
    CK(cudaMemcpyAsync(lpmax, e->score, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost, e->st));
    CK(cudaStreamSynchronize(e->st));
    return 0;
}

int pv_step_from(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T, const int32_t *state,
                 int step, const pv_params *p, int32_t *next, char *err, size_t errlen) {
    int M;
    if (prepare(e, ids, n_txt, codes, R, T, state, p, &M, NULL, err, errlen)) return -1;
    CK(cudaMemcpy(e->step, &step, 4, cudaMemcpyHostToDevice));
    step_kernels(e, n_txt + R + T, T, M, n_txt + R, p, 0);
    CK(cudaMemcpyAsync(next, e->tok, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost, e->st));
    CK(cudaStreamSynchronize(e->st));
    return 0;
}

int pv_generate_tokens(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T,
                       const pv_params *p, int32_t *tokens, pv_stats *st, char *err, size_t errlen) {
    double t0 = now_ms();
    int M, active;
    if (prepare(e, ids, n_txt, codes, R, T, NULL, p, &M, &active, err, errlen)) return -1;
    int ns = n_txt + R, Sc = ns + T;
    cudaStream_t s = e->st;
    double t1 = now_ms();
    /* one step in a graph, replayed */
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    step_kernels(e, Sc, T, M, ns, p, 0);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const char *trace = getenv("PV_TRACE"); /* debugging: tokens [T][8] after each step */
    FILE *tf = trace ? fopen(trace, "wb") : NULL;
    int32_t *tt = tf ? malloc((size_t)T * 8 * 4) : NULL;
    /* Rounding up the reveal counts can exhaust a short target early. Keep
       the full trace when debugging, including the unchanged tail. */
    for (int i = 0; i < (tf ? p->num_step : active); i++) {
        CK(cudaGraphLaunch(ge, s));
        if (tf) {
            CK(cudaMemcpyAsync(tt, e->tok, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            fwrite(tt, 4, (size_t)T * 8, tf);
        }
    }
    if (tf) fclose(tf), free(tt);
    CK(cudaStreamSynchronize(s));
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    CK(cudaMemcpy(tokens, e->tok, (size_t)T * 8 * 4, cudaMemcpyDeviceToHost));
    double t2 = now_ms();
    if (st) {
        st->n_txt = n_txt, st->R = R, st->T = T, st->Sc = Sc, st->M = M;
        st->ms_prep = t1 - t0, st->ms_steps = t2 - t1;
    }
    return 0;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* DAC decoder: time-major activations; each k7 conv = 7 GEMMs over the Snake buffer shifted by (j - 3) * d rows    */
/* (zero margin of DAC_P rows on both sides); the ConvTranspose = 2 GEMMs per output phase.                         */
/* ---------------------------------------------------------------------------------------------------------------- */
static int ensure_dac(pv_engine *e, int T, char *err, size_t errlen) {
    if (T <= e->capDT) return 0;
    free_dac(e);
    T = T + T / 4 + 16;
    size_t n = (size_t)30720 * T;
    CK(cudaMalloc((void **)&e->dx, n * 4));
    CK(cudaMalloc((void **)&e->dy, n * 4));
    CK(cudaMalloc((void **)&e->audio, (size_t)960 * T * 4));
    CK(cudaMalloc((void **)&e->da, (n + (size_t)2 * DAC_P * 1024) * 4));
    e->capDT = T;
    return 0;
}

/* a = snake(x) (or x without alpha) at row 0 of the zero-margined buffer; returns the pointer to row 0. The decoder
   is entirely f32. */
static float *dac_act(pv_engine *e, const float *x, int rows, int C, const float *alpha) {
    float *base = e->da, *a = base + (size_t)DAC_P * C;
    cudaMemsetAsync(base, 0, (size_t)DAC_P * C * 4, e->st);
    cudaMemsetAsync(a + (size_t)rows * C, 0, (size_t)DAC_P * C * 4, e->st);
    k_snake(x, rows, C, alpha, a, 0, e->st);
    return a;
}

static void dac_conv7(pv_engine *e, const float *a, int rows, int Cin, int Cout, int d, const float *w, float *y) {
    for (int j = 0; j < 7; j++)
        gemm_t(e, 0, w + (size_t)j * Cout * Cin, Cout, Cin, a + (ptrdiff_t)(j - 3) * d * Cin, Cin, rows, y, Cout, 1.f);
}

long pv_decode(pv_engine *e, const int32_t *tokens, int T, float **out, char *err, size_t errlen) {
    if (ensure_dac(e, T, err, errlen)) return -1;
    if (ensure_arena(e, T, T, 0, err, errlen)) return -1;
    cudaStream_t s = e->st;
    CK(cudaMemcpyAsync(e->tok, tokens, (size_t)T * 8 * 4, cudaMemcpyHostToDevice, s));
    float *x = e->dx, *y = e->dy;
    k_dac_embed(e->dac_tab, e->dac_b0, e->tok, T, y, s); /* [T][256] */
    float *a = dac_act(e, y, T, 256, NULL);
    k_bias_rows(x, T, 1024, e->c1b, s);
    dac_conv7(e, a, T, 256, 1024, 1, e->c1w, x);
    static const int S[5] = {8, 5, 4, 2, 3};
    int rows = T, C = 1024;
    for (int b = 0; b < 5; b++) {
        int st = S[b], Co = C / 2, pd = (st + 1) / 2;
        a = dac_act(e, x, rows, C, e->Ba[b]);
        k_bias_rows(y, rows * st, Co, e->Btb[b], s);
        for (int r = 0; r < st; r++) {
            int q = r + pd, i0 = q / st, j0 = q % st;
            for (int ee = 0; ee < 2; ee++)
                gemm_t(e, 0, e->Btw[b] + (size_t)(j0 + ee * st) * Co * C, Co, C, a + (ptrdiff_t)(i0 - ee) * C, C, rows,
                       y + (size_t)r * Co, st * Co, 1.f);
        }
        float *t = x;
        x = y, y = t;
        rows *= st, C = Co;
        static const int DIL[3] = {1, 3, 9};
        for (int r = 0; r < 3; r++) {
            const resunit *u = &e->RU[b][r];
            if (k_dac_resunit(x, y, rows, C, DIL[r], u->a1, u->w1, u->b1, u->a2, u->w2, u->b2, s)) {
                float *t2 = x;
                x = y, y = t2;
            } else {
                a = dac_act(e, x, rows, C, u->a1);
                k_bias_rows(y, rows, C, u->b1, s);
                dac_conv7(e, a, rows, C, C, DIL[r], u->w1, y);
                k_snake_bias(y, x, rows, C, u->a2, u->b2, a, 0, s);
                gemm_t(e, 0, u->w2, C, C, a, C, rows, x, C, 1.f);
            }
        }
    }
    k_dac_out(x, rows, e->dac_a, e->c2w, e->c2b, e->audio, s);
    *out = malloc((size_t)rows * 4);
    CK(cudaMemcpyAsync(*out, e->audio, (size_t)rows * 4, cudaMemcpyDeviceToHost, s));
    CK(cudaStreamSynchronize(s));
    return rows;
}

/* Warmup: one step (num_step 1) and a short decoder with typical sizes, so the 1st utterance does not pay for the
   arena allocation and the first kernel execution (cuBLASLt, graph). */
int pv_warmup(pv_engine *e, int T, char *err, size_t errlen) {
    int n_txt = 64, R = 220;
    int32_t *ids = calloc(n_txt, 4), *codes = calloc((size_t)8 * R, 4), *tok = malloc((size_t)T * 8 * 4);
    for (int i = 0; i < n_txt; i++) ids[i] = 13 + i;
    pv_params p;
    pv_params_default(&p);
    p.num_step = 1;
    int r = pv_generate_tokens(e, ids, n_txt, codes, R, T, &p, tok, NULL, err, errlen);
    float *wav = NULL;
    for (int i = 0; i < T * 8 && !r; i++) tok[i] = i % 1024;
    if (!r && pv_decode(e, tok, T, &wav, err, errlen) < 0) r = -1;
    free(wav), free(ids), free(codes), free(tok);
    return r;
}

/* ---------------------------------------------------------------------------------------------------------------- */
/* Text -> audio                                                                                                    */
/* ---------------------------------------------------------------------------------------------------------------- */
int pv_target_frames(pv_engine *e, const pv_voice *v, const char *text, const pv_params *p) {
    if (p->duration > 0) {
        int n = (int)(p->duration * 25.0);
        return n < 1 ? 1 : n;
    }
    const char *rt = v ? v->text : "Nice to meet you.";
    int R = v ? v->R : 25;
    double est = pv_estimate_duration(e->text, text, rt, R);
    if (p->speed > 0 && p->speed != 1.0) est = est / p->speed;
    int n = (int)est;
    return n < 1 ? 1 : n;
}

long pv_generate(pv_engine *e, const pv_voice *v, const char *text, const pv_params *p, float **out, pv_stats *st,
                 char *err, size_t errlen) {
    double t0 = now_ms();
    if (!e->text) {
        snprintf(err, errlen, "the model has no text tables (redo with tools/convert.py)");
        return -1;
    }
    int32_t *ids = malloc(MAX_TXT * sizeof *ids);
    int n = pv_build_prompt(e->text, p->lang, v ? v->text : NULL, text, p->denoise && v, ids, MAX_TXT);
    if (n < 1) {
        free(ids);
        snprintf(err, errlen, "invalid or too long text");
        return -1;
    }
    int T = pv_target_frames(e, v, text, p);
    if (T > 750 && !p->allow_long) {
        free(ids);
        snprintf(err, errlen,
                 "target of %.1f s: above 30 s OmniVoice splits the text into chunks, and the engine does not split "
                 "yet (split the paragraph, or use allow_long to generate in a single pass)",
                 T / 25.0);
        return -1;
    }
    int32_t *tok = malloc((size_t)T * 8 * 4);
    pv_stats s0 = {0};
    double t1 = now_ms();
    int r = pv_generate_tokens(e, ids, n, v ? v->codes : NULL, v ? v->R : 0, T, p, tok, &s0, err, errlen);
    free(ids);
    if (r) {
        free(tok);
        return -1;
    }
    double t2 = now_ms();
    float *raw;
    long ns = pv_decode(e, tok, T, &raw, err, errlen);
    free(tok);
    if (ns < 0) return -1;
    double t3 = now_ms();
    if (p->postprocess) {
        float *pp;
        size_t m = pv_postprocess(raw, (size_t)ns, 24000, v ? v->rms : -1.0f, &pp);
        free(raw);
        raw = pp;
        ns = (long)m;
    }
    double t4 = now_ms();
    *out = raw;
    if (st) {
        *st = s0;
        st->ms_prep += t1 - t0;
        st->ms_decode = t3 - t2, st->ms_post = t4 - t3, st->ms_total = t4 - t0;
    }
    return ns;
}
