/* GEMMs via cuBLASLt with an algorithm table benchmarked on this machine (see src/gemm.h). */
#include "gemm.h"

#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int32_t N, K, f16, mb; /* mb: M bucket, (M + 63) / 64 */
    float us;
    cublasLtMatmulAlgo_t algo;
} entry;

struct pv_gemm {
    cublasLtHandle_t lt;
    cudaStream_t st;
    void *ws;
    cublasLtMatmulDesc_t desc;
    entry *e;
    int n, cap;
};

pv_gemm *pv_gemm_create(cudaStream_t s, char *err, size_t errlen) {
    pv_gemm *g = calloc(1, sizeof *g);
    g->st = s;
    if (cublasLtCreate(&g->lt) != CUBLAS_STATUS_SUCCESS || cudaMalloc(&g->ws, PV_GEMM_WS) != cudaSuccess ||
        cublasLtMatmulDescCreate(&g->desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        snprintf(err, errlen, "cuBLASLt: initialization failed");
        pv_gemm_destroy(g);
        return NULL;
    }
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(g->desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
    cublasLtMatmulDescSetAttribute(g->desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
    return g;
}

void pv_gemm_destroy(pv_gemm *g) {
    if (!g) return;
    if (g->desc) cublasLtMatmulDescDestroy(g->desc);
    if (g->ws) cudaFree(g->ws);
    if (g->lt) cublasLtDestroy(g->lt);
    free(g->e);
    free(g);
}

int pv_gemm_entries(const pv_gemm *g) { return g->n; }

int pv_gemm_has(const pv_gemm *g, int f16, int N, int K, int M) {
    int mb = (M + PV_GEMM_MSTEP - 1) / PV_GEMM_MSTEP;
    for (int i = 0; i < g->n; i++)
        if (g->e[i].N == N && g->e[i].K == K && g->e[i].f16 == f16 && g->e[i].mb == mb) return 1;
    return 0;
}

#define MAGIC "PVGT"
int pv_gemm_load(pv_gemm *g, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    char m[4];
    uint32_t ver, n;
    uint64_t ltv;
    int ok = fread(m, 1, 4, f) == 4 && !memcmp(m, MAGIC, 4) && fread(&ver, 4, 1, f) == 1 && ver == 1 &&
             fread(&ltv, 8, 1, f) == 1 && ltv == (uint64_t)cublasLtGetVersion() && fread(&n, 4, 1, f) == 1 &&
             n < 100000;
    if (ok) {
        entry *e = malloc((size_t)n * sizeof *e);
        ok = fread(e, sizeof *e, n, f) == n;
        if (ok) {
            free(g->e);
            g->e = e, g->n = g->cap = (int)n;
        } else free(e);
    }
    fclose(f);
    return ok ? 0 : -1;
}

int pv_gemm_save(const pv_gemm *g, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    uint32_t ver = 1, n = (uint32_t)g->n;
    uint64_t ltv = cublasLtGetVersion();
    int ok = fwrite(MAGIC, 1, 4, f) == 4 && fwrite(&ver, 4, 1, f) == 1 && fwrite(&ltv, 8, 1, f) == 1 &&
             fwrite(&n, 4, 1, f) == 1 && fwrite(g->e, sizeof *g->e, n, f) == n;
    return fclose(f) == 0 && ok ? 0 : -1;
}

typedef struct {
    cublasLtMatrixLayout_t a, b, c;
} layouts;

/* f16 (mode): 0 = all f32, 1 = W/X f16 and Y f32, 2 = W/X/Y f16 (accumulation always f32) */
static int mk_layouts(layouts *l, int f16, int N, int K, int ldx, int M, int ldy) {
    cudaDataType t = f16 ? CUDA_R_16F : CUDA_R_32F, ct = f16 == 2 ? CUDA_R_16F : CUDA_R_32F;
    memset(l, 0, sizeof *l);
    return cublasLtMatrixLayoutCreate(&l->a, t, K, N, K) || cublasLtMatrixLayoutCreate(&l->b, t, K, M, ldx) ||
           cublasLtMatrixLayoutCreate(&l->c, ct, N, M, ldy);
}
static void rm_layouts(layouts *l) {
    if (l->a) cublasLtMatrixLayoutDestroy(l->a);
    if (l->b) cublasLtMatrixLayoutDestroy(l->b);
    if (l->c) cublasLtMatrixLayoutDestroy(l->c);
}

static cublasLtMatmulDesc_t desc_for(pv_gemm *g, int f16) {
    static cublasLtMatmulDesc_t d32;
    if (f16) return g->desc;
    if (!d32) {
        cublasLtMatmulDescCreate(&d32, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d32, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
        cublasLtMatmulDescSetAttribute(d32, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
    }
    return d32;
}

static cublasStatus_t run_lt(pv_gemm *g, cublasLtMatmulDesc_t d, const layouts *l, const cublasLtMatmulAlgo_t *algo,
                             const void *W, const void *X, void *Y, float beta) {
    const float one = 1.0f;
    return cublasLtMatmul(g->lt, d, &one, W, l->a, X, l->b, &beta, Y, l->c, Y, l->c, algo, g->ws, PV_GEMM_WS, g->st);
}

static int heuristic(pv_gemm *g, cublasLtMatmulDesc_t d, const layouts *l, cublasLtMatmulAlgo_t *out, int want,
                     cublasLtMatmulHeuristicResult_t *res) {
    cublasLtMatmulPreference_t pr;
    cublasLtMatmulPreferenceCreate(&pr);
    size_t wsn = PV_GEMM_WS;
    cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsn, sizeof wsn);
    int n = 0;
    cublasLtMatmulAlgoGetHeuristic(g->lt, d, l->a, l->b, l->c, l->c, pr, want, res, &n);
    cublasLtMatmulPreferenceDestroy(pr);
    if (n > 0 && out) *out = res[0].algo;
    return n;
}

/* the table entry for (N, K, f16) in the M bucket, or the one from the nearest valid bucket */
static const entry *lookup(const pv_gemm *g, int f16, int N, int K, int mb) {
    const entry *best = NULL;
    int bd = 1 << 30;
    for (int i = 0; i < g->n; i++) {
        const entry *e = &g->e[i];
        if (e->N != N || e->K != K || e->f16 != f16) continue;
        int d = e->mb >= mb ? 2 * (e->mb - mb) : 2 * (mb - e->mb) + 1; /* prefers the bucket above */
        if (d < bd) bd = d, best = e;
    }
    return best;
}

int pv_gemm_run(pv_gemm *g, int f16, const void *W, int N, int K, const void *X, int ldx, int M, void *Y, int ldy,
                float beta) {
    layouts l;
    cublasLtMatmulDesc_t d = desc_for(g, f16);
    if (mk_layouts(&l, f16, N, K, ldx, M, ldy)) {
        rm_layouts(&l);
        return -1;
    }
    cublasLtMatmulAlgo_t algo;
    const entry *e = lookup(g, f16, N, K, (M + PV_GEMM_MSTEP - 1) / PV_GEMM_MSTEP);
    cublasLtMatmulHeuristicResult_t hr;
    int have = e && cublasLtMatmulAlgoCheck(g->lt, d, l.a, l.b, l.c, l.c, &e->algo, &hr) == CUBLAS_STATUS_SUCCESS &&
               hr.workspaceSize <= PV_GEMM_WS;
    if (have) algo = e->algo;
    else if (heuristic(g, d, &l, &algo, 1, &hr) < 1) {
        rm_layouts(&l);
        return -1;
    }
    cublasStatus_t s = run_lt(g, d, &l, &algo, W, X, Y, beta);
    rm_layouts(&l);
    if (s != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "pure-voice: cublasLtMatmul %d (f16 %d N %d K %d M %d)\n", s, f16, N, K, M);
        return -1;
    }
    return 0;
}

/* --- benchmarking --- */
static double time_algo_ev(pv_gemm *g, cublasLtMatmulDesc_t d, const layouts *l, const cublasLtMatmulAlgo_t *a,
                           const void *W, const void *X, void *Y, float beta, int reps, int rounds, cudaEvent_t e0,
                           cudaEvent_t e1) {
    double best = 1e30;
    for (int r = 0; r < rounds; r++) {
        cudaEventRecord(e0, g->st);
        for (int i = 0; i < reps; i++) {
            if (run_lt(g, d, l, a, W, X, Y, beta) != CUBLAS_STATUS_SUCCESS) {
                cudaGetLastError();
                return -1.0;
            }
        }
        cudaEventRecord(e1, g->st);
        if (cudaEventSynchronize(e1) != cudaSuccess) {
            cudaGetLastError();
            return -1.0;
        }
        float ms;
        cudaEventElapsedTime(&ms, e0, e1);
        if (ms * 1e3 / reps < best) best = ms * 1e3 / reps;
    }
    return best;
}

/* Y = beta * Y0 + X W^T with algorithm a (Y0 filled with a deterministic non-zero pattern); copies result to host */
static int run_copy(pv_gemm *g, cublasLtMatmulDesc_t d, const layouts *l, const cublasLtMatmulAlgo_t *a, const void *W,
                    const void *X, void *Y, int f16, float beta, size_t n, float *out) {
    /* 0x3e = 0.1858f (f32) / 1.5605 (f16): exercises beta != 0 and catches broken beta == 0 inplace reductions */
    cudaMemsetAsync(Y, 0x3e, n * (f16 == 2 ? 2u : 4u), g->st);
    if (run_lt(g, d, l, a, W, X, Y, beta) != CUBLAS_STATUS_SUCCESS ||
        cudaStreamSynchronize(g->st) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    if (f16 == 2) {
        uint16_t *h = malloc(n * 2);
        cudaMemcpy(h, Y, n * 2, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < n; i++) { /* f16 -> f32 (normals and zero; subnormals become 0, enough for comparison) */
            uint32_t e = (h[i] >> 10) & 31, u = e ? ((uint32_t)(h[i] & 0x8000) << 16) | ((e + 112) << 23) |
                                                     ((uint32_t)(h[i] & 1023) << 13)
                                                 : (uint32_t)(h[i] & 0x8000) << 16;
            memcpy(&out[i], &u, 4);
        }
        free(h);
    } else cudaMemcpy(out, Y, n * 4, cudaMemcpyDeviceToHost);
    return 0;
}

/* does a's result match ref (the heuristic's)? max error relative to peak <= 5e-3 */
static int same_result(pv_gemm *g, cublasLtMatmulDesc_t d, const layouts *l, const cublasLtMatmulAlgo_t *a,
                       const float *ref, const void *W, const void *X, void *Y, int f16, float beta, size_t n,
                       float *tmp) {
    if (run_copy(g, d, l, a, W, X, Y, f16, beta, n, tmp)) return 0;
    double pk = 0, me = 0;
    for (size_t i = 0; i < n; i++) {
        double r = ref[i], dd = tmp[i] - r;
        if (r < 0) r = -r;
        if (dd < 0) dd = -dd;
        if (r > pk) pk = r;
        if (dd > me || dd != dd) me = dd != dd ? 1e30 : dd;
    }
    return pk > 0 && me <= 5e-3 * pk;
}

#define MAXC 16384
double pv_gemm_tune(pv_gemm *g, int f16, const void *W, int N, int K, const void *X, int M, void *Y, float beta,
                    double *heur_us) {
    layouts l;
    cublasLtMatmulDesc_t d = desc_for(g, f16);
    if (mk_layouts(&l, f16, N, K, K, M, N)) return -1;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0), cudaEventCreate(&e1);
    cudaDataType t = f16 ? CUDA_R_16F : CUDA_R_32F, yt = f16 == 2 ? CUDA_R_16F : CUDA_R_32F;
    cublasComputeType_t ct = f16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
    cublasLtMatmulAlgo_t *cand = malloc(MAXC * sizeof *cand);
    double *tm = malloc(MAXC * sizeof *tm);
    int nc = 0;
    cublasLtMatmulHeuristicResult_t hr[64];
    int nh = heuristic(g, d, &l, NULL, 64, hr);
    for (int i = 0; i < nh && nc < MAXC; i++)
        if (hr[i].state == CUBLAS_STATUS_SUCCESS) cand[nc++] = hr[i].algo;
    double hu = nh > 0 ? time_algo_ev(g, d, &l, &cand[0], W, X, Y, beta, 4, 5, e0, e1) : -1.0;
    *heur_us = hu > 0 ? hu : 0;
    int ids[256], nid = 0;
    cublasLtMatmulAlgoGetIds(g->lt, ct, CUDA_R_32F, t, t, yt, yt, 256, ids, &nid);
    static const int SK[] = {1, 2, 3, 4, 6, 8};
    for (int a = 0; a < nid; a++) {
        cublasLtMatmulAlgo_t al;
        if (cublasLtMatmulAlgoInit(g->lt, ct, CUDA_R_32F, t, t, yt, yt, ids[a], &al)) continue;
        size_t sz;
        int tiles[128], stages[64], nt, ns, sks = 0, sws = 0, rsm = 0;
        cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof tiles, &sz);
        nt = (int)(sz / sizeof(int));
        if (!nt) tiles[0] = CUBLASLT_MATMUL_TILE_UNDEFINED, nt = 1;
        cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof stages, &sz);
        ns = (int)(sz / sizeof(int));
        if (!ns) stages[0] = CUBLASLT_MATMUL_STAGES_UNDEFINED, ns = 1;
        cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &sks, sizeof sks, &sz);
        cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &sws, sizeof sws, &sz);
        cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK, &rsm, sizeof rsm, &sz);
        for (int ti = 0; ti < nt; ti++)
            for (int si = 0; si < ns; si++)
                for (int k = 0; k < (sks ? 6 : 1); k++) {
                    int rs_list[4], nrs = 0;
                    if (SK[k] == 1) rs_list[nrs++] = CUBLASLT_REDUCTION_SCHEME_NONE;
                    else {
                        /* Only allow INPLACE when output is f32 (f16 != 2); f16 output must reduce in f32 */
                        if (f16 != 2 && (rsm & CUBLASLT_REDUCTION_SCHEME_INPLACE))
                            rs_list[nrs++] = CUBLASLT_REDUCTION_SCHEME_INPLACE;
                        if (rsm & CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE)
                            rs_list[nrs++] = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
                        if (!nrs && f16 != 2) rs_list[nrs++] = CUBLASLT_REDUCTION_SCHEME_NONE;
                    }
                    for (int ri = 0; ri < nrs; ri++)
                        for (int sw = 0; sw <= (sws ? 1 : 0) && nc < MAXC; sw++) {
                            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &tiles[ti], 4);
                            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[si], 4);
                            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &SK[k], 4);
                            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                                 &rs_list[ri], 4);
                            cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, 4);
                            cublasLtMatmulHeuristicResult_t r;
                            if (cublasLtMatmulAlgoCheck(g->lt, d, l.a, l.b, l.c, l.c, &al, &r) ==
                                    CUBLAS_STATUS_SUCCESS &&
                                r.workspaceSize <= PV_GEMM_WS)
                                cand[nc++] = al;
                        }
                }
    }
    /* short 1st round for all (validates and times in one sync); the 12 best again, with more repetitions */
    int nv = 0;
    for (int i = 0; i < nc; i++) {
        double t1 = time_algo_ev(g, d, &l, &cand[i], W, X, Y, beta, 2, 1, e0, e1);
        if (t1 < 0) continue;
        cand[nv] = cand[i];
        tm[nv++] = t1;
    }
    for (int r = 0; r < 12 && r < nv; r++) {
        int b = r;
        for (int i = r + 1; i < nv; i++)
            if (tm[i] < tm[b]) b = i;
        cublasLtMatmulAlgo_t ta = cand[r];
        double tt = tm[r];
        cand[r] = cand[b], tm[r] = tm[b], cand[b] = ta, tm[b] = tt;
        double t2 = time_algo_ev(g, d, &l, &cand[r], W, X, Y, beta, 8, 5, e0, e1);
        tm[r] = t2 > 0 ? t2 : 1e30;
    }
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    /* the fastest among those that give the same result as the heuristic ("status ok" does not prove correct math) */
    size_t n = (size_t)M * N;
    float *ref = malloc(n * 4), *tmp = malloc(n * 4);
    int b = -1;
    if (nh > 0 && !run_copy(g, d, &l, &hr[0].algo, W, X, Y, f16, beta, n, ref)) {
        int lim = nv < 12 ? nv : 12;
        for (int pass = 0; pass < lim && b < 0; pass++) {
            int bi = -1;
            for (int r = 0; r < lim; r++)
                if (tm[r] < 1e29 && (bi < 0 || tm[r] < tm[bi])) bi = r;
            if (bi < 0) break;
            if (same_result(g, d, &l, &cand[bi], ref, W, X, Y, f16, beta, n, tmp)) b = bi;
            else {
                fprintf(stderr, "pure-voice-tune: configuration discarded (different result) N %d K %d M %d\n", N, K,
                        M);
                tm[bi] = 1e30;
            }
        }
    }
    free(ref), free(tmp);
    double res = -1;
    if (b >= 0) {
        int mb = (M + PV_GEMM_MSTEP - 1) / PV_GEMM_MSTEP;
        entry *e = NULL;
        for (int i = 0; i < g->n; i++)
            if (g->e[i].N == N && g->e[i].K == K && g->e[i].f16 == f16 && g->e[i].mb == mb) e = &g->e[i];
        if (!e) {
            if (g->n == g->cap) g->cap = g->cap ? 2 * g->cap : 64, g->e = realloc(g->e, (size_t)g->cap * sizeof *g->e);
            e = &g->e[g->n++];
        }
        e->N = N, e->K = K, e->f16 = f16, e->mb = mb, e->us = (float)tm[b], e->algo = cand[b];
        res = tm[b];
    }
    free(cand), free(tm);
    rm_layouts(&l);
    return res;
}
