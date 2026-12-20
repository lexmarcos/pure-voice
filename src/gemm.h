/* Backbone GEMMs via cuBLASLt, with the algorithm chosen by benchmarking on this machine (src/gemm.c).
 *
 * Y[M][N] (f32) = beta * Y + X[M][K] * W[N][K]^T, W and X in f16 (or f32 in the verification model),
 * f32 accumulation. The default cublasGemmEx picks poor tiles for N = 1024 (o_proj, down): 30-40 TFLOPS, versus
 * 50-56 with split-K. The table (purevoice-tune) stores, per (N, K, dtype) and per 64-row M bucket, the fastest
 * configuration among all those cuBLASLt accepts (algorithm, tile, stages, split-K, swizzle).
 * Without a table, or outside it, the cuBLASLt heuristic applies.
 */
#ifndef PV_GEMM_H
#define PV_GEMM_H
#include <cuda_runtime.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pv_gemm pv_gemm;

#define PV_GEMM_WS (32u << 20) /* split-K workspace */
#define PV_GEMM_MSTEP 64

pv_gemm *pv_gemm_create(cudaStream_t s, char *err, size_t errlen);
void pv_gemm_destroy(pv_gemm *g);
/* loads the table (0: ok; 1: file missing; -1: invalid or from another cuBLASLt version) */
int pv_gemm_load(pv_gemm *g, const char *path);
int pv_gemm_save(const pv_gemm *g, const char *path);
int pv_gemm_entries(const pv_gemm *g);
/* does the table already have (N, K, f16) in the M bucket? */
int pv_gemm_has(const pv_gemm *g, int f16, int N, int K, int M);
/* Contiguous matrices. tune_M selects the algorithm bucket while M is the actual row count.
   f16: 0 = all f32 (no TF32), 1 = W/X f16 with Y f32, 2 = W/X/Y f16 (accumulation always f32) */
int pv_gemm_run(pv_gemm *g, int f16, const void *W, int N, int K, const void *X, int M, void *Y, float beta,
                int tune_M);
/* benchmarks the configurations for (N, K, f16, beta) with M rows and stores the best in the M bucket; returns the
   time (us) of the best one and the heuristic's in *heur_us. X, W and Y: buffers of the right size (any content). */
double pv_gemm_tune(pv_gemm *g, int f16, const void *W, int N, int K, const void *X, int M, void *Y, float beta,
                    double *heur_us);

#ifdef __cplusplus
}
#endif
#endif
