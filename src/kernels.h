/* Engine kernels (src/kernels.cu). Orchestration in src/engine.c.
 *
 * Rows of a step: [0, Sc) is the conditional sequence (text prompt, reference audio, target), [Sc, Sc + T)
 * the unconditional one (target only). With CFG off, M = Sc. RoPE positions count from the start of each sequence.
 * "T-typed" (void *, f16 flag): f16 in the f16 model, f32 in the f32 model (the fidelity one).
 */
#ifndef PV_KERNELS_H
#define PV_KERNELS_H
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define PV_D 1024
#define PV_C 8
#define PV_V 1025
#define PV_MASK 1024

/* Kernel attributes (dynamic shared memory); once, outside graph capture. */
void k_init(void);
/* Embedding of the reference audio rows (once per generation): out[r] = sum_c aemb[c * 1025 + codes[r][c]]. */
void k_embed_audio(const float *aemb, const int *codes, int R, float *out, cudaStream_t s);
/* h[r] = stat[r] (r < ns: text + reference), otherwise the sum of the 8 embeddings of tok[p] (p = target position). */
void k_embed(const float *stat, int ns, const float *aemb, const int *tok, int Sc, int T, int M, float *h,
             cudaStream_t s);
/* y[r] = T(x[r] * rsqrt(mean(x[r]^2) + 1e-6) * w), D = 1024. */
void k_rmsnorm(const float *x, const float *w, int rows, void *y, int f16, cudaStream_t s);
/* Precomputes RoPE (cos, sin) table [Sc][64] as float2 pairs (once per generation, outside the layer loop). */
void k_rope_init(const float *inv, int Sc, float *rope, cudaStream_t s);
/* qkv [M][4096] (T-typed: the GEMM already outputs f16 in the f16 model) -> Q [M][16][128], K [M][8][128]
   (T-typed): per-head RMSNorm on Q and K (math in f32), RoPE from precomputed table. V stays in qkv[:, 3072:]. */
void k_qkv(const void *qkv, int M, int Sc, const float *qn, const float *kn, const float *rope, void *Q, void *K,
           int f16, cudaStream_t s);
/* Per-sequence bidirectional attention, 16 query heads over 8 K/V heads, scale 1/sqrt(128). V is read directly from
   qkv[:, 3072:] (stride 4096). Only writes out[first:M][2048], keeping the full K/V context. */
void k_attn(const void *Q, const void *K, const void *qkv, int M, int Sc, int first, void *out, int f16, cudaStream_t s);
/* out[r][i] = T(silu(gu[r][i]) * gu[r][3072 + i]), gu T-typed, math in f32 */
void k_swiglu(const void *gu, int M, void *out, int f16, cudaStream_t s);
/* Two-level HMMA.16816.F16 -> f32 GEMMs (f16 model): uses the 2x-throughput FP16 Tensor Core path on sm_86 with
   periodic f32 promotion to avoid long-K FP16 drift. Requires K % 128 == 0, N % 512 == 0 (N_out % 256 == 0). */
void k_gemm_h_f16(const void *W, int N, int K, const void *X, int M, void *Y, cudaStream_t s);
void k_gemm_gu_swiglu_f16(const void *W, int N_out, int K, const void *X, int M, void *act, cudaStream_t s);

/* Scoring of one step. lc / lu: logits [T][8 * 1025] of the conditional / unconditional target (lu NULL without
   CFG). pred[c * T + p] = argmax, score[c * T + p] = (max lp - c * lpen) / ptemp + gumbel(u(seed, *step, c * T + p)),
   -inf where tok[p][c] is already revealed (tok NULL: no such mask, for the probe). */
void k_score(const float *lc, const float *lu, int T, float guidance, float lpen, float ptemp, uint64_t seed,
             const int *step, const int *tok, int *pred, float *score, cudaStream_t s);
/* Reveals the k = sched[*step] highest scores (tie: lowest index): tok[p][c] = pred[c * T + p]; then ++*step. */
void k_select(const float *score, const int *pred, int T, const int *sched, int *step, int *tok, cudaStream_t s);

/* --- DAC decoder: time-major activations [rows][channels] */
/* x[t][j] = b0[j] + sum_q tab[q][tok[t][q]][j], j < 256 */
void k_dac_embed(const float *tab, const float *b0, const int *tok, int T, float *x, cudaStream_t s);
/* y = T(snake(x)) with snake(x) = x + sin(a x)^2 / (a + 1e-9) (alpha NULL: y = T(x)); y points to row 0. */
void k_snake(const float *x, int rows, int C, const float *alpha, void *y, int f16, cudaStream_t s);
/* y[r][c] = b[c] */
void k_bias_rows(float *y, int rows, int C, const float *b, cudaStream_t s);
/* out = T(snake(y)) and x += b2 (the bias of the following 1x1 conv accumulates into x) */
void k_snake_bias(const float *y, float *x, int rows, int C, const float *alpha, const float *b2, void *out, int f16,
                  cudaStream_t s);
/* Fused DAC residual unit (snake1 + conv7(d) + b1 + snake2 + conv1x1 + b2 + residual add into out) for C in {32, 64}.
   Returns 1 if launched (out contains updated x), 0 if C is not specialized (caller falls back to cuBLAS). */
int k_dac_resunit(const float *x, float *out, int rows, int C, int d, const float *a1, const float *w1, const float *b1,
                  const float *a2, const float *w2, const float *b2, cudaStream_t s);
/* audio[t] = b + sum_{j<7, c<32} w[j][c] * snake(x[t + j - 3][c]) (zero outside) */
void k_dac_out(const float *x, int rows, const float *alpha, const float *w, const float *b, float *audio,
               cudaStream_t s);

#ifdef __cplusplus
}
#endif
#endif
