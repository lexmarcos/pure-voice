// How much the best cuBLASLt algorithm (heuristic, 64 candidates, timed) gains over the default cublasGemmEx
// on one step's GEMMs. f16 x f16 -> f32, f32 accumulation.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <vector>
#include <algorithm>
static float timeit(cudaEvent_t a, cudaEvent_t b, auto fn) {
    std::vector<float> v;
    for (int it = 0; it < 15; it++) { cudaEventRecord(a); for (int r = 0; r < 5; r++) fn(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms * 200); }
    std::sort(v.begin(), v.end()); return v[v.size() / 2];  // us
}
int main() {
    cublasLtHandle_t lt; cublasLtCreate(&lt); cublasHandle_t h; cublasCreate(&h);
    size_t wsn = 32 << 20; void *ws; cudaMalloc(&ws, wsn); cublasSetWorkspace(h, ws, wsn);
    size_t big = (size_t)4096 * 8200; void *A, *W, *C; cudaMalloc(&A, big * 2); cudaMalloc(&W, big * 2); cudaMalloc(&C, big * 4);
    cudaMemset(A, 0, big * 2); cudaMemset(W, 0, big * 2);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    struct { int N, K; const char *nm; } gs[] = {{4096, 1024, "qkv"}, {1024, 2048, "o"}, {6144, 1024, "gu"}, {1024, 3072, "down"}};
    for (int M : {574, 1051, 1429}) {
        double t0 = 0, t1 = 0;
        for (auto &g : gs) {
            float one = 1, beta = (g.N == 1024) ? 1.f : 0.f;
            float base = timeit(e0, e1, [&] { cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, g.N, M, g.K, &one, W, CUDA_R_16F, g.K, A, CUDA_R_16F, g.K, &beta, C, CUDA_R_32F, g.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT); });
            cublasLtMatmulDesc_t d; cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
            cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
            cublasLtMatrixLayout_t la, lb, lc;
            cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, g.K, g.N, g.K); cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, g.K, M, g.K); cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, g.N, M, g.N);
            cublasLtMatmulPreference_t pr; cublasLtMatmulPreferenceCreate(&pr);
            cublasLtMatmulPreferenceSetAttribute(pr, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsn, sizeof wsn);
            cublasLtMatmulHeuristicResult_t res[64]; int n = 0;
            cublasLtMatmulAlgoGetHeuristic(lt, d, la, lb, lc, lc, pr, 64, res, &n);
            float best = 1e9; int bi = -1;
            for (int i = 0; i < n; i++) {
                if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                float t = timeit(e0, e1, [&] { cublasLtMatmul(lt, d, &one, W, la, A, lb, &beta, C, lc, C, lc, &res[i].algo, ws, wsn, 0); });
                if (t < best) best = t, bi = i;
            }
            printf("M=%4d %-4s: cublasGemmEx %6.1f us | best Lt (%d candidates, #%d) %6.1f us = %4.1f TFLOPS\n", M, g.nm, base, n, bi, best, 2.0 * M * g.N * g.K / best / 1e6);
            t0 += base, t1 += best;
        }
        printf("M=%4d: 28 layers %.1f -> %.1f ms\n", M, t0 * 28 / 1e3, t1 * 28 / 1e3);
    }
}
