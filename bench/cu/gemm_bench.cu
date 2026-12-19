// Microbenchmark of one step's GEMMs in cuBLAS: f32 vs f16 output (always f32 accumulation), beta 0 vs 1.
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
struct G { int N, K; const char *nm; };
int main() {
    cublasHandle_t h; cublasCreate(&h);
    void *ws; cudaMalloc(&ws, 32 << 20); cublasSetWorkspace(h, ws, 32 << 20);
    G gs[] = {{4096, 1024, "qkv"}, {1024, 2048, "o"}, {6144, 1024, "gu"}, {1024, 3072, "down"}};
    size_t big = (size_t)4096 * 8200;
    void *A, *W, *C; cudaMalloc(&A, big * 2); cudaMalloc(&W, big * 2); cudaMalloc(&C, big * 4);
    cudaMemset(A, 0, big * 2); cudaMemset(W, 0, big * 2); cudaMemset(C, 0, big * 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int M : {574, 1051, 1429}) {
        printf("M=%d\n", M);
        double tot[3] = {0, 0, 0};
        for (auto &g : gs) {
            const char *mode[3] = {"f32 out b0", "f32 out b1", "f16 out b0"};
            for (int md = 0; md < 3; md++) {
                float one = 1, beta = md == 1 ? 1.f : 0.f;
                cudaDataType ct = md == 2 ? CUDA_R_16F : CUDA_R_32F;
                std::vector<float> ts;
                for (int it = 0; it < 30; it++) {
                    cudaEventRecord(e0);
                    for (int r = 0; r < 10; r++)
                        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, g.N, M, g.K, &one, W, CUDA_R_16F, g.K, A, CUDA_R_16F, g.K, &beta, C, ct, g.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    cudaEventRecord(e1); cudaEventSynchronize(e1);
                    float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms / 10);
                }
                std::sort(ts.begin(), ts.end());
                double us = ts[ts.size() / 2] * 1000;
                tot[md] += us;
                printf("  %-5s %s: %7.1f us  %5.1f TFLOPS\n", g.nm, mode[md], us, 2.0 * M * g.N * g.K / us / 1e6);
            }
        }
        printf("  28 layers: f32/b0 %.1f ms  f32/b1 %.1f ms  f16/b0 %.1f ms\n", tot[0] * 28 / 1e3, tot[1] * 28 / 1e3, tot[2] * 28 / 1e3);
    }
}
