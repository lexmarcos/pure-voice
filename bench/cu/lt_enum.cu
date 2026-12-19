// Full enumeration of cuBLASLt algorithms (tile x split-K x stages x swizzle) for the N=1024 GEMMs.
#include <cublasLt.h>
#include <stdio.h>
#include <vector>
#include <algorithm>
static float timeit(cudaEvent_t a, cudaEvent_t b, auto fn, int it = 7) {
    std::vector<float> v;
    for (int i = 0; i < it; i++) { cudaEventRecord(a); for (int r = 0; r < 4; r++) fn(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b); v.push_back(ms * 250); }
    std::sort(v.begin(), v.end()); return v[v.size() / 2];
}
int main() {
    cublasLtHandle_t lt; cublasLtCreate(&lt);
    size_t wsn = 64 << 20; void *ws; cudaMalloc(&ws, wsn);
    size_t big = (size_t)4096 * 8200; void *A, *W, *C; cudaMalloc(&A, big * 2); cudaMalloc(&W, big * 2); cudaMalloc(&C, big * 4);
    cudaMemset(A, 0, big * 2); cudaMemset(W, 0, big * 2); cudaMemset(C, 0, big * 4);
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    struct { int N, K; const char *nm; } gs[] = {{1024, 2048, "o"}, {1024, 3072, "down"}};
    for (int M : {574, 1051, 1429}) for (auto &g : gs) {
        float one = 1, beta = 1;
        cublasLtMatmulDesc_t d; cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta);
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb);
        cublasLtMatrixLayout_t la, lb, lc;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, g.K, g.N, g.K); cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, g.K, M, g.K); cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, g.N, M, g.N);
        int ids[256], nid = 0;
        cublasLtMatmulAlgoGetIds(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F, 256, ids, &nid);
        float best = 1e9; char desc[128] = "";
        int tried = 0;
        for (int a = 0; a < nid; a++) {
            cublasLtMatmulAlgo_t al; cublasLtMatmulAlgoInit(lt, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUDA_R_32F, ids[a], &al);
            size_t sz; int tiles[128]; cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_TILE_IDS, tiles, sizeof tiles, &sz);
            int nt = sz / sizeof(int); if (!nt) { tiles[0] = CUBLASLT_MATMUL_TILE_UNDEFINED; nt = 1; }
            int stages[64]; cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_STAGES_IDS, stages, sizeof stages, &sz);
            int ns = sz / sizeof(int); if (!ns) { stages[0] = CUBLASLT_MATMUL_STAGES_UNDEFINED; ns = 1; }
            int splitk_sup; cublasLtMatmulAlgoCapGetAttribute(&al, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT, &splitk_sup, sizeof splitk_sup, &sz);
            for (int t = 0; t < nt; t++) for (int s = 0; s < ns; s++) for (int sk : {1, 2, 3, 4, 6}) for (int sw : {0, 1}) {
                if (sk > 1 && !splitk_sup) continue;
                cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_TILE_ID, &tiles[t], sizeof(int));
                cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages[s], sizeof(int));
                cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(int));
                cublasLtMatmulAlgoConfigSetAttribute(&al, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(int));
                cublasLtMatmulHeuristicResult_t hr;
                if (cublasLtMatmulAlgoCheck(lt, d, la, lb, lc, lc, &al, &hr) != CUBLAS_STATUS_SUCCESS || hr.workspaceSize > wsn) continue;
                if (cublasLtMatmul(lt, d, &one, W, la, A, lb, &beta, C, lc, C, lc, &al, ws, wsn, 0) != CUBLAS_STATUS_SUCCESS ||
                    cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
                tried++;
                float tm = timeit(e0, e1, [&] { cublasLtMatmul(lt, d, &one, W, la, A, lb, &beta, C, lc, C, lc, &al, ws, wsn, 0); }, 3);
                if (tm < best) { tm = timeit(e0, e1, [&] { cublasLtMatmul(lt, d, &one, W, la, A, lb, &beta, C, lc, C, lc, &al, ws, wsn, 0); });
                    if (tm < best) { best = tm; snprintf(desc, sizeof desc, "algo %d tile %d stages %d splitk %d swz %d", ids[a], tiles[t], stages[s], sk, sw); } }
            }
        }
        printf("M=%4d %-4s: best of %d configs: %6.1f us = %4.1f TFLOPS (%s)\n", M, g.nm, tried, best, 2.0 * M * g.N * g.K / best / 1e6, desc);
        fflush(stdout);
    }
}
