/* purevoice-tune: measures, on this GPU, the fastest cuBLASLt configuration for each backbone GEMM and each
 * 64-row bucket of M, and writes the table the engine uses (src/gemm.h).
 *
 *   purevoice-tune -o models/omnivoice-f16.pvf.tune [--max-m 3072]
 *
 * Shapes: qkv (4096 x 1024, f16 output), o (1024 x 2048), gu (6144 x 1024, f16 output), down (1024 x 3072),
 * heads (8200 x 1024).
 * Resumes an existing table (only measures the missing buckets). Takes a few minutes; rerun after changing GPU, driver
 * or CUDA version (the engine rejects a table from another cuBLASLt version and falls back to the heuristic).
 */
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/gemm.h"

int main(int argc, char **argv) {
    const char *out = NULL;
    int maxm = 3072;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) out = argv[++i];
        else if (!strcmp(argv[i], "--max-m") && i + 1 < argc) maxm = atoi(argv[++i]);
        else {
            fprintf(stderr, "usage: purevoice-tune -o table.tune [--max-m 3072]\n");
            return 2;
        }
    }
    if (!out) {
        fprintf(stderr, "usage: purevoice-tune -o table.tune [--max-m 3072]\n");
        return 2;
    }
    cudaStream_t s;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    char err[256];
    pv_gemm *g = pv_gemm_create(s, err, sizeof err);
    if (!g) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    pv_gemm_load(g, out); /* resume an existing table */
    size_t big = (size_t)8200 * 3072;
    void *W, *X;
    float *Y;
    unsigned short *h = malloc(big * 2);
    for (size_t i = 0; i < big; i++) h[i] = 0x2000 | (unsigned short)((i * 2654435761u >> 7) & 0x83ff); /* |x| < 0.01 */
    if (cudaMalloc(&W, big * 2) || cudaMalloc(&X, (size_t)maxm * 3072 * 2) || cudaMalloc((void **)&Y, (size_t)maxm * 8200 * 4)) {
        fprintf(stderr, "out of VRAM\n");
        return 1;
    }
    cudaMemcpy(W, h, big * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(X, h, (size_t)maxm * 3072 * 2, cudaMemcpyHostToDevice);
    cudaMemset(Y, 0, (size_t)maxm * 8200 * 4);
    free(h);
    /* qkv and gu output f16 (mode 2): the following kernels (QK-norm/RoPE, SwiGLU) read half the bytes */
    static const struct { int N, K, mode; const char *nm; } S[] = {{4096, 1024, 2, "qkv"},
                                                                 {1024, 2048, 1, "o"},
                                                                 {6144, 1024, 2, "gu"},
                                                                 {1024, 3072, 1, "down"},
                                                                 {8200, 1024, 1, "heads"}};
    double tot_h = 0, tot_b = 0;
    for (int m = PV_GEMM_MSTEP; m <= maxm; m += PV_GEMM_MSTEP) {
        printf("M=%4d:", m);
        for (int i = 0; i < 5; i++) {
            if (pv_gemm_has(g, S[i].mode, S[i].N, S[i].K, m)) continue; /* already measured (resumed table) */
            double hu, bu = pv_gemm_tune(g, S[i].mode, W, S[i].N, S[i].K, X, m, Y, &hu);
            printf("  %s %.0f->%.0f us", S[i].nm, hu, bu);
            if (bu > 0 && hu > 0) tot_h += hu, tot_b += bu;
        }
        printf("\n");
        fflush(stdout);
        pv_gemm_save(g, out);
    }
    printf("%s: %d entries; sum of measured GEMMs: heuristic %.1f ms -> table %.1f ms (%.0f%% less)\n", out,
           pv_gemm_entries(g), tot_h / 1e3, tot_b / 1e3, 100 * (1 - tot_b / tot_h));
    pv_gemm_destroy(g);
    return 0;
}
