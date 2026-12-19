/* post-check: test tool for the post-processing (src/post.c).
 *   post-check post  IN.f32 REF OUT.f32     pv_postprocess (REF < 0 or "none" = no reference)
 *   post-check wav   IN.f32 SR  OUT.wav     pv_wav_write_pcm16
 *   post-check read  IN.wav OUT.f32         pv_wav_read (prints "sr n")
 *   post-check bench IN.f32 REF ITERS       pv_postprocess timing (min and mean, in ms)
 *   post-check batch                        reads post/wav/read commands from stdin, one per line
 * .f32 = raw little-endian float32 samples. */
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/post.h"

static long read_f32(const char *path, float **x) {
    *x = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    long n = sz / 4;
    *x = malloc(sizeof(float) * (size_t)(n > 0 ? n : 1));
    if (!*x || fread(*x, 4, (size_t)n, f) != (size_t)n) {
        fclose(f);
        free(*x);
        *x = NULL;
        return -1;
    }
    fclose(f);
    return n;
}

static int write_f32(const char *path, const float *x, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(x, 4, n, f) == n;
    return (fclose(f) == 0 && ok) ? 0 : -1;
}

/* strtod and then float, since Python passes a double that becomes float32 in numpy */
static float parse_ref(const char *s) { return strcmp(s, "none") ? (float)strtod(s, NULL) : -1.0f; }

static int run(int argc, char **argv) {
    if (argc == 4 && !strcmp(argv[0], "post")) {
        float *x, *y;
        long n = read_f32(argv[1], &x);
        if (n < 0) return fprintf(stderr, "could not read %s\n", argv[1]), 1;
        size_t m = pv_postprocess(x, (size_t)n, 24000, parse_ref(argv[2]), &y);
        int r = y ? write_f32(argv[3], y, m) : -1;
        free(x), free(y);
        return r ? (fprintf(stderr, "failed %s\n", argv[3]), 1) : 0;
    }
    if (argc == 4 && !strcmp(argv[0], "wav")) {
        float *x;
        long n = read_f32(argv[1], &x);
        if (n < 0) return fprintf(stderr, "could not read %s\n", argv[1]), 1;
        int r = pv_wav_write_pcm16(argv[3], x, (size_t)n, atoi(argv[2]));
        free(x);
        return r ? (fprintf(stderr, "failed %s\n", argv[3]), 1) : 0;
    }
    if (argc == 3 && !strcmp(argv[0], "read")) {
        float *x;
        int sr = 0;
        long n = pv_wav_read(argv[1], &x, &sr);
        if (n < 0) return fprintf(stderr, "could not read %s\n", argv[1]), 1;
        int r = write_f32(argv[2], x, (size_t)n);
        printf("%d %ld\n", sr, n);
        free(x);
        return r ? 1 : 0;
    }
    if (argc == 4 && !strcmp(argv[0], "bench")) {
        float *x, *y;
        long n = read_f32(argv[1], &x);
        if (n < 0) return fprintf(stderr, "could not read %s\n", argv[1]), 1;
        float ref = parse_ref(argv[2]);
        int it = atoi(argv[3]);
        double best = 1e30, tot = 0;
        size_t m = 0;
        for (int i = 0; i < it; i++) {
            struct timespec a, b;
            clock_gettime(CLOCK_MONOTONIC, &a);
            m = pv_postprocess(x, (size_t)n, 24000, ref, &y);
            clock_gettime(CLOCK_MONOTONIC, &b);
            free(y);
            double ms = (double)(b.tv_sec - a.tv_sec) * 1e3 + (double)(b.tv_nsec - a.tv_nsec) * 1e-6;
            tot += ms;
            best = ms < best ? ms : best;
        }
        printf("n=%ld (%.2f s) -> %zu samples; pv_postprocess: min %.3f ms, mean %.3f ms (%d iterations)\n", n,
               (double)n / 24000.0, m, best, tot / it, it);
        free(x);
        return 0;
    }
    fprintf(stderr, "usage: post-check post IN.f32 REF OUT.f32 | wav IN.f32 SR OUT.wav | read IN.wav OUT.f32 |"
                    " bench IN.f32 REF ITERS | batch (commands on stdin)\n");
    return 2;
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "batch")) {
        char line[4096];
        int fails = 0;
        while (fgets(line, sizeof line, stdin)) {
            char *v[8];
            int c = 0;
            for (char *t = strtok(line, " \t\r\n"); t && c < 8; t = strtok(NULL, " \t\r\n")) v[c++] = t;
            if (c == 0) continue;
            int r = run(c, v);
            fails += r != 0;
            printf("%s %d\n", r ? "ERR" : "OK", r);
            fflush(stdout);
        }
        return fails ? 1 : 0;
    }
    return run(argc - 1, argv + 1);
}
