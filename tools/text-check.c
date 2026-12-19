/* text-check: JSONL requests on stdin, JSONL results on stdout (used by tests/text_check.py).
 * Texts are sent as hexadecimal (raw UTF-8 bytes: lets invalid UTF-8 and any control character through).
 *   {"op":"tok","text":HEX[,"cap":N]}                                 -> {"ids":[...]} or {"ids":null}
 *   {"op":"prompt","lang":HEX|null,"ref":HEX|null,"text":HEX,"denoise":0|1} -> {"ids":[...]} or {"ids":null}
 *   {"op":"dur","text":HEX,"ref":HEX|null,"n":N}                     -> {"dur":DOUBLE (%.17g)}
 *   {"op":"bench","text":HEX,"iters":N}                               -> {"us_tok":..,"us_prompt":..,"us_dur":..}
 * Usage: text-check models/text.pvf < requests.jsonl
 */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "../src/pvf.h"
#include "../src/text.h"

/* value of field key: returns 1 and *str (allocated; NULL if null) for text, or *num for a number; 0 if absent */
static int field(const char *line, const char *key, char **str, long *num) {
    char pat[64];
    snprintf(pat, sizeof pat, "\"%s\":", key);
    const char *p = strstr(line, pat);
    if (!p) return 0;
    p += strlen(pat);
    while (*p == ' ') p++;
    if (str) *str = NULL;
    if (!strncmp(p, "null", 4)) return 1;
    if (*p == '"') {
        const char *e = strchr(p + 1, '"');
        if (!e || !str) return 0;
        const size_t n = (size_t)(e - p - 1);
        *str = malloc(n + 1);
        memcpy(*str, p + 1, n);
        (*str)[n] = 0;
        return 1;
    }
    if (num) *num = strtol(p, NULL, 10);
    return 1;
}

static char *unhex(const char *h) {
    if (!h) return NULL;
    const size_t n = strlen(h) / 2;
    char *s = malloc(n + 1);
    for (size_t i = 0; i < n; i++) {
        unsigned v;
        sscanf(h + 2 * i, "%2x", &v);
        s[i] = (char)v;
    }
    s[n] = 0;
    return s;
}

static char *get_text(const char *line, const char *key) {
    char *h = NULL;
    if (!field(line, key, &h, NULL)) return NULL;
    char *s = unhex(h);
    free(h);
    return s;
}

static void print_ids(int n, const int32_t *ids) {
    if (n < 0) {
        fputs("{\"ids\":null}\n", stdout);
        return;
    }
    fputs("{\"ids\":[", stdout);
    for (int i = 0; i < n; i++) printf(i ? ",%d" : "%d", ids[i]);
    fputs("]}\n", stdout);
}

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s file.pvf < requests.jsonl\n", argv[0]);
        return 2;
    }
    char err[256];
    pvf_file f;
    if (pvf_open(&f, argv[1], err, sizeof err)) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    double t0 = now();
    pv_text *t = pv_text_open(&f, err, sizeof err);
    const double t_open = now() - t0;
    pvf_close(&f); /* the tables were copied */
    if (!t) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    fprintf(stderr, "pv_text_open: %.2f ms\n", t_open * 1e3);
    char *line = NULL;
    size_t lcap = 0;
    while (getline(&line, &lcap, stdin) > 0) {
        char *op = NULL;
        field(line, "op", &op, NULL);
        if (!op) {
            fputs("{\"error\":\"missing op\"}\n", stdout);
            continue;
        }
        char *text = get_text(line, "text");
        const size_t tl = text ? strlen(text) : 0;
        const int cap = (int)(tl * 2 + 256);
        int32_t *ids = malloc((size_t)cap * sizeof *ids);
        if (!strcmp(op, "tok")) {
            long c = cap;
            field(line, "cap", NULL, &c);
            print_ids(pv_tokenize(t, text, ids, (int)c), ids);
        } else if (!strcmp(op, "prompt")) {
            char *lang = get_text(line, "lang"), *ref = get_text(line, "ref");
            long dn = 0;
            field(line, "denoise", NULL, &dn);
            const int cap2 = cap + (int)(ref ? strlen(ref) : 0) * 2 + (int)(lang ? strlen(lang) : 0) * 2;
            int32_t *ids2 = malloc((size_t)cap2 * sizeof *ids2);
            print_ids(pv_build_prompt(t, lang, ref, text, (int)dn, ids2, cap2), ids2);
            free(ids2);
            free(lang);
            free(ref);
        } else if (!strcmp(op, "dur")) {
            char *ref = get_text(line, "ref");
            long n = 0;
            field(line, "n", NULL, &n);
            printf("{\"dur\":%.17g}\n", pv_estimate_duration(t, text, ref, (int)n));
            free(ref);
        } else if (!strcmp(op, "bench")) {
            long it = 1000;
            field(line, "iters", NULL, &it);
            const char *ref = "Foi essa curiosidade que me fez ir atrás dos dados. E logo percebi um problema. As "
                              "informações estavam espalhadas por vários sites, como o IBGE,";
            const int cap2 = cap + 1024;
            int32_t *ids2 = malloc((size_t)cap2 * sizeof *ids2);
            volatile double sink = 0;
            double a = now();
            for (long i = 0; i < it; i++) sink += pv_tokenize(t, text, ids, cap);
            const double us_tok = (now() - a) / (double)it * 1e6;
            a = now();
            for (long i = 0; i < it; i++) sink += pv_build_prompt(t, "pt", ref, text, 1, ids2, cap2);
            const double us_prompt = (now() - a) / (double)it * 1e6;
            a = now();
            for (long i = 0; i < it; i++) sink += pv_estimate_duration(t, text, ref, 221);
            const double us_dur = (now() - a) / (double)it * 1e6;
            printf("{\"us_tok\":%.3f,\"us_prompt\":%.3f,\"us_dur\":%.3f,\"n_tok\":%d,\"open_ms\":%.3f}\n", us_tok,
                   us_prompt, us_dur, pv_tokenize(t, text, ids, cap), t_open * 1e3);
            (void)sink;
            free(ids2);
        } else {
            fputs("{\"error\":\"unknown op\"}\n", stdout);
        }
        fflush(stdout);
        free(ids);
        free(text);
        free(op);
    }
    free(line);
    pv_text_close(t);
    return 0;
}
