/* purevoice: the engine's CLI.
 *
 *   purevoice -m models/omnivoice-f16.pvf -v voices/lucas.pvf -t "Text." -o out.wav [--seed N] [--steps 32]
 *             [--guidance 2] [--duration s] [--speed 1] [--no-post] [--lang pt] [--long] [--repeat N] [--warmup T]
 *   purevoice -m ... -v ... --jsonl < lines.jsonl
 *             many utterances in one process (the model loads once): one per line, {"text": "...", "out": "x.wav",
 *             "seed": 0, "duration": 9.5, "speed": 1, "steps": 32}; only text and out are required, the rest
 *             defaults to the command line. One JSON line per utterance on stdout: {"out", "seconds", "ms"} or
 *             {"out", "error"}.
 *   purevoice -m models/omnivoice-f32.pvf --check tests/ref [--gap g] [--sel s] [--max-diff f] [--max-lp e] ...
 *   purevoice -m models/omnivoice-f16.pvf --bench tests/ref [-n 7]: warm median of generation and decoder per case
 *
 * --check: each tests/ref/case*.pvf (bench/ref_omnivoice.py --dump) holds an already tokenized prompt, the voice, T
 * and the seed. It checks:
 *   - probe: with the target in the reference's step-16 state, the argmax (with CFG) at each position must match
 *     the reference wherever its top-1/top-2 margin exceeds --gap (below that it is a numerical tie), except for a
 *     fraction --max-diff of the positions (0 in f32), and the max log-prob must be within --max-lp of the reference;
 *   - step by step: from each of the reference states, one engine step (with that step's noise and k) must
 *     reach the reference's next state; a difference is accepted only if it is an argmax tie (margin < --gap) or a
 *     position on the top-k boundary (score within --sel of the cutoff). Unexplained ones: at most --max-diff of the
 *     revealed positions (0 in f32). Covers schedule, noise, step counter and selection;
 *   - decoder: audio from the reference tokens with max error relative to peak <= --max-err;
 *   - full generation: fraction of identical final tokens >= --min-match (default 0: report only; a tie in an
 *     early step changes the rest of the generation, even f32 vs f32).
 */
#define _GNU_SOURCE
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "../include/purevoice.h"
#include "../src/post.h"
#include "../src/pvf.h"

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static const void *need(const pvf_file *f, const char *n) {
    const pvf_tensor *t = pvf_find(f, n);
    if (!t) {
        fprintf(stderr, "case is missing %s\n", n);
        exit(1);
    }
    return pvf_data(f, t);
}

/* VRAM of this process (MiB) via nvidia-smi; -1 if unavailable */
static long vram_mib(void) {
    char cmd[128], line[256];
    snprintf(cmd, sizeof cmd, "nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits 2>/dev/null");
    FILE *f = popen(cmd, "r");
    if (!f) return -1;
    long r = -1, me = (long)getpid();
    while (fgets(line, sizeof line, f)) {
        long pid, mib;
        if (sscanf(line, "%ld, %ld", &pid, &mib) == 2 && pid == me) r = mib;
    }
    pclose(f);
    return r;
}

/* --- minimal JSON for --jsonl: one object per line with string or number values --- */
static const char *jws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}
static void put_utf8(char **o, unsigned c) {
    char *q = *o;
    if (c < 0x80) *q++ = (char)c;
    else if (c < 0x800) *q++ = (char)(0xC0 | c >> 6), *q++ = (char)(0x80 | (c & 63));
    else if (c < 0x10000) *q++ = (char)(0xE0 | c >> 12), *q++ = (char)(0x80 | (c >> 6 & 63)), *q++ = (char)(0x80 | (c & 63));
    else
        *q++ = (char)(0xF0 | c >> 18), *q++ = (char)(0x80 | (c >> 12 & 63)), *q++ = (char)(0x80 | (c >> 6 & 63)),
        *q++ = (char)(0x80 | (c & 63));
    *o = q;
}
/* reads a JSON string at p (on the '"'); returns the pointer past it, or NULL. *out is allocated. */
static const char *jstr(const char *p, char **out) {
    if (*p != '"') return NULL;
    char *o = malloc(strlen(p) * 2 + 1), *q = o;
    for (p++; *p && *p != '"'; p++) {
        if (*p != '\\') {
            *q++ = *p;
            continue;
        }
        p++;
        switch (*p) {
        case 'n': *q++ = '\n'; break;
        case 't': *q++ = '\t'; break;
        case 'r': *q++ = '\r'; break;
        case 'b': *q++ = '\b'; break;
        case 'f': *q++ = '\f'; break;
        case 'u': {
            unsigned c = 0;
            if (sscanf(p + 1, "%4x", &c) != 1) goto bad;
            p += 4;
            if (c >= 0xD800 && c < 0xDC00 && p[1] == '\\' && p[2] == 'u') {
                unsigned d = 0;
                if (sscanf(p + 3, "%4x", &d) == 1 && d >= 0xDC00 && d < 0xE000) c = 0x10000 + ((c - 0xD800) << 10) + (d - 0xDC00), p += 6;
            }
            put_utf8(&q, c);
            break;
        }
        case 0: goto bad;
        default: *q++ = *p;
        }
    }
    if (*p != '"') goto bad;
    *q = 0;
    *out = o;
    return p + 1;
bad:
    free(o);
    return NULL;
}
typedef struct {
    char *text, *out;
    double seed, duration, speed, steps;
    int has_seed, has_dur, has_speed, has_steps;
} jitem;
static int jparse(const char *p, jitem *it) {
    memset(it, 0, sizeof *it);
    p = jws(p);
    if (*p++ != '{') return -1;
    for (;;) {
        p = jws(p);
        if (*p == '}') return it->text && it->out ? 0 : -1;
        char *k = NULL;
        if (!(p = jstr(p, &k))) return -1;
        p = jws(p);
        if (*p++ != ':') return free(k), -1;
        p = jws(p);
        if (*p == '"') {
            char *v = NULL;
            if (!(p = jstr(p, &v))) return free(k), -1;
            if (!strcmp(k, "text")) free(it->text), it->text = v;
            else if (!strcmp(k, "out")) free(it->out), it->out = v;
            else free(v);
        } else {
            char *e;
            double d = strtod(p, &e);
            if (e == p) { /* true / false / null: ignored */
                while (*e && *e != ',' && *e != '}') e++;
            }
            if (!strcmp(k, "seed")) it->seed = d, it->has_seed = 1;
            else if (!strcmp(k, "duration")) it->duration = d, it->has_dur = 1;
            else if (!strcmp(k, "speed")) it->speed = d, it->has_speed = 1;
            else if (!strcmp(k, "steps")) it->steps = d, it->has_steps = 1;
            p = e;
        }
        free(k);
        p = jws(p);
        if (*p == ',') p++;
        else if (*p != '}') return -1;
    }
}
static void jout(const char *s) {
    putchar('"');
    for (; *s; s++) {
        unsigned char c = (unsigned char)*s;
        if (c == '"' || c == '\\') printf("\\%c", c);
        else if (c < 0x20) printf("\\u%04x", c);
        else putchar(c);
    }
    putchar('"');
}

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

static int cmp_desc(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return x < y ? 1 : x > y ? -1 : 0;
}

/* step by step: returns the unexplained differences; adds the explained ones to *ties and *edge */
static long steps_check(pv_engine *e, const pvf_file *f, const pv_params *p, int T, double gap_tol, double sel_tol,
                        long *ties, long *edge, long *revealed) {
    const pvf_tensor *ti = pvf_find(f, "case.ids"), *tc = pvf_find(f, "case.codes");
    const int *S = need(f, "case.states");
    const float *G = need(f, "case.gaps"), *SC = need(f, "case.scores");
    int n = 8 * T;
    int32_t *st = malloc((size_t)n * 4), *nx = malloc((size_t)n * 4);
    float *srt = malloc((size_t)n * 4);
    long bad = 0;
    char err[512];
    for (int s = 0; s < p->num_step; s++) {
        const int *P = S + (size_t)s * n, *Rn = S + (size_t)(s + 1) * n; /* [8][T] */
        const float *g = G + (size_t)s * n, *sc = SC + (size_t)s * n;
        for (int c = 0; c < 8; c++)
            for (int t = 0; t < T; t++) st[t * 8 + c] = P[c * T + t];
        if (pv_step_from(e, need(f, "case.ids"), (int)ti->shape[0], need(f, "case.codes"), (int)tc->shape[1], T, st, s,
                         p, nx, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            exit(1);
        }
        int k = 0, m = 0;
        for (int i = 0; i < n; i++) {
            k += P[i] == 1024 && Rn[i] != 1024;
            if (isfinite(sc[i])) srt[m++] = sc[i];
        }
        qsort(srt, m, sizeof *srt, cmp_desc);
        float thr = k > 0 ? srt[k - 1] : INFINITY, nxt = k < m ? srt[k] : -INFINITY;
        *revealed += k;
        for (int c = 0; c < 8; c++)
            for (int t = 0; t < T; t++) {
                int i = c * T + t, E = nx[t * 8 + c];
                if (E == Rn[i]) continue;
                int er = P[i] == 1024 && E != 1024, rr = P[i] == 1024 && Rn[i] != 1024;
                if (er && rr) {
                    if (g[i] < gap_tol) (*ties)++;
                    else bad++;
                } else if (rr && sc[i] - nxt < sel_tol) (*edge)++;
                else if (er && thr - sc[i] < sel_tol) (*edge)++;
                else bad++;
            }
    }
    free(st), free(nx), free(srt);
    return bad;
}

static int check(pv_engine *e, const char *dir, double min_match, double max_err, double gap_tol, double max_lp,
                 double max_diff, double sel_tol, long max_vram) {
    DIR *d = opendir(dir);
    if (!d) {
        fprintf(stderr, "cannot open %s\n", dir);
        return 1;
    }
    char *names[256];
    int n = 0;
    struct dirent *de;
    while ((de = readdir(d)) && n < 256)
        if (!strncmp(de->d_name, "case", 4) && strstr(de->d_name, ".pvf")) names[n++] = strdup(de->d_name);
    closedir(d);
    qsort(names, n, sizeof *names, cmp_str);
    int bad = 0;
    for (int i = 0; i < n; i++) {
        char path[4096], err[512];
        snprintf(path, sizeof path, "%s/%s", dir, names[i]);
        pvf_file f;
        if (pvf_open(&f, path, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        const pvf_tensor *ti = pvf_find(&f, "case.ids"), *tc = pvf_find(&f, "case.codes"),
                         *traw = pvf_find(&f, "case.raw");
        int T = *(const int *)need(&f, "case.T"), steps = *(const int *)need(&f, "case.steps");
        long long seed = *(const long long *)need(&f, "case.seed");
        const int *ref = need(&f, "case.tokens"); /* [8][T] */
        pv_params p;
        pv_params_default(&p);
        p.seed = (uint64_t)seed, p.num_step = steps;
        int32_t *tok = malloc((size_t)T * 8 * 4);
        pv_stats st;
        double t0 = now_ms();
        if (pv_generate_tokens(e, need(&f, "case.ids"), (int)ti->shape[0], need(&f, "case.codes"), (int)tc->shape[1],
                               T, &p, tok, &st, err, sizeof err)) {
            fprintf(stderr, "%s: %s\n", names[i], err);
            return 1;
        }
        double t1 = now_ms();
        int same = 0;
        for (int c = 0; c < 8; c++)
            for (int t = 0; t < T; t++) same += tok[t * 8 + c] == ref[c * T + t];
        double frac = same / (8.0 * T);
        /* decoder on the reference tokens */
        for (int c = 0; c < 8; c++)
            for (int t = 0; t < T; t++) tok[t * 8 + c] = ref[c * T + t];
        float *wav;
        long ns = pv_decode(e, tok, T, &wav, err, sizeof err);
        double t2 = now_ms();
        if (ns < 0 || (size_t)ns != traw->shape[0]) {
            fprintf(stderr, "%s: decoder produced %ld samples, reference %u (%s)\n", names[i], ns, traw->shape[0], err);
            return 1;
        }
        const float *rw = pvf_data(&f, traw);
        double pk = 0, me = 0;
        for (long k = 0; k < ns; k++) {
            pk = fmax(pk, fabs(rw[k]));
            me = fmax(me, fabs(wav[k] - rw[k]));
        }
        /* probe at the step-16 state */
        const int *sref = need(&f, "case.state"), *pref = need(&f, "case.pred");
        const float *lref = need(&f, "case.lpmax"), *gref = need(&f, "case.gap");
        int32_t *state = malloc((size_t)T * 8 * 4), *pp = malloc((size_t)T * 8 * 4);
        float *lp = malloc((size_t)T * 8 * 4);
        for (int c = 0; c < 8; c++)
            for (int t = 0; t < T; t++) state[t * 8 + c] = sref[c * T + t];
        if (pv_probe(e, need(&f, "case.ids"), (int)ti->shape[0], need(&f, "case.codes"), (int)tc->shape[1], T, state,
                     &p, pp, lp, err, sizeof err)) {
            fprintf(stderr, "%s: %s\n", names[i], err);
            return 1;
        }
        int ndiff = 0, nreal = 0;
        double lpe = 0, lpm = 0, mingap = 1e9;
        for (int k = 0; k < 8 * T; k++) {
            if (pp[k] != pref[k]) {
                ndiff++;
                if (gref[k] > gap_tol) nreal++;
                mingap = fmin(mingap, gref[k]);
            }
            double d0 = fabs(lp[k] - lref[k]);
            lpe = fmax(lpe, d0), lpm += d0;
        }
        lpm /= 8.0 * T;
        long ties = 0, edge = 0, rev = 0;
        long un = steps_check(e, &f, &p, T, gap_tol, sel_tol, &ties, &edge, &rev);
        double t3 = now_ms();
        int ok = frac >= min_match && me / pk <= max_err && nreal <= max_diff * 8 * T && lpe <= max_lp &&
                 un <= max_diff * rev;
        bad += !ok;
        printf("%s %s: step by step (%d steps, %.1f s): %ld unexplained differences, %ld argmax ties, "
               "%ld on the top-k boundary\n",
               ok ? "ok  " : "FAIL", names[i], steps, (t3 - t2) / 1e3, un, ties, edge);
        printf("%s %s: T=%d Sc=%d M=%d | probe: argmax differs at %d/%d (%d with margin > %.0e), |dlp| max %.1e "
               "mean %.1e | decoder: rel err %.1e | generation: identical tokens %.2f%% | %.0f ms + decoder %.0f ms\n",
               ok ? "ok  " : "FAIL", names[i], T, st.Sc, st.M, ndiff, 8 * T, nreal, gap_tol, lpe, lpm, me / pk,
               frac * 100, t1 - t0, t2 - t1);
        free(state), free(pp), free(lp);
        fflush(stdout);
        free(tok);
        free(wav);
        pvf_close(&f);
        free(names[i]);
    }
    long vm = vram_mib();
    int vbad = max_vram > 0 && vm > max_vram;
    printf("%s: %d/%d cases; process VRAM %ld MiB%s\n", bad || vbad ? "FAILED" : "OK", n - bad, n, vm,
           vbad ? " (above the limit)" : "");
    return bad != 0 || vbad;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static int bench(pv_engine *e, const char *dir, int reps) {
    for (int i = 0; i < 64; i++) {
        char path[4096], err[512];
        snprintf(path, sizeof path, "%s/case%d.pvf", dir, i);
        pvf_file f;
        if (pvf_open(&f, path, err, sizeof err)) break;
        const pvf_tensor *ti = pvf_find(&f, "case.ids"), *tc = pvf_find(&f, "case.codes");
        int T = *(const int *)need(&f, "case.T");
        pv_params p;
        pv_params_default(&p);
        p.seed = (uint64_t)*(const long long *)need(&f, "case.seed");
        int32_t *tok = malloc((size_t)T * 8 * 4);
        double tg[64], td[64], tp[64];
        pv_stats st;
        for (int r = 0; r < reps + 1; r++) {
            double t0 = now_ms();
            if (pv_generate_tokens(e, need(&f, "case.ids"), (int)ti->shape[0], need(&f, "case.codes"),
                                   (int)tc->shape[1], T, &p, tok, &st, err, sizeof err)) {
                fprintf(stderr, "%s\n", err);
                return 1;
            }
            double t1 = now_ms();
            float *wav;
            if (pv_decode(e, tok, T, &wav, err, sizeof err) < 0) {
                fprintf(stderr, "%s\n", err);
                return 1;
            }
            double t2 = now_ms();
            free(wav);
            if (r) tg[r - 1] = t1 - t0, td[r - 1] = t2 - t1, tp[r - 1] = st.ms_steps;
        }
        qsort(tg, reps, sizeof *tg, cmp_d), qsort(td, reps, sizeof *td, cmp_d), qsort(tp, reps, sizeof *tp, cmp_d);
        printf("case%d: T=%d (%.1f s) Sc=%d M=%d | generation %.1f ms (steps %.1f ms = %.2f ms/step) | decoder %.1f ms | "
               "total %.1f ms\n",
               i, T, T / 25.0, st.Sc, st.M, tg[reps / 2], tp[reps / 2], tp[reps / 2] / p.num_step, td[reps / 2],
               tg[reps / 2] + td[reps / 2]);
        fflush(stdout);
        free(tok);
        pvf_close(&f);
    }
    return 0;
}

static void usage(void) {
    fprintf(stderr, "usage: purevoice -m model.pvf -v voice.pvf -t \"text\" -o out.wav [options]\n"
                    "       purevoice -m model.pvf --check tests/ref [--gap g] [--sel s] [--max-diff f] [--max-lp e] [--max-err e] [--min-match f]\n");
    exit(2);
}

int main(int argc, char **argv) {
    const char *model = NULL, *voice = NULL, *text = NULL, *out = NULL, *chk = NULL, *bch = NULL;
    int reps = 7;
    double min_match = 0, max_err = 1e-4, gap_tol = 1e-3, max_lp = 1e-3, max_diff = 0, sel_tol = 1e-3;
    long max_vram = 0;
    int jsonl = 0, warm = 0;
    int repeat = 1;
    pv_params p;
    pv_params_default(&p);
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
#define ARG (i + 1 < argc ? argv[++i] : (usage(), ""))
        if (!strcmp(a, "-m")) model = ARG;
        else if (!strcmp(a, "-v")) voice = ARG;
        else if (!strcmp(a, "-t")) text = ARG;
        else if (!strcmp(a, "-o")) out = ARG;
        else if (!strcmp(a, "--check")) chk = ARG;
        else if (!strcmp(a, "--bench")) bch = ARG;
        else if (!strcmp(a, "-n")) reps = atoi(ARG);
        else if (!strcmp(a, "--min-match")) min_match = atof(ARG);
        else if (!strcmp(a, "--max-err")) max_err = atof(ARG);
        else if (!strcmp(a, "--gap")) gap_tol = atof(ARG);
        else if (!strcmp(a, "--max-lp")) max_lp = atof(ARG);
        else if (!strcmp(a, "--max-diff")) max_diff = atof(ARG);
        else if (!strcmp(a, "--sel")) sel_tol = atof(ARG);
        else if (!strcmp(a, "--max-vram-mib")) max_vram = atol(ARG);
        else if (!strcmp(a, "--jsonl")) jsonl = 1;
        else if (!strcmp(a, "--warmup")) warm = atoi(ARG);
        else if (!strcmp(a, "--long")) p.allow_long = 1;
        else if (!strcmp(a, "--seed")) p.seed = strtoull(ARG, NULL, 10);
        else if (!strcmp(a, "--steps")) p.num_step = atoi(ARG);
        else if (!strcmp(a, "--guidance")) p.guidance = (float)atof(ARG);
        else if (!strcmp(a, "--duration")) p.duration = atof(ARG);
        else if (!strcmp(a, "--speed")) p.speed = atof(ARG);
        else if (!strcmp(a, "--lang")) p.lang = ARG;
        else if (!strcmp(a, "--no-post")) p.postprocess = 0;
        else if (!strcmp(a, "--repeat")) repeat = atoi(ARG);
        else usage();
#undef ARG
    }
    if (!model) usage();
    char err[512];
    double t0 = now_ms();
    pv_engine *e = pv_open(model, err, sizeof err);
    if (!e) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    fprintf(stderr, "model %s (%s): %.0f MiB of weights on the GPU, load %.0f ms\n", model, pv_is_f16(e) ? "f16" : "f32",
            pv_vram_weights(e) / 1048576.0, now_ms() - t0);
    if (bch) {
        int r = bench(e, bch, reps < 1 ? 1 : reps > 64 ? 64 : reps);
        pv_close(e);
        return r;
    }
    if (chk) {
        int r = check(e, chk, min_match, max_err, gap_tol, max_lp, max_diff, sel_tol, max_vram);
        pv_close(e);
        return r;
    }
    if (!voice || (!jsonl && (!text || !out))) usage();
    if (warm > 0) {
        double tw = now_ms();
        if (pv_warmup(e, warm, err, sizeof err)) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        fprintf(stderr, "warmup %.0f ms\n", now_ms() - tw);
    }
    pv_voice *v = pv_voice_open(voice, err, sizeof err);
    if (!v) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    if (jsonl) {
        size_t cap = 0;
        char *line = NULL;
        int fails = 0;
        while (getline(&line, &cap, stdin) > 0) {
            if (!*jws(line)) continue;
            jitem it;
            pv_params q = p;
            if (jparse(line, &it)) {
                printf("{\"error\": \"invalid JSON line\"}\n");
                fflush(stdout);
                fails++;
                free(it.text), free(it.out);
                continue;
            }
            if (it.has_seed) q.seed = (uint64_t)it.seed;
            if (it.has_dur) q.duration = it.duration;
            if (it.has_speed) q.speed = it.speed;
            if (it.has_steps) q.num_step = (int)it.steps;
            float *audio = NULL;
            pv_stats st;
            long n = pv_generate(e, v, it.text, &q, &audio, &st, err, sizeof err);
            printf("{\"out\": ");
            jout(it.out);
            if (n < 0 || pv_wav_write_pcm16(it.out, audio, (size_t)n, 24000)) {
                printf(", \"error\": ");
                jout(n < 0 ? err : "failed to write the WAV");
                fails++;
            } else {
                printf(", \"seconds\": %.3f, \"ms\": %.1f", n / 24000.0, st.ms_total);
            }
            printf("}\n");
            fflush(stdout);
            free(audio), free(it.text), free(it.out);
        }
        free(line);
        fprintf(stderr, "process VRAM: %ld MiB\n", vram_mib());
        pv_voice_close(v);
        pv_close(e);
        return fails ? 1 : 0;
    }
    float *audio = NULL;
    long n = -1;
    for (int r = 0; r < repeat; r++) {
        free(audio);
        pv_stats st;
        n = pv_generate(e, v, text, &p, &audio, &st, err, sizeof err);
        if (n < 0) {
            fprintf(stderr, "%s\n", err);
            return 1;
        }
        fprintf(stderr,
                "T=%d (%.2f s) Sc=%d M=%d | prep %.1f ms, steps %.1f ms (%.2f/step), decoder %.1f ms, post %.1f ms "
                "| total %.1f ms -> %.2f s of audio\n",
                st.T, st.T / 25.0, st.Sc, st.M, st.ms_prep, st.ms_steps, st.ms_steps / p.num_step, st.ms_decode,
                st.ms_post, st.ms_total, n / 24000.0);
    }
    if (pv_wav_write_pcm16(out, audio, (size_t)n, 24000)) {
        fprintf(stderr, "failed to write %s\n", out);
        return 1;
    }
    free(audio);
    pv_voice_close(v);
    pv_close(e);
    return 0;
}
