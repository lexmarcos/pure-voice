/* pure-voice: inference engine for OmniVoice (k2-fsa) in C + CUDA, for an RTX 3080. */
#ifndef PUREVOICE_H
#define PUREVOICE_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct pv_engine pv_engine;
typedef struct pv_voice pv_voice;

/* Defaults are those of OmniVoiceGenerationConfig (what the studio uses). */
typedef struct {
    int num_step;               /* 32 */
    float guidance;             /* 2.0 (0 disables CFG and the unconditional sequence) */
    float layer_penalty;        /* 5.0 */
    float position_temperature; /* 5.0 (0: no noise, deterministic selection by score) */
    uint64_t seed;              /* 0 */
    double duration;            /* seconds; <= 0: estimated from text (RuleDurationEstimator). T = int(duration * 25) */
    double speed;               /* 1.0; only applies without duration (as in generate: estimate / speed) */
    int denoise;                /* 1: <|denoise|> in the prompt (with a reference voice) */
    int postprocess;            /* 1: removes long silences, reference volume, fade and 0.1 s margin */
    const char *lang;           /* "pt"; NULL: no language */
    int allow_long;             /* 0: rejects targets above 30 s (OmniVoice would split the text into chunks; the engine
                                   does not split yet). 1: generates in a single pass */
} pv_params;

typedef struct {
    int n_txt, R, T, Sc, M;     /* text tokens, reference and target frames, cond and total rows */
    double ms_prep, ms_steps, ms_decode, ms_post, ms_total;
} pv_stats;

void pv_params_default(pv_params *p);

pv_engine *pv_open(const char *model_path, char *err, size_t errlen);
/* Allocates the arenas for T target frames and runs the kernels once (one step and a short decoder): the 1st
   utterance comes out as fast as the following ones. ~0.1 s. */
int pv_warmup(pv_engine *e, int T, char *err, size_t errlen);
void pv_close(pv_engine *e);
/* weight bytes on the GPU and whether the model is f16 */
size_t pv_vram_weights(const pv_engine *e);
int pv_is_f16(const pv_engine *e);

pv_voice *pv_voice_open(const char *path, char *err, size_t errlen);
void pv_voice_close(pv_voice *v);
const char *pv_voice_text(const pv_voice *v);
int pv_voice_frames(const pv_voice *v);

/* Text -> 24 kHz audio. *out is allocated with malloc. Returns the number of samples or -1 (message in err). */
long pv_generate(pv_engine *e, const pv_voice *v, const char *text, const pv_params *p, float **out, pv_stats *st,
                 char *err, size_t errlen);

/* Parts, for verification and tests:
   pv_generate_tokens: already tokenized text prompt (ids[n_txt]), voice (codes [8][R], may be NULL with R = 0) and
   T frames -> tokens [T][8]. pv_decode: tokens [T][8] -> raw decoder audio (T * 960 samples, no post-processing). */
int pv_generate_tokens(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T,
                       const pv_params *p, int32_t *tokens, pv_stats *st, char *err, size_t errlen);
long pv_decode(pv_engine *e, const int32_t *tokens, int T, float **out, char *err, size_t errlen);
/* Probe (verification): one forward with the target in state [T][8] (ids 0..1023 or 1024 = mask) ->
   pred[c * T + p] = argmax of the CFG log-prob (excluding the mask class), lpmax[c * T + p] = its value. */
int pv_probe(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T, const int32_t *state,
             const pv_params *p, int32_t *pred, float *lpmax, char *err, size_t errlen);
/* Verification: one full step (forward, scoring with the noise of step `step`, selection) from the state
   state [T][8] -> next [T][8]. */
int pv_step_from(pv_engine *e, const int32_t *ids, int n_txt, const int32_t *codes, int R, int T, const int32_t *state,
                 int step, const pv_params *p, int32_t *next, char *err, size_t errlen);
/* Number of target frames OmniVoice's generate would use. */
int pv_target_frames(pv_engine *e, const pv_voice *v, const char *text, const pv_params *p);

#ifdef __cplusplus
}
#endif
#endif
