/* OmniVoice post-processing and WAV I/O, bit-exact with the Python code it replaces.
 *
 * pv_postprocess reproduces OmniVoice._post_process_audio with the default OmniVoiceGenerationConfig()
 * (postprocess_output=True, pad_duration=0.1, fade_duration=0.1):
 *   1. remove_silence(mid_sil=500, lead_sil=100, trail_sil=100): float -> int16 (truncating), pydub
 *      split_on_silence(500 ms, -50 dBFS, keep_silence=500, seek_step=10), concatenate,
 *      remove_silence_edges (detect_leading_silence forward and on the reverse), int16 -> float (/32768).
 *   2. volume: ref_rms < 0.1 -> x * ref_rms / 0.1; ref_rms None -> peak normalized to 0.5.
 *   3. fade_and_pad_audio: linear fade of min(0.1*sr, n/2) samples and 0.1*sr zeros on each side.
 * All pydub semantics (len in ms with round-half-even, ms->frame slices truncated, slices padded
 * with zeros when len was rounded up, audioop's integer rms) are reproduced in O(n).
 *
 * Known difference: when the audio is empty after silence removal (empty input, <= 12 samples,
 * or only silence for >= 500 ms) and ref_rms is None, Python raises ValueError (max of an empty
 * array); here the result is 0 samples. With ref_rms given, Python also returns 0 samples
 * (fade_and_pad_audio does not pad empty audio). */
#ifndef PV_POST_H
#define PV_POST_H
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* OmniVoice post-processing. in: n f32 samples at sr (24000). ref_rms < 0 means "None"
   (no reference). The value is the float32 that OmniVoice computes (float(np.sqrt(np.mean(ref**2)))
   is always representable in float32); the "< 0.1" comparison is done in double, as in Python.
   Returns the output length and stores a malloc'd buffer in *out (the caller frees it); *out is never
   NULL on success, even with length 0. Allocation failure: returns 0 and *out = NULL. */
size_t pv_postprocess(const float *in, size_t n, int sr, float ref_rms, float **out);

/* Mono PCM16 WAV writer, byte-for-byte identical to soundfile.write(path, audio, sr, subtype="PCM_16")
   (libsndfile 1.2.2 with SFC_SET_CLIPPING, as soundfile enables it): s = x * 2^31 in float32;
   s >= 2^31 -> 32767; s <= -2^31 -> -32768; otherwise cvtss2si(s) >> 16 (NaN -> -32768).
   Canonical 44-byte header. Returns 0 or -1. */
int pv_wav_write_pcm16(const char *path, const float *x, size_t n, int sr);

/* Minimal WAV reader for tests/tools: PCM16 or float32, mono or stereo (stereo becomes
   (l + r) / 2 in float32, like the np.mean in OmniVoice's load_audio; no resampling).
   PCM16 becomes s / 32768 (same as sf.read(dtype="float32")). Returns the number of samples and
   stores a malloc'd buffer in *out and the rate in *sr; -1 on error or unsupported format. */
long pv_wav_read(const char *path, float **out, int *sr);

#ifdef __cplusplus
}
#endif
#endif
