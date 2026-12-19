# pure-voice

An inference engine for [OmniVoice](https://github.com/k2-fsa/OmniVoice) (k2-fsa, 0.2.1) in C + CUDA, built for a single machine: RTX 3080 (sm_86) and Ryzen 5 5600X (Zen 3). It is the TTS of the `estudio` project (`scripts/voice_omnivoice.py`) without Python or PyTorch, running the same model with the same voice.

## Status

The text → WAV path works, and the engine is faithful to OmniVoice: the tokenizer, duration estimator and post-processing are bit-exact with the Python code, and the f32 backbone makes the same decisions as the f32 reference.

**Latency**, f16 model, warm, median of 7 runs (`make bench`), 8.8 s reference voice, 32 steps, guidance 2:

| audio | pure-voice | per step | OmniVoice fp16 (HF, what the estudio runs) |
|---:|---:|---:|---:|
| 1.6 s | 0.30 s | 9.2 ms | — |
| 5.6 s | **0.46 s** | 13.8 ms | 1.32 s (40 ms/step) |
| 14.1 s | **0.81 s** | 24.2 ms | 2.0 s (60 ms/step) |
| 20.8 s | **1.18 s** | 35.6 ms | 2.8 s (84 ms/step) |

- **The total includes the audio decoder** (14 to 45 ms) and post-processing (under 1 ms).
- **The GPU was not idle:** there was background load (vsflowd, a browser, Sunshine; ~45% utilization at rest).
- **Truly warm:** the first utterance of a process costs ~0.3 s more (arena allocation, first execution of the cuBLASLt kernels and of the graph).
  - **`--jsonl`:** several utterances per process, which is the shape of the estudio bridge. Only the first one pays that cost.
  - **`pv_warmup` / `--warmup T`:** moves the cost to model opening (~0.35 s).
  - **Example:** 3 utterances (41 s of audio) take 3.2 s for the whole process, CUDA init and model load included. The Python bridge took 12.7 s for the same 3.
- **Model load: ~0.25 s.** The estudio's Python bridge pays ~5 s per call for imports, model load and Whisper.
- **Memory:**
  - **Process VRAM** (`nvidia-smi`, 21 s case): **1694 MiB** for f16 and 2584 MiB for f32. This includes 974 MiB of weights, the step and decoder arenas, the cuBLAS workspaces and the CUDA context. `make check` enforces ceilings of 1800 / 2700 MiB.
  - **Peak RSS: 844 MiB.** The mmap pages are released tensor by tensor after the upload; the rest is cuBLAS/cuBLASLt code and the CUDA context.
  - **Text embedding table:** stays in the mmap; only the prompt rows go to the GPU.

**Quality** (`bench/compare_hf.py`), on 24 real paragraphs from the estudio projects, same voice:

| | OmniVoice fp16 (HF) | pure-voice f16 |
|---|---:|---:|
| Whisper large-v3 WER | 7.4% | 7.8% |
| Total duration | 255 s | 255 s |
| Total time | 42.5 s | 16.3 s |

- The engine was called through the CLI, one utterance per process, with `--warmup`; the time excludes loading and warm-up.
- The engine's noise generator is different, so takes do not match the Python ones for the same seed. The WER difference is within the noise of 24 samples.

**Fidelity** (`make check`), against `bench/ref_omnivoice.py`.
- **The reference:** a PyTorch f32 reimplementation using primitive operations.
  - With the noise injected, it produces the same tokens as `OmniVoice.generate()` in f32, up to numerical ties (`make check-ref`).
  - Its decoder is within ~3e-6 of peak.

**The three tests:**
- **Probe:** with the target in the step-16 state, compares the CFG argmax and the max log-prob at every position.
- **Step by step:** from each of the reference's 32 states, one engine step must reach the reference's next state. A difference is only accepted as an argmax tie (margin below the threshold) or as a position at the top-k boundary. This covers the schedule, noise, step counter and selection.
- **Decoder:** the audio decoded from the reference tokens.

The cases live in `tests/ref` (32 steps, the estudio default) and `tests/ref16` (16 steps). They contain the reference voice's tokens and transcript, so they are not versioned: `make ref` regenerates them (needs `bench/data/lucas.pt` or the reference WAV).

| model | probe: argmax differs | mean / max \|Δ log-prob\| | step by step: unexplained differences | decoder: error / peak |
|---|---:|---:|---:|---:|
| f32 | 0 outside ties (< 1e-3) | 5e-5 / 5.5e-4 | 0 in 4 × 32 steps | ≤ 1.8e-5 |
| **f16 (default)** | **~0.5%** | **3e-3 / 2.2e-2** | ≤ 1 per case | ≤ 1.8e-5 |
| HF OmniVoice fp16 | ~5.6% | 3.9e-2 / 0.33 | — | — |

- The engine's f16 is ~10× closer to f32 than HF's fp16. The residual stream, norms, RoPE, softmax and logits stay in f32; only GEMM and attention inputs are f16.
- Identical final tokens are not a usable criterion, not even f32 against f32. In case 1, a 7e-5 argmax tie at step 3 changes the rest of the generation.
- **Text** (`tests/text_check.py`):
  - **Qwen2 BPE tokenizer:** NFC, pre-tokenization regex, added tokens and non-verbal tags.
  - **Prompt assembly and `RuleDurationEstimator`:** the duration comes out as the same double.
  - **Result:** 52,901 cases with no difference (estudio corpus, edge cases, random strings).
  - **With `--sweep`:** every code point in 15 contexts, 16.7 million cases.
  - **Unicode tables:** calibrated against the installed `tokenizers`, which disagrees with Python 3.11's `unicodedata` on ~9.4k code points.
- **Post-processing** (`tests/post_check.py`):
  - **Reproduced functions:** pydub's `remove_silence` (int16, ms windows, `audioop.rms`), reference volume, fade and padding.
  - **Result:** bit-identical to `_post_process_audio` in 2202 cases.
  - **PCM16 WAV:** byte-identical to `soundfile.write`.
  - **Only difference:** empty audio after silence removal with no `ref_rms`. Python raises an exception and the C code returns 0 samples.

## How it works

OmniVoice is a MaskGIT over a **bidirectional** Qwen3-0.6B backbone:
- 28 layers, hidden size 1024, 16/8 heads of 128 and a 3072 SwiGLU FFN.
- Audio embeddings for 8 codebooks, output through `audio_heads` (8 × 1025).
- The target starts fully masked. Over 32 steps the model reveals the most confident tokens, with CFG and Gumbel noise on the positions.
- Since attention is bidirectional, the prefix (style, text, reference audio) changes at every step: there is no cache across steps.
- At the end, the HiggsAudioV2 decoder (RVQ → DAC) produces 24 kHz audio.

**One step:**
- **CUDA graph:** one step is a graph captured once per generation and replayed 32 times. The step index lives in GPU memory: nothing returns to the host between steps.
- **CFG without padding:** rows `[0, Sc)` are the conditional sequence and `[Sc, Sc + T)` the unconditional one, which is just the target.
  - HF's `generate` pads the unconditional sequence up to `Sc` with pads that only attend to themselves. That does not change the target positions (verified in f32, |Δ| ~1e-4) and costs 20 to 33% more positions.
  - Only the 2T target rows go through the final norm and `audio_heads`.
- **GEMMs** through cuBLASLt, with the configuration chosen by measurement on this GPU (`make tune`, `src/gemm.c`):
  - The table holds the fastest of all configurations cuBLASLt accepts (algorithm, tile, stages, split-K, swizzle), per shape and per 64-row range of M.
  - A configuration only gets in if its result matches the heuristic's (error ≤ 5e-3 of peak). Some pass `cublasLtMatmulAlgoCheck` and then fail at execution.
  - The default `cublasGemmEx` ran o_proj and down (N = 1024) at 30–40 TFLOPS; with split-K they reach 50–56. For the 14 s paragraph, the GEMMs went from 26 to 18 ms per step.
  - qkv and gu come out of the GEMM already in f16 (f32 accumulation), so the norm/RoPE and SwiGLU kernels read half the bytes.
- **Attention** (`attn_f16_k`):
  - Custom flash attention with `mma.sync` m16n8k16 and f32 accumulation: blocks of 64 queries per head, keys in blocks of 64 with two-stage `cp.async`.
  - Tiles with the 16-byte chunk XOR-swizzled, so `ldmatrix` has no bank conflicts.
  - The two sequences are handled separately, with no mask.
  - The f32 model uses a simple f32 attention, for verification only.
- **Scoring and selection on the GPU:**
  - One warp per (codebook, position) computes both `log_softmax`es, the CFG, the argmax without the mask class and the Gumbel noise.
  - Selecting the k largest is a radix select in one block, with ties broken by lowest index.
- **Counter-based noise:**
  - Formula: `u = splitmix64(splitmix64(seed) ^ (step << 32 | i))`, the same bits in the reference and in the engine.
  - That is why the f32 verification can require identical tokens.
  - The same estudio seed gives a different take in the engine.
- **f32 decoder**, also in the f16 model:
  - Time-major activations. Each k7 convolution becomes 7 GEMMs over the Snake buffer shifted by `(j − 3) · dilation` rows, with a zero margin; the ConvTranspose becomes 2 GEMMs per output phase.
  - The RVQ table comes pre-folded with `fc2` (`dac.tab`).
  - In f16 the error reached ~3e-3 of peak; in f32 it stays at ~1e-5, for ~10 ms more on 21 s of audio.
- **The schedule** (how many tokens each step reveals) uses the time steps torch itself computes, stored in the model (`sched.ts`). The vectorized f32 `linspace` rounds differently from the scalar formula.

**Measured and discarded** (`bench/int8_probe.py`, `bench/cu/`, same probe; percentages are argmax differences):

| Variant | Argmax differs | Mean \|Δlp\| | Outcome |
|---|---:|---:|---|
| f16 accumulation in the GEMMs (`CUBLAS_COMPUTE_16F`) | ~22% | 0.16 | 4× worse than HF fp16 for a ~22% gain |
| int8 weights, per channel | 5.3% | — | Already as bad as HF fp16 |
| W8A8, per row | 13–21% | — | Also with SmoothQuant α 0.5/0.7 |
| W8A8 in groups of 128 / 64 / 32 along K | 8.9 / 7.7 / 6.5% | — | Would give ~2.5× on the GEMMs with IMMA |

This model is sensitive: no int8 variant gets close to f16, and all are worse than the HF fp16 the estudio runs.

## Usage

```
make                      # build/purevoice, build/purevoice-tune, build/libpurevoice.a
make models               # models/omnivoice-{f16,f32}.pvf from the HF cache (k2-fsa/OmniVoice)
make tune                 # GEMM table for this GPU (a few minutes; redo after a driver/CUDA change)
uv run --project bench python -I tools/voice.py --wav ref.wav --text "exact transcript" -o voices/lucas.pvf

build/purevoice -m models/omnivoice-f16.pvf -v voices/lucas.pvf -t "Texto." -o out.wav \
    [--seed N] [--steps 32] [--guidance 2] [--duration s] [--speed 1] [--no-post] [--lang pt] [--long] [--repeat N]
# several utterances per process: one per line {"text", "out", "seed", "duration", "speed", "steps"} (only text and
# out are required); on stdout, one line per utterance: {"out", "seconds", "ms"} or {"out", "error"}
build/purevoice -m models/omnivoice-f16.pvf -v voices/lucas.pvf --jsonl < utterances.jsonl

make ref                  # regenerate the test cases (tests/ref, tests/ref16) from the reference
make check                # fidelity (f32, f16, text, post-processing)
make check-ref            # the reference against HF's OmniVoice.generate()
make bench                # warm latency on the tests/ref cases
```

- **The voice (`tools/voice.py`):** runs OmniVoice's own `create_voice_clone_prompt`. The engine has no audio encoder (HuBERT + DAC): a voice is prepared once.
- **The C API** is in `include/purevoice.h`:
  - `pv_open`, `pv_voice_open` and `pv_generate`.
  - The parts `pv_generate_tokens`, `pv_decode`, `pv_probe` and `pv_step_from`, for verification.
- **Parameters:** defaults are those of `OmniVoiceGenerationConfig`.
  - `duration` is a double, and the frame count is `int(duration * 25)`, as in Python.
  - 32 and 16 steps are verified (`make check`).
  - `--guidance 0` (no CFG) works but has no verification cases.
- **Not done yet:**
  - chunking above 30 s: the engine refuses with a message unless `--long` is given. OmniVoice would split the text; the estudio splits paragraphs before that;
  - `instruct` (voice design).

## Files

| | |
|---|---|
| `src/engine.c` | Loading, step (graph), decoder, text → audio |
| `src/kernels.cu` | Embeddings, RMSNorm, QK-norm + RoPE, flash attention, SwiGLU, scoring, selection, decoder |
| `src/gemm.c` | cuBLASLt with a measured algorithm table |
| `src/text.c` | Qwen2 tokenizer, OmniVoice prompt, duration estimator |
| `src/post.c` | Post-processing (pydub) and WAV |
| `src/pvf.c`, `tools/pvf.py` | `.pvf` container (vsflow's `.vsf` with a different magic) |
| `tools/convert.py`, `tools/tok_tensors.py` | Model conversion and text tables |
| `tools/voice.py` | Reference voice → `voices/*.pvf` |
| `bench/ref_omnivoice.py` | f32 reference and test cases (`tests/ref`) |
| `bench/compare_hf.py` | Engine vs HF OmniVoice on real paragraphs (WER, duration, time) |
| `bench/int8_probe.py`, `bench/cu/` | Quantization and GEMM experiments |
