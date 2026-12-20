# pure-voice

`pure-voice` turns written text into spoken audio using a cloned voice, running locally on an NVIDIA RTX 3080.

It runs the exact same [OmniVoice](https://github.com/k2-fsa/OmniVoice) speech model as the original Python release, rewritten in C and CUDA so there is no Python or PyTorch overhead. It was built as the voice engine for the `estudio` project, replacing `scripts/voice_omnivoice.py` with the same voice and audio output.

## Speed and quality

Warm generation on an RTX 3080 with an 8.8 s reference voice, 32 steps and guidance 2. The f16 column shows median latency over nine runs, from input text through audio post-processing. Model loading and WAV file I/O are excluded. The Python times are from the earlier HF benchmark. A [paired comparison with the previous C build](architecture.md#comparing-two-builds) measured 1.5% to 3.3% lower latency with byte-identical WAVs on these four texts.

| Spoken audio length | `pure-voice` (f16) | Original Python (HF fp16) | Speedup |
|---:|---:|---:|---:|
| 1.6 s (short phrase) | **0.257 s** | — | — |
| 5.6 s (one sentence) | **0.372 s** | 1.32 s | 3.5× |
| 14.1 s (short paragraph) | **0.623 s** | 2.00 s | 3.2× |
| 20.8 s (long paragraph) | **0.906 s** | 2.80 s | 3.1× |

- **Fast startup:** opening the model takes about **0.25 s** (the Python bridge spent ~5 s per call on imports, loading, and Whisper).
- **Small memory footprint:** **1.6 GB of VRAM** for the default f16 model (2.5 GB for f32) and ~844 MB of system RAM.
- **Same speech quality:** tested on 24 real narration paragraphs (255 s of audio), Whisper large-v3 word error rate is **7.8%** vs **7.4%** for the Python fp16 model (within normal sampling noise across 24 clips). Tokenizer, duration estimator, silence trimming, and WAV output are bit-exact with the original Python code.

## Quick start

### 1. Build and prepare the model once

```bash
make            # compiles build/purevoice, build/purevoice-tune, and build/libpurevoice.a
make models     # converts OmniVoice weights from the local Hugging Face cache into models/*.pvf
make tune       # benchmarks GPU matrix-multiply kernels on this card (takes a few minutes)
```

### 2. Prepare a voice once

Voice cloning uses a short reference recording and its exact transcript. This step runs once in Python and saves a compact `.pvf` voice file:

```bash
uv run --project bench python -I tools/voice.py \
    --wav ref.wav --text "Exact transcript of the recording." -o voices/lucas.pvf
```

### 3. Generate speech

Single clip:

```bash
build/purevoice -m models/omnivoice-f16.pvf -v voices/lucas.pvf \
    -t "Hello! This voice was generated locally on the GPU." -o hello.wav
```

Useful flags: `--seed N`, `--steps 32`, `--guidance 2`, `--duration 5.0`, `--speed 1.0`, `--lang pt`, `--no-post`, `--warmup 520`, `--long`.

Many clips in one process (the model loads once, reading one JSON object per line):

```bash
build/purevoice -m models/omnivoice-f16.pvf -v voices/lucas.pvf --jsonl < utterances.jsonl
```

Each input line needs `{"text": "...", "out": "clip.wav"}` and optionally `seed`, `duration`, `speed`, `steps`. Each output line reports `{"out": "clip.wav", "seconds": 5.6, "ms": 376}` or `{"out": "...", "error": "..."}`.

### 4. Verify and benchmark

```bash
make ref        # generate f32 reference test cases (tests/ref, tests/ref16)
make check      # verify f32/f16 accuracy, tokenizer, post-processing, and VRAM ceilings
make bench      # measure warm generation and decoder latency
```

To compare two builds, save the earlier executable as `build/purevoice-old` before rebuilding. The script keeps both models loaded, alternates which CLI runs first and checks each pair of WAVs byte for byte. It uses `voices/lucas.pvf` by default. Pass `--voice path/to/voice.pvf` to use another voice.

```bash
timeout 240 uv run --project bench python -I bench/compare_engine.py build/purevoice-old -n 9
```

## Good to know

- **Single-machine build:** compiler flags target a Ryzen 5 5600X (`-march=znver3`) and an RTX 3080 (`-arch=sm_86`).
- **30-second limit:** clips longer than 30 seconds are rejected unless `--long` is passed; long scripts should be split into paragraphs before calling the engine.
- **Voice cloning only:** text-based voice design (`instruct`) is not implemented.
- **C library:** embeddable via [`include/purevoice.h`](include/purevoice.h) (`pv_open`, `pv_voice_open`, `pv_generate`, `pv_warmup`).

## Architecture

For an illustrated technical walkthrough of memory mapping, CUDA graph replay, zero-padding CFG, the custom two-level FP16-to-FP32 Tensor Core kernels, FlashAttention, the 24 kHz DAC decoder, and bit-exact post-processing, see **[`architecture.md`](architecture.md)**.
