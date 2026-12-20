# pure-voice Architecture

`pure-voice` is a standalone C11 and CUDA inference engine for [OmniVoice](https://github.com/k2-fsa/OmniVoice) (k2-fsa, 0.2.1), written specifically for one hardware pair: an **AMD Ryzen 5 5600X** (`-march=znver3`) and an **NVIDIA RTX 3080** (`-arch=sm_86`, 68 SMs, 10 GB GDDR6X).

Targeting a single machine buys a rare freedom. There is no Python interpreter, no PyTorch dispatcher, no dynamic shape fallback tree, and no multi-architecture abstraction layer. Every memory alignment, shared-memory carveout, register budget, and precision boundary is chosen for how `sm_86` silicon actually behaves.

This document follows a single utterance from raw UTF-8 bytes to a 24 kHz PCM16 WAV file, explaining both how each stage works and why it was built that way.

![From UTF-8 text to 24 kHz audio pipeline](docs/pipeline.svg)

---

## 1. The `.pvf` Container and Memory Budget

Model weights, tokenizer tables, duration lookup tables, and precomputed MaskGIT schedules are packed once from the local Hugging Face cache (`tools/convert.py`) into a flat binary container (`.pvf`, implemented in [`src/pvf.c`](src/pvf.c) and [`src/pvf.h`](src/pvf.h)):

```text
Header : "PVF1" | u32 version (1) | u32 n_tensors | u32 reserved
Table  : n_tensors × { char name[56], u32 dtype, u32 ndim, u32 shape[4], u64 offset, u64 nbytes }
Data   : tensor payloads, each aligned to 256 bytes from file start
```

The same container format holds prepared voices (`voices/*.pvf`, built once by `tools/voice.py`). Because voice cloning relies on HuBERT and a DAC encoder that only need to run once per speaker, `pure-voice` does not ship an audio encoder in C. A voice file simply stores the reference audio tokens (`[8, R]`), the reference transcript, and the reference RMS level.

### Loading without bloating host RAM

When [`pv_open`](src/engine.c) maps a `.pvf` file with `mmap(..., MAP_PRIVATE)`, it splits tensors into two classes:

1. **GPU-resident weights (`wdev`)**: All 28 transformer layers, audio embeddings, norms, RoPE inverse frequencies, `audio_heads`, and the entire FP32 DAC decoder are packed into a **single 256-byte-aligned `cudaMalloc` slab** (`974 MiB` for the f16 model). Immediately after each `cudaMemcpy` finishes, `pv_open` calls `madvise(..., MADV_DONTNEED)` on that tensor's file pages so the kernel drops them from the process resident set right away.
2. **Host-resident tables**: The Qwen3 text embedding table (`151,676 × 1024`, ~310 MB in f16) stays in the read-only `mmap` and never moves to VRAM. During generation, `prepare()` converts only the prompt's `n_txt` rows (typically 30 to 150 tokens) to `float` on the CPU using F16C in batches of eight for the f16 model, then uploads them over PCIe. One temporary allocation holds text, transposed reference codes and initial target tokens. These small transfers share one stream synchronization and avoid per-utterance host page pinning. Tokenizer tables (`tok.*`), duration tables (`dur.*`), and the MaskGIT schedule (`sched.ts`) also stay on the host.

Opening the model takes **~0.25 s**. Peak host RSS sits at **~844 MiB** (mostly cuBLAS/cuBLASLt libraries and the CUDA driver context), and total process VRAM on the 20.8 s benchmark case is **1,630 MiB** for f16 (`2,578 MiB` for f32).

### Grow-only arenas

Per-call scratch memory lives in two grow-only GPU arenas inside `pv_engine`:

- **Step arena (`ensure_arena`)**: holds the residual stream `h`, normalized activations `xn`, `qkv`, `Q`, `K`, attention output `att`, FFN activations `act`, RoPE table `rope`, target logits, scores, predictions, token grid `tok`, schedule `sched`, and the 4-byte GPU step counter `step`. Notice what is missing in f16 mode: there is **no `e->V` buffer** (attention reads `V` directly from `qkv[:, 3072:]`) and **no `e->gu` buffer** (fused `gu+SwiGLU` computes SwiGLU in registers, saving another 18 MiB of VRAM).
- **Decoder arena (`ensure_dac`)**: allocates ping-pong activation buffers `dx` and `dy`, the zero-halo Snake buffer `da` (padded by `DAC_P = 27` rows on both ends), and the `audio` output buffer (`960 * T` floats).

Both arenas pad capacity by 25% plus a small margin on reallocation so batch streams (`--jsonl`) allocate once and reuse the buffers across utterances. Calling `pv_warmup()` (or `--warmup T`) moves arena allocation and first-run CUDA driver initialization into startup.

---

## 2. CPU Frontend: Exact Text, Exact Duration

Before the GPU runs a single instruction, [`src/text.c`](src/text.c) converts the UTF-8 input string, language tag, and voice transcript into token IDs and predicts how many 25 Hz audio frames (`T`) the utterance should occupy.

The goal here was zero drift from Python: identical token IDs and the exact same IEEE 754 `double` duration.

### Matching Rust `tokenizers` byte for byte

OmniVoice uses the Qwen2 byte-level BPE tokenizer from Hugging Face's Rust `tokenizers` crate. Porting it to C meant reproducing its exact pipeline order:

1. Split out added special tokens (`<|text_start|>`, `<|denoise|>`, etc.) using leftmost-longest matching before any normalization.
2. Apply Unicode NFC normalization to the remaining segments.
3. Run the 7-branch Qwen2 pre-tokenization regex, hand-written in C with Oniguruma-compatible backtracking.
4. Apply ByteLevel mapping and run BPE merges via a priority queue ordered by `(rank, position)`, matching `word.rs::merge_all` including stale-entry filtering.

One subtle trap surfaced during testing: Python 3.11's built-in `unicodedata` disagrees with the installed Rust `tokenizers` crate on roughly **9,400 Unicode code points**. Instead of trusting Python's standard tables, `tools/tok_tensors.py` probes the installed `tokenizers` binary directly and bakes its exact property flags, combining classes, and NFC tables into the `.pvf` file (~100 KB packed into deduplicated 256-code-point blocks). The 151,387 BPE merge rules load into a 4 MiB open-addressing hash table (`2^18 × 16 B`, load factor `0.58`).

Non-verbal tags (such as `[laughter]`) are tokenized in isolation, matching OmniVoice's `_tokenize_with_nonverbal_tags`. Duration estimation implements `RuleDurationEstimator` using the same character-class weights and rounding so `T = int(duration * 25)` matches Python on all 52,901 corpus/edge-case tests and all 16.7 million single-code-point sweep cases in `tests/text_check.py`.

---

## 3. MaskGIT Decoding and Zero-Padding CFG

OmniVoice does not generate audio one frame at a time like an autoregressive language model. Instead, it treats speech synthesis like developing a photograph over 32 exposures.

The target audio is a grid of **8 codebooks × `T` frames** (`T = 25` frames per second of speech, so a 20.8 s paragraph has `T = 520` frames and `4,160` audio tokens). Every cell starts filled with the mask token (`PV_MASK = 1024`). At each step, a **28-layer bidirectional Qwen3-0.6B** backbone (`D = 1024`, 16 query heads, 8 KV heads of dim 128, 3072-wide SwiGLU FFN) predicts distributions over `1025` classes for all `8 × T` cells at once. The engine locks in the highest-scoring masked cells according to a cosine-like schedule, then runs the next step.

With **bidirectional attention**, newly revealed tokens can change the hidden states of the text and reference voice. Each step recomputes the prefix keys and values. Only the final layer can skip the prefix queries, because no later layer reads their outputs.

![MaskGIT progressive unmasking and zero-padding CFG packing](docs/maskgit-cfg.svg)

### Zero-padding Classifier-Free Guidance (CFG)

With default `guidance = 2.0`, every step needs two predictions for the target frames:

- A **conditional** pass over `[text | reference voice | target]` of length `Sc = n_txt + R + T`.
- An **unconditional** pass over `[target]` alone, of length `T`.

Hugging Face's reference implementation stacks both into a `[2, Sc]` batch by padding the unconditional row with `n_txt + R` dead tokens that only attend to themselves. Those dead rows do not affect the target outputs, yet they burn **20% to 33%** of every linear projection in all 28 layers.

`pure-voice` drops the padding completely. It packs both streams end to end into a single flat matrix of `M = Sc + T` rows:

- Rows `[0, Sc)` hold the conditional sequence with RoPE positions `0 .. Sc - 1`.
- Rows `[Sc, Sc + T)` hold the unconditional target with RoPE positions `0 .. T - 1`.

RoPE resets its position counter at row `Sc`, and attention processes the two segments independently. The first 27 layers update all `M` rows. In layer 28, every key and value still contributes to attention, but the prefix outputs have no downstream consumers. Attention starts its conditional queries at `Sc - T`. Only the contiguous target rows go through the output projection, feed-forward network, final RMSNorm and `audio_heads`. That leaves `2T` rows with CFG or `T` without it.

The last layer selects the residual GEMM algorithms using the original `M` bucket, then validates them with the actual row count. This preserves the tuned split-K reduction order when the algorithms are supported. A change in rounding here can affect later MaskGIT decisions.

### One CUDA graph, zero host sync

Inside [`pv_generate_tokens`](src/engine.c), the host captures a single step (`step_kernels`) into a `cudaGraph_t` once per utterance and calls `cudaGraphLaunch` once per active step. The default schedule uses up to 32 steps.

```text
prepare() [once] ──▶ k_rope_init + upload static prefix + init tok=MASK + step=0
                           │
        ┌──────────────────▼──────────────────┐
        │   CUDA Graph (up to 32 replays)     │
        │  k_embed                            │
        │  28 × (RMSNorm → QKV → RoPE → Attn  │
        │        → O → RMSNorm → gu+SwiGLU    │
        │        → Down)                      │
        │  Final RMSNorm → audio_heads (2T)   │
        │  k_score (CFG + Gumbel noise)       │
        │  k_select (radix top-k, *step += 1) │
        └─────────────────────────────────────┘
```

With tracing disabled, nothing returns to the CPU between steps. The step index `*stepp`, the reveal schedule `sched[32]` (computed from PyTorch's stored `sched.ts` table because vectorized `linspace` rounds slightly differently from scalar division), and the evolving token grid `tok[T][8]` all live in device memory.

On very short targets, rounding up the reveal counts can exhaust the masks early. The host skips trailing graph launches whose scheduled count is zero. When `PV_TRACE` is set, each requested step still produces a trace record.

### Scoring, deterministic noise, and single-block radix top-k

Two small kernels close each step on the GPU in under `80 µs` combined:

- **`score_k`** ([`src/kernels.cu`](src/kernels.cu)): assigns one 32-thread warp to each `(codebook, frame)` cell. Each lane holds 32 of the 1024 audio vocabulary entries (lane 0 holds the 1025th mask class). The warp computes both conditional and unconditional `log_softmax` in PyTorch's exact `x - max - log(sum(exp(x - max)))` order, applies CFG `x + guidance * (x - y)`, renormalizes, and takes the argmax over `0..1023` (breaking ties by lowest token ID). To mirror OmniVoice's coarse-to-fine acoustic hierarchy, codebook `c` receives a penalty of `-c * 5.0` (`layer_penalty`), so coarse codebooks (`c = 0, 1`) settle first and fine residual codebooks fill in later. Finally, lane 0 adds counter-based Gumbel noise drawn from `splitmix64(splitmix64(seed) ^ (step << 32 | i))` and masks already-revealed cells to `-INFINITY`. Using a counter-based hash means the exact same noise bits can be reproduced inside the Python reference validator.
- **`select_k`** ([`src/kernels.cu`](src/kernels.cu)): selects the `k = sched[*stepp]` highest-scoring cells across all `8 * T` positions inside a **single 1024-thread block**. Each float score is mapped to an order-preserving `uint32_t` key (`fkey`: flip all bits if negative, else flip the sign bit), then narrowed in four 8-bit histogram passes over shared memory. Ties right on the threshold are resolved deterministically in ascending index order using an intra-block prefix sum. Before returning, thread 0 increments `*stepp` for the next graph replay.

---

## 4. Breaking the GeForce `sm_86` Precision Wall

In the original 20.8 s profile, backbone matrix multiplications accounted for **77% of the time per MaskGIT step**. Making `pure-voice` genuinely fast meant confronting a quirk specific to consumer Ampere GPUs.

On datacenter A100 (`sm_80`), FP16 Tensor Core MMA with FP32 accumulation runs at full speed. On GeForce RTX 3080 (`sm_86`), NVIDIA throttles `HMMA.16816.F32` to **half rate**:

- FP16 inputs, **FP32** accumulate: **62.3 TFLOPS** hardware ceiling.
- FP16 inputs, **FP16** accumulate: **117.2 TFLOPS** hardware ceiling (nearly 2× faster).

### Why naive quantization and full-K FP16 fail

Before writing custom GEMMs, we tested the obvious fast paths against the f32 step-16 probe (`bench/int8_probe.py`, `bench/cu/`):

| Variant | Probe argmax differs | Mean \|Δ log-prob\| | Verdict |
|---|---:|---:|---|
| Hugging Face OmniVoice fp16 (baseline) | ~5.6% | 0.039 | Reference target to beat |
| `pure-voice` f16 (residual/norms/softmax/logits in f32) | **~0.5%** | **0.0035** | **~10× closer to f32 than HF** |
| Raw `CUBLAS_COMPUTE_16F` (FP16 acc across full `K = 1024`) | ~22.0% | 0.160 | Unusable (4× worse than HF) |
| INT8 weights, per-channel | 5.3% | — | Already as noisy as HF fp16 |
| W8A8 per-row (and SmoothQuant α = 0.5, 0.7) | 13–21% | — | Unusable |
| W8A8 grouped along K (group 128 / 64 / 32) | 8.9 / 7.7 / 6.5% | — | Still worse than HF fp16 |

The culprit sits inside Qwen3's upper layers (layers 16 to 27): certain hidden channels carry huge outlier activations (`|xn| > 100`, residual magnitudes up to `~2000`). When `CUBLAS_COMPUTE_16F` sums all `K = 1024` multiply-adds into a single 16-bit floating-point register (10 mantissa bits), one outlier product swamps hundreds of smaller terms that follow it.

### The precision contract and the two-level hopper

Keeping the residual stream `h`, RMSNorms, RoPE, softmax, and final logits in **FP32** while feeding **FP16** into GEMMs and attention already keeps `pure-voice` ~10× closer to FP32 than Hugging Face's fp16 path. The question was how to tap the 2× FP16 Tensor Core pipe without letting `K = 1024` sums swamp.

The answer is **two-level accumulation** (`gemm_h16f32_k` in [`src/kernels.cu`](src/kernels.cu)): accumulate only **two `k = 16` instructions (`K_CHUNK = 32`)** in FP16, then unpack and add those partial sums into FP32 registers and reset the FP16 accumulators to zero. Swamping is confined to 32-element slices, while the inner loop spends almost all its cycles issuing fast `mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` instructions.

![Breaking the GeForce sm_86 precision wall with two-level HMMA and fused SwiGLU](docs/two-level-gemm.svg)

Every detail of `gemm_h16f32_k<64, 128, 32, 32, 2, FUSED_SWIGLU>` is tuned around the RTX 3080 SM budget:

- **Tile & occupancy**: `BM = 64`, `BN = 128`, `BK = 64` with 8 warps (256 threads, `WM = 32`, `WN = 32`). Two `cp.async.cg` double-buffered stages use `2 × (64 + 128) × 64 × 2 = 48 KB` of shared memory, fitting **2 threadblocks per SM** under the 100 KB `sm_86` SMEM carveout with **0 register spills** (115 regs for `qkv`, 116 regs for fused `gu+SwiGLU`).
- **Swizzle-invariant addressing**: Shared memory stores 16-byte chunks with `swz64(row, ch) = row * 64 + ((ch ^ (row & 7)) << 3)`, giving completely bank-conflict-free `ldmatrix.x4` loads. Because `ROW_STEP = 32` is a multiple of 8, `(row + 32) & 7 == row & 7`, so loading the next row block in a stage is just a constant byte offset (`+ ROW_STEP_BYTES`), eliminating address-generation ALU stalls in the inner loop.
- **L2 locality**: CTAs launch in N-major stripes of width 4 on a two-dimensional grid, keeping activation slices `X` warm in L2 while streaming weights `W` once.
- **Coalesced SMEM epilogue**: For `qkv` (`FUSED_SWIGLU = false`), warps convert their FP32 accumulators to `__half2` in padded shared memory (`EP_STR = 136`), then stream coalesced 16-byte `uint4` stores to global memory.

### Fusing `gu` and FP32 SwiGLU

In Qwen3's FFN, `gu` projects `1024 → 6144` (3072 gate columns followed by 3072 up columns), and `swiglu` immediately consumes both halves to produce `act` (`[M, 3072]`). Writing a `6144`-column intermediate buffer to DRAM just to read it right back is pure waste.

Each block loads 64 gate and 64 up columns. A warp computes 16 gate columns and their 16 matching up columns, keeping each pair in the same lane. The epilogue applies `g / (1.0f + expf(-g)) * u` in FP32 and writes the result directly as `__half2`. This removes the exchange of 8,192 FP32 values through shared memory and two block barriers. It also keeps the original accumulation order and rounds to FP16 only after the activation.

### Why `o`, `down`, and `heads` stay in tuned cuBLASLt

We also prototyped custom two-level kernels for the two residual-adding projections (`o`: `2048 → 1024` and `down`: `3072 → 1024`, both with `beta = 1.0` directly into `e->h`). Because `N = 1024` only spans 8 CTAs across `N`, saturating all 68 SMs at moderate `M` requires **split-K**. Using FP32 `atomicAdd` for split-K introduced 1-ULP floating-point summation jitter on Qwen3's `|h| ~ 2000` outlier channels when `M <= 640`, causing run-to-run variance on `tests/ref16`. A deterministic non-atomic `SK = 1` variant barely beat cuBLASLt (`~1.5 µs` at `M = 1429`) while giving slightly higher drift.

Keeping `o`, `down`, and `heads` in **cuBLASLt `CUBLAS_COMPUTE_32F`** ([`src/gemm.c`](src/gemm.c)) paired with an offline per-GPU tuner ([`tools/purevoice-tune.c`](tools/purevoice-tune.c)) turned out to be the sweet spot:

- `purevoice-tune` exhaustively benchmarks every algorithm, tile size, pipeline stage count, split-K factor, swizzle, and deterministic reduction scheme (`REDUCTION_SCHEME`) that cuBLASLt accepts for every backbone shape across 64-row `M` buckets.
- Every candidate runs against a poisoned output buffer (`0x3e` bytes to catch broken `beta = 0` or `beta = 1` implementations) and must match the cuBLAS heuristic within `5e-3` of peak before entering `models/omnivoice-f16.pvf.tune`.
- For f16-out shapes (`mode = 2`), reduction is forced to strict `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE` (FP32) rather than FP16 workspace reduction.

The result is **100% bit-exact determinism** across repeated runs and `47 to 51 TFLOPS` on the tall-skinny `N = 1024` reductions.

---

## 5. Custom FlashAttention and Precomputed RoPE

In the original 20.8 s profile, attention took **16.8% of a step** (`4.71 ms` across 28 layers). Because OmniVoice uses **Grouped-Query Attention (GQA 2:1)** with 16 query heads sharing 8 key/value heads of dimension 128, a naive one-head-per-block kernel reads every `K` and `V` tile from DRAM twice.

### Precomputed RoPE and zero-copy `V`

Two cleanups happen before attention even launches:

1. **Precomputed RoPE table (`rope_init_k`)**: Positions `0 .. Sc - 1` never change across the 32 steps. `prepare()` computes `(cos(pos * inv[d]), sin(pos * inv[d]))` once into `e->rope` (`[Sc][64]` `float2`), replacing 28 × 32 redundant transcendental sweeps with a single table read.
2. **24-head `qkv_k`**: Each row of `qkv` contains 16 Q heads, 8 K heads, and 8 V heads (`4096` elements). Because `V` needs neither QK-norm nor RoPE, `qkv_k` processes only the first 24 heads (`Q` and `K`), keeping rotate-half pairs `(d, d + 64)` in the same warp lane and using explicit `__fadd_rn(__fmul_rn(...), __fmul_rn(...))` to match PyTorch's unfused rounding. `V` stays right where `k_gemm_h_f16` wrote it (`qkv[:, 3072:]`).

### Inside `attn_f16_k`

![Custom FlashAttention attn_f16_k with GQA 2:1 and three rotating tiles](docs/flash-attention.svg)

`attn_f16_k` ([`src/kernels.cu`](src/kernels.cu)) packs four ideas into 128 threads and `48 KB` of shared memory (again hitting **2 blocks/SM** with **0 register spills**, 206 regs):

- **GQA 2:1 head pairing**: One threadblock serves a single KV head `kvh` (`0..7`), assigning Warps 0–1 to 32 query rows of head `2*kvh` and Warps 2–3 to the same 32 query rows of head `2*kvh + 1`. Both query heads share every `K` and `V` load, cutting KV memory traffic in half.
- **Three rotating buffers**. Each holds one XOR-swizzled `[64][128]` FP16 tile. The kernel stages Q and the first K together, then starts reading V while Q moves to registers. During softmax it fetches the next K into the free buffer. After all warps finish reading the current K, its buffer receives the next V while the Tensor Cores compute `P @ V`. The three buffers rotate roles at the tile boundary.
- **Mixed-precision `Q @ K^T` (FP32) + `P @ V` (FP16→FP32)**: Attention logits (`Q @ K^T`) and online base-2 softmax (`sl2 = log2(e) / sqrt(128)`, `exp2f`, running `m` and `l`) stay strictly in FP32 so exponential tails never lose accuracy. For `P @ V`, however, every probability in `P` lies in `[0, 1]` and each tile only sums 64 keys, so there are no cancelling outliers. Accumulating each 64-key `P @ V` tile with the 2×-throughput `mma16816_f16` instruction and immediately folding it into the running FP32 output via `fmaf(o, alpha, oh)` buys a huge speed jump with virtually zero numerical drift.
- **LPT wave scheduling**: Because the conditional segment (`L = Sc`) is much longer than the unconditional segment (`L = T`), launching grid `dim3(8, tiles_c + tiles_u)` puts all long conditional tiles first. The shorter unconditional tiles backfill the tail wave across the 68 SMs, preventing long-pole stalls.

The original kernel profile showed an improvement in `attn_f16_k` from `34.4 TFLOPS` (`6.70 ms/step`) to **53.5 TFLOPS** (`4.71 ms/step`) on the 20.8 s case. (The f32 model retains a straightforward FP32 `attn_f32_k` purely for verification.)

---

## 6. The 24 kHz DAC Audio Decoder

Once step 32 finishes, the GPU holds `T × 8` integer audio codes at 25 Hz. [`pv_decode`](src/engine.c) hands them to the HiggsAudioV2 / DAC neural vocoder, which expands them **960×** into a 24,000 Hz waveform (`960 * T` float samples).

![The 24 kHz DAC upsampling cascade in exact FP32](docs/dac-decoder.svg)

### Always exact FP32

Even in the f16 model, the entire DAC decoder runs in **exact FP32** (`CUBLAS_COMPUTE_32F_PEDANTIC` for cuBLAS GEMMs, FP32 custom kernels). Running the decoder in FP16 pushed waveform error up to `~3e-3` of peak; exact FP32 holds it to **`<= 1.7e-5` of peak** while costing only **27.3 ms** on a 20.8-second clip (under 3% of total latency).

### Pre-folded RVQ and time-major convolutions

At model conversion time (`tools/convert.py`), the 8 residual vector quantization (RVQ) codebooks are pre-multiplied by the `fc2` projection into a single `dac.tab` tensor (`[8, 1024, 256]`). `dac_embed_k` simply adds 8 rows plus bias `dac.b0` per frame to produce `[T][256]`, followed by `c1` (`256 → 1024`).

From there, activations stay **time-major (`[rows][C]`)** rather than channel-first. This turns 1D convolutions into direct GEMMs with zero `im2col` data copying:

- Before any `k = 7` convolution, `dac_act()` evaluates `Snake(v, a) = v + (1 / (a + 1e-9)) * sin²(a · v)` into `e->da` surrounded by `DAC_P = 27` rows of zeros on both ends (`3 × max_dilation`, where `max_dilation = 9`).
- A dilated `k = 7` convolution becomes **7 cuBLAS GEMMs** over pointer-shifted views `a + (j - 3) * dilation * C` accumulating into `y` (`beta = 1.0`).
- Each upsampling `ConvTranspose1d` of stride `st ∈ {8, 5, 4, 2, 3}` (kernel size `2 * st`) decomposes cleanly into **2 GEMMs per output phase** writing strided rows (`ldy = st * Co`).

### Shifting gears at `C = 64` and `C = 32`

Across the 5 upsampling stages (`×8, ×5, ×4, ×2, ×3`), the activation matrix changes shape dramatically. On a 20.8 s clip (`T = 520`):

- **Block 0 (200 Hz)**: `4,160 rows × 512 channels` (compute-bound, where cuBLAS shines).
- **Block 3 (8 kHz)**: `166,400 rows × 64 channels` (memory-bandwidth-bound).
- **Block 4 (24 kHz)**: `499,200 rows × 32 channels` (severely memory-bandwidth-bound).

Running a residual unit (`Snake1 → dilated k7 Conv → Snake2 → k1 Conv + skip`) as 11 separate kernel/GEMM launches over half a million 32-channel rows thrashes GDDR6X bandwidth. For `C = 64` and `C = 32`, `pv_decode` switches to a custom fused kernel, **`dac_resunit_k<C, BT, NY, KBLK>`** ([`src/kernels.cu`](src/kernels.cu)):

- Each threadblock loads a `BT + 6*d`-row tile (`BT = 64` for `C = 64`, `BT = 128` for `C = 32`), evaluates `Snake1` on the fly into shared memory with odd stride `XSTR = C + 1` (eliminating bank conflicts across row groups), runs the full 7-tap dilated convolution using **2D `8 × 4` register blocking** (32 FMAs per single `float4` weight load + 8 scalar inputs, weights transposed into `WSTR = C + 4` for bank-free `LDS.128`), applies `Snake2` back into SMEM, runs the `k = 1` convolution, adds the original residual `x`, and writes the finished tile once.
- One DRAM read and one DRAM write replace eight round-trips, with a zero-copy `x ↔ y` pointer swap between residual units.

Finally, **`dac_out_k`** fuses the terminal `Snake → k7 (32 → 1) + bias` into a single SMEM-tiled kernel (`262 × 33` padded shared memory per 256 output samples), slashing the final layer from `4.32 ms` down to **`0.30 ms`**. Together, `dac_resunit_k` and `dac_out_k` cut total decoder latency by **39.5%** (`45.1 ms → 27.3 ms` on 20.8 s audio) with zero loss of FP32 accuracy.

---

## 7. Bit-Exact Post-Processing and Verification

### Matching pydub, NumPy, and `libsndfile` bit for bit

The last half-millisecond runs on the CPU in [`src/post.c`](src/post.c), reproducing `OmniVoice._post_process_audio`:

1. **Silence trimming**: Converts float audio to truncating `int16`, mirrors pydub's `split_on_silence` (500 ms minimum silence at `-50 dBFS`, 10 ms seek step, 500 ms keep) and leading/trailing edge trimming (`100 ms`), including pydub's exact quirks (round-half-even millisecond lengths, truncating ms-to-frame slices, zero-padding rounded slices, and CPython `audioop.rms` integer square-root). Instead of pydub's quadratic re-slicing, `post.c` computes an `int64` prefix sum of squares in $O(n)$, finishing a 30-second clip in **0.33 ms** vs **39.3 ms** in Python.
2. **Volume and framing**: Scales by `ref_rms / 0.1` when `ref_rms < 0.1` (matching Python's `double` comparison and NumPy NEP 50 float32 arithmetic), applies a 0.1 s linear fade-in/fade-out, and pads 0.1 s of silence on each end.
3. **WAV encoding**: Writes a canonical 44-byte mono PCM16 WAV header and converts samples using `libsndfile 1.2.2`'s exact clipping path (`cvtss2si(x * 2^31) >> 16`).

Notice the `#if defined(__FAST_MATH__) #error` guard at the top of `src/post.c` and the inline-assembly `opaque(double)` barrier preventing FMA contraction: a fused multiply-add rounds once instead of twice, which would break 1-ULP parity with NumPy's separate multiply and add.

### Checking individual steps against the PyTorch reference

A small rounding difference can change the winning audio token on step 3. Bidirectional attention then sees a different input on step 4, and the two generations can diverge. The reference tests isolate these differences by starting each step from the same token grid. The [paired CLI benchmark](#comparing-two-builds) separately checks whether a change to the C engine preserves the entire WAV.

`make check` therefore validates four independent invariants against a primitive-op PyTorch f32 reference (`bench/ref_omnivoice.py`, itself verified against `OmniVoice.generate()` via `make check-ref`):

1. **Step-16 probe (`pv_probe`)**: Feeds the reference's step-16 token grid and compares CFG argmax and max log-probability at every `(codebook, frame)` position.
2. **Step-by-step transition (`pv_step_from`)**: Starts from every reference state `0 .. N-1` and verifies that one engine step lands on the reference's exact next state (allowing only genuine argmax ties below `--gap` or top-k cutoff ties below `--sel`). This exercises the schedule, `splitmix64` noise, GPU step counter, and radix selection together.
3. **Reference-token decoder (`pv_decode`)**: Decodes the reference's final tokens and checks max absolute waveform error relative to peak (`<= 1e-4` threshold).
4. **Process VRAM ceiling**: Queries `nvidia-smi` for the running process and enforces hard ceilings (`1,800 MiB` f16, `2,700 MiB` f32).

Measured results across `tests/ref` (32 steps, 4 cases) and `tests/ref16` (16 steps, 4 cases):

| Check | `f32` model | `f16` model (default) |
|---|---|---|
| Probe: unexplained argmax diffs (`margin > gap`) | `0` (`gap = 1e-3`) | `0 / 8,416` (`ref`), `10 / 8,416` (`ref16`) at `gap = 2e-2` |
| Probe: mean / max `\|Δ log-prob\|` | `5e-5` / `5.7e-4` | `3.5e-3` / `2.3e-2` (`ref`), `6.9e-3` / `4.2e-2` (`ref16`) |
| Step-by-step: unexplained reveals | `0` in all steps | `3 / 8,416` (`0.036%`, `ref`) · `5 / 8,416` (`0.059%`, `ref16`) |
| Decoder max error / peak | `<= 1.7e-5` | `<= 1.7e-5` |
| Determinism across repeated runs | 100% bit-exact | 100% bit-exact |
| Process VRAM (20.8 s case) | `2,578 MiB` | `1,630 MiB` |
| Text frontend (`tests/text_check.py`) | 52,901 cases in `make check`, 0 differences | same |
| Post-processing (`tests/post_check.py`) | 2,202 bit-identical results and 286 byte-identical WAV files | same |

---

## 8. Performance Profile and Codebase Map

### Comparing two builds

[The CLI comparison](bench/compare_engine.py) runs both binaries on the same four texts with the same seeds and a shared tuning table. Each process loads the model once. The script discards the first pair for each text, alternates which build runs first, compares every WAV byte for byte and reports median generation time. This includes text processing and post-processing and excludes model loading and WAV file I/O.

The following comparison used an RTX 3080, the f16 model, the Lucas reference voice, 32 steps, guidance 2 and nine measured pairs per text. Both builds produced byte-identical WAVs on every run.

| Target length | Baseline (`5d2adde`) | Optimized | Latency reduction |
|---:|---:|---:|---:|
| 1.6 s | 265.5 ms | 256.9 ms | 3.2% |
| 5.6 s | 385.1 ms | 372.3 ms | 3.3% |
| 14.1 s | 632.8 ms | 623.4 ms | 1.5% |
| 20.8 s | 924.7 ms | 905.7 ms | 2.1% |

### Original warm latency profile

The original profile below used `--bench tests/ref -n 7` with an 8.8 s reference voice, 32 steps and guidance 2. It starts with tokenized inputs and adds the separate medians for token generation and decoding. Use the paired comparison above to measure the change in end-to-end latency.

| Case | Audio length | `T` / `Sc` / `M` | HF fp16 (Python) | `pure-voice` f16 | Step time | Decoder |
|---|---:|---|---:|---:|---:|---:|
| `case3` | 1.6 s | `40 / 318 / 358` | — | **259.4 ms** | 7.93 ms | 3.5 ms |
| `case0` | 5.6 s | `139 / 435 / 574` | 1,320 ms | **376.3 ms** | 11.42 ms | 9.1 ms |
| `case1` | 14.1 s | `353 / 698 / 1051` | 2,000 ms | **654.4 ms** | 19.75 ms | 20.2 ms |
| `case2` | 20.8 s | `520 / 909 / 1429` | 2,800 ms | **952.7 ms** | 28.85 ms | 27.3 ms |

### Original step breakdown (`case2`, `M = 1429`, `28.04 ms` kernel sum)

| Operation | Implementation | Time / step | Share | Throughput |
|---|---|---:|---:|---:|
| `gu + SwiGLU` (`28×`, `6144 × 1024`) | Custom `k_gemm_gu_swiglu_f16` | 7.43 ms | 26.5% | **67.7 TF** |
| `down` (`28×`, `1024 × 3072`, `beta=1`) | Tuned cuBLASLt `F32-acc` | 5.13 ms | 18.3% | 49.1 TF |
| `qkv` (`28×`, `4096 × 1024`) | Custom `k_gemm_h_f16` | 5.10 ms | 18.2% | **65.9 TF** |
| Attention (`28×`, GQA 2:1) | Custom `attn_f16_k` | 4.71 ms | 16.8% | **53.5 TF** |
| `o` (`28×`, `1024 × 2048`, `beta=1`) | Tuned cuBLASLt `F32-acc` | 3.55 ms | 12.7% | 47.3 TF |
| `k_qkv` (24-head QK-norm + RoPE) | Custom vectorized `qkv_k` | 0.87 ms | 3.1% | — |
| `rms1` + `rms2` + `fnorm` (`57×`) | Warp-per-row `rmsnorm_k` | 0.78 ms | 2.8% | — |
| `audio_heads` (`1×`, `2T × 8200`) | Tuned cuBLASLt `F32-acc` | 0.34 ms | 1.2% | 51.0 TF |
| `embed` + `score` + `select` | Custom GPU kernels | 0.13 ms | 0.5% | — |

### File map

| File | Responsibility |
|---|---|
| [`include/purevoice.h`](include/purevoice.h) | Public C API (`pv_open`, `pv_voice_open`, `pv_generate`, `pv_warmup`, verification hooks) |
| [`src/engine.c`](src/engine.c) | Weight loading (`mmap` + `MADV_DONTNEED`), arenas, CUDA graph step loop, DAC orchestration |
| [`src/kernels.cu`](src/kernels.cu), [`src/kernels.h`](src/kernels.h) | Two-level HMMA GEMM + fused SwiGLU, FlashAttention, RoPE/QK-norm, RMSNorm, scoring, radix top-k, fused DAC kernels |
| [`src/gemm.c`](src/gemm.c), [`src/gemm.h`](src/gemm.h) | cuBLASLt wrapper and binary algorithm table loader (`.tune`) |
| [`src/text.c`](src/text.c), [`src/text.h`](src/text.h) | Qwen2 BPE tokenizer, NFC, prompt assembly, `RuleDurationEstimator` |
| [`src/post.c`](src/post.c), [`src/post.h`](src/post.h) | Bit-exact pydub silence trimming, volume/fade/pad, PCM16 WAV I/O |
| [`src/pvf.c`](src/pvf.c), [`src/pvf.h`](src/pvf.h) | `PVF1` memory-mapped tensor container reader |
| [`tools/purevoice-cli.c`](tools/purevoice-cli.c) | CLI (`-t`/`-o`, `--jsonl` batch streaming, `--check`, `--bench`) |
| [`tools/purevoice-tune.c`](tools/purevoice-tune.c) | Exhaustive per-GPU cuBLASLt algorithm tuner |
| [`tools/convert.py`](tools/convert.py), [`tools/tok_tensors.py`](tools/tok_tensors.py), [`tools/pvf.py`](tools/pvf.py) | Hugging Face checkpoint conversion, RVQ folding, calibrated Unicode/BPE tables |
| [`tools/voice.py`](tools/voice.py) | One-time reference voice extraction (`voices/*.pvf`) |
| [`bench/compare_engine.py`](bench/compare_engine.py) | Alternating CLI benchmark and byte-for-byte WAV comparison |
| [`bench/ref_omnivoice.py`](bench/ref_omnivoice.py), [`bench/compare_hf.py`](bench/compare_hf.py) | Primitive-op PyTorch f32 reference, test case generator, Whisper WER benchmark |
