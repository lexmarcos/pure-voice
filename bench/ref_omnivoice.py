"""OmniVoice reference (k2-fsa/OmniVoice 0.2.1) built from primitive operations: the spec for the C engine.

  uv run python -I ref_omnivoice.py --hf-check      -> this reference (f32, GPU, no TF32) gives the same tokens and
                                                      the same audio as OmniVoice.generate() in f32, with the Gumbel
                                                      noise injected by the generator below
  uv run python -I ref_omnivoice.py --dump DIR      -> test cases for the engine (inputs, final tokens, audio)

Architecture:
  - Backbone: Qwen3-0.6B without the text head (28 layers, hidden 1024, 16 query heads and 8 K/V heads of 128,
    SwiGLU FFN 3072, RMSNorm eps 1e-6 also on Q and K per head, RoPE theta 1e6 in the "rotate_half" layout).
    Attention is BIDIRECTIONAL (the generate mask is all true): no prefix cache between steps.
  - Input: text positions use embed_tokens(ids[0]); audio positions sum 8 embeddings, one per codebook
    (table of 8 x 1025 rows; id 1024 is the mask). Output: audio_heads (1024 -> 8 x 1025) only at target positions.
  - Conditional sequence: [style][<|text_start|> ref_text + " " + text <|text_end|>][ref audio][masked target].
    Unconditional: only the target, at positions 0..t-1 (generate pads it to the conditional length with pads that
    only attend to themselves: the result at the target positions is the same, verified in f32 with |Δ| ~1e-4).
  - Iterative decoding (MaskGIT), num_step steps: at each step, per position and codebook,
      lp = log_softmax(log_softmax(c) + g * (log_softmax(c) - log_softmax(u))), lp[1024] = -inf,
      token = argmax lp, score = max lp - 5 * codebook, score = score / 5 + gumbel, already revealed = -inf,
      reveals the k with the highest score (k from the schedule with t_shift 0.1).
  - Audio: codebooks -> sum of the RVQ tables (project_out) -> fc2 (1024 -> 256) -> DAC decoder
    (conv 7 -> 5 blocks [Snake, ConvTranspose (8, 5, 4, 2, 3), 3 residual units with dilation 1, 3, 9] -> Snake ->
    conv 7 -> 1 channel, 24 kHz, no tanh).

Noise (the same in the C engine): u(seed, step, i) = (splitmix64(splitmix64(seed) ^ (step << 32 | i)) >> 40) * 2^-24,
with i = codebook * T + position; gumbel = -log(-log(u + 1e-10) + 1e-10) in f32, like generate's _gumbel_sample.
"""
import argparse, glob, json, math, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F

C, V, MASK = 8, 1025, 1024
D, NH, NKV, HD, NL, EPS, THETA = 1024, 16, 8, 128, 28, 1e-6, 1e6
REF_WAV = "/home/suel/projects/estudio/models/voz/lucas.wav"
REF_TEXT = ("Foi essa curiosidade que me fez ir atrás dos dados. E logo percebi um problema. As informações estavam "
            "espalhadas por vários sites, como o IBGE,")
TEXTS = [
    "O Acre tem 888 mil habitantes. Desde 1991, a população mais que dobrou.",
    "Em 2017, o Acre teve 61 vírgula 1 homicídios por 100 mil habitantes, a segunda maior taxa do país. Em 2024, a "
    "taxa foi de 19 vírgula 8, a menor desde 2008. No Brasil, 20.",
    "De 2006 a 2014, Alagoas teve a maior taxa de homicídios do país. Em 2011, chegou a 71 vírgula 4 por 100 mil. Em "
    "2024, foi de 35 vírgula 8. No Brasil, 20. O latrocínio, o roubo seguido de morte, caiu 90 por cento desde 2017. "
    "No Brasil, 67 por cento.",
    "Tudo em JSON. Olá!",
]


def snapshot():
    return glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/*/"))[0]


# ---------------------------------------------------------------------------------------------------------------
# Counter-based noise
# ---------------------------------------------------------------------------------------------------------------
M64 = (1 << 64) - 1


def _splitmix64(x):
    """x: np.uint64 (scalar or vector). Arithmetic modulo 2^64."""
    with np.errstate(over="ignore"):
        x = (x + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(M64)
        z = x
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def uniform(seed, step, n):
    """u[i] in [0, 1), i < n, exact f32 (24 bits)."""
    s = _splitmix64(np.uint64(seed & M64))
    i = np.arange(n, dtype=np.uint64) | (np.uint64(step) << np.uint64(32))
    h = _splitmix64(s ^ i)
    return ((h >> np.uint64(40)).astype(np.float32) * np.float32(2.0 ** -24)).astype(np.float32)


def gumbel_from_u(u):
    """u: f32 tensor. The same computation as omnivoice._gumbel_sample."""
    return -torch.log(-torch.log(u + 1e-10) + 1e-10)


# ---------------------------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------------------------
def load(dev="cuda"):
    from safetensors import safe_open
    W = {}
    with safe_open(snapshot() + "model.safetensors", "pt") as sf:
        for k in sf.keys():
            if k == "codebook_layer_offsets":
                continue
            t = sf.get_tensor(k).float()
            # the text table (151676 x 1024) stays on the CPU: only the rows used go to the GPU
            W[k] = t if k == "llm.embed_tokens.weight" else t.to(dev)
    with safe_open(snapshot() + "audio_tokenizer/model.safetensors", "pt") as sf:
        for k in sf.keys():
            if k.startswith(("acoustic_decoder.", "fc2.")) or (k.startswith("quantizer.") and
                                                               k.endswith(("embed", "project_out.weight",
                                                                           "project_out.bias"))):
                W["tok." + k] = sf.get_tensor(k).float().to(dev)
    return W


def text_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(snapshot())


# ---------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------
def build_inputs(tok, text, ref_text, ref_tokens, lang, t_len, denoise=True):
    """-> ids (C, S) int64, amask (S,) bool. ref_tokens: (C, R) or None. Same assembly as
    OmniVoice._prepare_inference_inputs (the HF tokenizer is checked separately against the engine's)."""
    import omnivoice.models.omnivoice as om
    style = ("<|denoise|>" if denoise and ref_tokens is not None else "")
    style += f"<|lang_start|>{lang or 'None'}<|lang_end|><|instruct_start|>None<|instruct_end|>"
    s_ids = tok(style).input_ids
    full = om._combine_text(ref_text=ref_text, text=text)
    t_ids = om._tokenize_with_nonverbal_tags(f"<|text_start|>{full}<|text_end|>", tok)[0].tolist()
    n_txt = len(s_ids) + len(t_ids)
    R = 0 if ref_tokens is None else ref_tokens.shape[1]
    S = n_txt + R + t_len
    ids = torch.full((C, S), MASK, dtype=torch.long)
    ids[:, :n_txt] = torch.tensor(s_ids + t_ids)
    if R:
        ids[:, n_txt:n_txt + R] = torch.as_tensor(ref_tokens)
    amask = torch.zeros(S, dtype=torch.bool)
    amask[n_txt:] = True
    return ids, amask


# ---------------------------------------------------------------------------------------------------------------
# Backbone
# ---------------------------------------------------------------------------------------------------------------
def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    """x (S, H, HD): HF rotate_half."""
    inv = 1.0 / (THETA ** (torch.arange(0, HD, 2, dtype=torch.int64, device=x.device).float() / HD))
    fr = pos.float()[:, None] * inv[None, :]
    emb = torch.cat([fr, fr], -1)
    cos, sin = emb.cos()[:, None, :], emb.sin()[:, None, :]
    x1, x2 = x[..., :HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def embed(W, ids, amask):
    dev = W["audio_embeddings.weight"].device
    te = W["llm.embed_tokens.weight"][ids[0].cpu()].to(dev)
    off = (torch.arange(C, device=dev) * V)[:, None]
    ids = ids.to(dev)
    ae = W["audio_embeddings.weight"][ids * amask.to(dev) + off].sum(0)
    return torch.where(amask.to(dev)[:, None], ae, te)


def backbone(W, h, hook=None):
    """h (S, D) -> normalized final state (S, D). hook(l, h) after each layer."""
    S = h.shape[0]
    pos = torch.arange(S, device=h.device)
    for l in range(NL):
        p = f"llm.layers.{l}."
        x = rms(h, W[p + "input_layernorm.weight"])
        q = (x @ W[p + "self_attn.q_proj.weight"].T).view(S, NH, HD)
        k = (x @ W[p + "self_attn.k_proj.weight"].T).view(S, NKV, HD)
        v = (x @ W[p + "self_attn.v_proj.weight"].T).view(S, NKV, HD)
        q = rope(rms(q, W[p + "self_attn.q_norm.weight"]), pos)
        k = rope(rms(k, W[p + "self_attn.k_norm.weight"]), pos)
        k = k.repeat_interleave(NH // NKV, 1)
        v = v.repeat_interleave(NH // NKV, 1)
        a = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(HD), -1)
        o = torch.einsum("hqk,khd->qhd", a, v).reshape(S, NH * HD)
        h = h + o @ W[p + "self_attn.o_proj.weight"].T
        x = rms(h, W[p + "post_attention_layernorm.weight"])
        g = x @ W[p + "mlp.gate_proj.weight"].T
        u = x @ W[p + "mlp.up_proj.weight"].T
        h = h + (F.silu(g) * u) @ W[p + "mlp.down_proj.weight"].T
        if hook:
            hook(l, h)
    return rms(h, W["llm.norm.weight"])


def logits_target(W, ids, amask, t_len, hook=None):
    """-> (C, t_len, V) f32: logits of the last t_len positions."""
    h = backbone(W, embed(W, ids, amask), hook)
    lg = h[-t_len:] @ W["audio_heads.weight"].T
    return lg.view(t_len, C, V).permute(1, 0, 2)


# ---------------------------------------------------------------------------------------------------------------
# Iterative decoding
# ---------------------------------------------------------------------------------------------------------------
def time_steps(num_step, t_shift):
    t = torch.linspace(0.0, 1.0, num_step + 1)
    return (t_shift * t / (1 + (t_shift - 1) * t)).tolist()


def schedule(t_len, num_step, t_shift=0.1):
    ts = time_steps(num_step, t_shift)
    total = rem = t_len * C
    out = []
    for s in range(num_step):
        n = rem if s == num_step - 1 else min(math.ceil(total * (ts[s + 1] - ts[s])), rem)
        out.append(int(n))
        rem -= int(n)
    return out


def generate(W, ids, amask, t_len, seed, num_step=32, guidance=2.0, t_shift=0.1, layer_penalty=5.0,
             position_temperature=5.0, trace=None, info=None):
    """ids/amask: conditional input (all-MASK target at the end). -> tokens (C, t_len) int64."""
    dev = W["audio_heads.weight"].device
    ids = ids.clone().to(dev)
    amask = amask.to(dev)
    S = ids.shape[1]
    tokens = torch.full((C, t_len), MASK, dtype=torch.long, device=dev)
    sched = schedule(t_len, num_step, t_shift)
    layer = torch.arange(C, device=dev)[:, None].float()
    for step in range(num_step):
        k = sched[step]
        if k <= 0:
            continue
        c = logits_target(W, ids, amask, t_len)
        u = logits_target(W, ids[:, S - t_len:], amask[S - t_len:], t_len) if guidance != 0 else None
        if guidance != 0:
            cl, ul = F.log_softmax(c, -1), F.log_softmax(u, -1)
            lp = F.log_softmax(cl + guidance * (cl - ul), -1)
        else:
            lp = F.log_softmax(c, -1)
        lp[..., MASK] = -float("inf")
        pred = lp.argmax(-1)
        score = lp.max(-1)[0] - layer * layer_penalty
        if position_temperature > 0:
            uu = torch.from_numpy(uniform(seed, step, C * t_len)).to(dev).view(C, t_len)
            score = score / position_temperature + gumbel_from_u(uu)
        score = score.masked_fill(tokens != MASK, -float("inf"))
        if info is not None:
            top2 = lp.topk(2, -1).values
            info.append((tokens.clone().cpu(), (top2[..., 0] - top2[..., 1]).cpu(), score.clone().cpu()))
        idx = torch.topk(score.flatten(), k).indices
        flat = tokens.flatten()
        flat[idx] = pred.flatten()[idx]
        tokens = flat.view(C, t_len)
        ids[:, S - t_len:] = tokens
        if trace is not None:
            trace.append(tokens.clone().cpu())
    return tokens


# ---------------------------------------------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------------------------------------------
def snake(x, alpha):
    return x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


def dac_decode(W, tokens):
    """tokens (C, T) -> audio (T * 960,) f32 at 24 kHz."""
    q = 0
    for i in range(C):
        p = f"tok.quantizer.quantizers.{i}."
        e = W[p + "codebook.embed"][tokens[i]]  # (T, 64)
        q = q + e @ W[p + "project_out.weight"].T + W[p + "project_out.bias"]
    x = (q @ W["tok.fc2.weight"].T + W["tok.fc2.bias"]).T[None]  # (1, 256, T)
    p = "tok.acoustic_decoder."
    x = F.conv1d(x, W[p + "conv1.weight"], W[p + "conv1.bias"], padding=3)
    for b, s in enumerate((8, 5, 4, 2, 3)):
        pb = f"{p}block.{b}."
        x = snake(x, W[pb + "snake1.alpha"])
        x = F.conv_transpose1d(x, W[pb + "conv_t1.weight"], W[pb + "conv_t1.bias"], stride=s,
                               padding=math.ceil(s / 2), output_padding=s % 2)
        for r, d in ((1, 1), (2, 3), (3, 9)):
            pr = f"{pb}res_unit{r}."
            y = F.conv1d(snake(x, W[pr + "snake1.alpha"]), W[pr + "conv1.weight"], W[pr + "conv1.bias"],
                         dilation=d, padding=3 * d)
            y = F.conv1d(snake(y, W[pr + "snake2.alpha"]), W[pr + "conv2.weight"], W[pr + "conv2.bias"])
            x = x + y
    x = snake(x, W[p + "snake1.alpha"])
    x = F.conv1d(x, W[p + "conv2.weight"], W[p + "conv2.bias"], padding=3)
    return x[0, 0]


# ---------------------------------------------------------------------------------------------------------------
# Verification against OmniVoice.generate()
# ---------------------------------------------------------------------------------------------------------------
def voice_prompt():
    """Reference voice tokens (made by OmniVoice itself, in f32): (C, R), text and rms."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "lucas.pt")
    if not os.path.exists(path):
        from omnivoice import OmniVoice
        m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float32)
        p = m.create_voice_clone_prompt(ref_audio=REF_WAV, ref_text=REF_TEXT)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        p.save(path)
        del m
        torch.cuda.empty_cache()
    d = torch.load(path, map_location="cpu", weights_only=False)
    return d["ref_audio_tokens"].long(), d["ref_text"], float(d["ref_rms"])


def hf_generate(texts, seeds, ref, num_step):
    """OmniVoice.generate() in f32 with the counter-based noise. -> [(tokens (C, T), raw audio, final audio)]."""
    import omnivoice.models.omnivoice as om
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import VoiceClonePrompt
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float32)
    prompt = VoiceClonePrompt(ref_audio_tokens=ref[0].cuda(), ref_text=ref[1], ref_rms=ref[2])
    st = {"step": -1, "seed": 0}
    fwd = om.OmniVoice.forward

    def counting_forward(self, *a, **k):
        st["step"] += 1
        return fwd(self, *a, **k)

    def gumbel(logits, temperature):
        u = torch.from_numpy(uniform(st["seed"], st["step"], logits.numel())).to(logits.device).view_as(logits)
        return logits / temperature + gumbel_from_u(u)

    om.OmniVoice.forward = counting_forward
    om._gumbel_sample = gumbel
    raw, toks = {}, {}
    dec = m.audio_tokenizer.decode
    out = []
    for text, seed in zip(texts, seeds):
        st.update(step=-1, seed=seed)
        it = om.OmniVoice._generate_iterative

        def grab(self, task, cfg):
            r = it(self, task, cfg)
            toks["t"] = r[0].cpu()
            return r

        om.OmniVoice._generate_iterative = grab
        m.audio_tokenizer.decode = lambda c, **k: raw.__setitem__("a", dec(c, **k)) or raw["a"]
        audio = m.generate(text=text, language="pt", voice_clone_prompt=prompt, num_step=num_step,
                           guidance_scale=2.0)[0]
        om.OmniVoice._generate_iterative = it
        out.append((toks["t"], raw["a"].audio_values[0, 0].cpu(), audio))
    om.OmniVoice.forward = fwd
    del m
    torch.cuda.empty_cache()
    return out


def est_target_tokens(text, ref_text, n_ref):
    from omnivoice.utils.duration import RuleDurationEstimator
    return max(1, int(RuleDurationEstimator().estimate_duration(text, ref_text, n_ref)))


def hf_check(num_step):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = voice_prompt()
    seeds = list(range(len(TEXTS)))
    t0 = time.time()
    hf = hf_generate(TEXTS, seeds, ref, num_step)
    print(f"HF generate f32: {time.time() - t0:.1f} s", flush=True)
    W = load()
    tok = text_tokenizer()
    ok = True
    for text, seed, (htok, hraw, _) in zip(TEXTS, seeds, hf):
        t_len = est_target_tokens(text, ref[1], ref[0].shape[1])
        ids, am = build_inputs(tok, text, ref[1], ref[0], "pt", t_len)
        with torch.inference_mode():
            mine = generate(W, ids, am, t_len, seed, num_step=num_step).cpu()
            wav = dac_decode(W, htok.cuda()).cpu()
        same = (mine == htok).float().mean().item()
        err = (wav - hraw).abs().max().item() / hraw.abs().max().item()
        print(f"t={t_len:4d} S={ids.shape[1]:4d} identical tokens {same * 100:6.2f}%  audio (same tokens) rel err "
              f"{err:.1e}  | {text[:50]}", flush=True)
        # f32 vs f32 with a different summation order: a numerical tie (margin ~5e-5 on the argmax of a fine codebook,
        # in the last step) can flip 1 token. Measured: 3 texts identical, 1 with 1 token out of 1112.
        ok &= same >= 0.999 and err < 1e-4
    print("OK" if ok else "FAILED")
    return ok


def dump(out_dir, num_step):
    """Cases for the engine (tests/ref/case*.pvf): tokenized prompt, voice, T, seed, final tokens of this reference
    in f32, raw decoder audio from those tokens, and a mid-generation state (step 16) with the argmax and the
    max log-prob (with CFG) of each position, to check the f16 model without the cascade across steps."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
    from pvf import Pvf
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ref = voice_prompt()
    W = load()
    tok = text_tokenizer()
    os.makedirs(out_dir, exist_ok=True)
    for i, text in enumerate(TEXTS):
        seed = 1000 + i
        t_len = est_target_tokens(text, ref[1], ref[0].shape[1])
        ids, am = build_inputs(tok, text, ref[1], ref[0], "pt", t_len)
        n_txt = int((~am).sum())
        trace, info = [], []
        with torch.inference_mode():
            toks = generate(W, ids, am, t_len, seed, num_step=num_step, trace=trace, info=info)
            wav = dac_decode(W, toks)
            st = trace[15].cuda()
            S = ids.shape[1]
            ids2 = ids.clone().cuda()
            ids2[:, S - t_len:] = st
            c = logits_target(W, ids2, am.cuda(), t_len)
            u = logits_target(W, ids2[:, S - t_len:], am[S - t_len:].cuda(), t_len)
            cl, ul = F.log_softmax(c, -1), F.log_softmax(u, -1)
            lp = F.log_softmax(cl + 2.0 * (cl - ul), -1)
            lp[..., MASK] = -float("inf")
        w = Pvf()
        w.add("case.ids", ids[0, :n_txt].numpy(), "i32")
        w.add("case.codes", ref[0].numpy(), "i32")
        w.add("case.T", np.array([t_len]), "i32")
        w.add("case.seed", np.array([seed]), "i64")
        w.add("case.steps", np.array([num_step]), "i32")
        w.add("case.tokens", toks.cpu().numpy(), "i32")  # (8, T)
        w.add("case.raw", wav.cpu().numpy(), "f32")
        w.add("case.state", st.cpu().numpy(), "i32")  # (8, T), step 16
        w.add("case.pred", lp.argmax(-1).cpu().numpy(), "i32")
        w.add("case.lpmax", lp.max(-1)[0].cpu().numpy(), "f32")
        top2 = lp.topk(2, -1).values
        w.add("case.gap", (top2[..., 0] - top2[..., 1]).cpu().numpy(), "f32")  # argmax margin
        # step by step: state before each step (the last one is the final state), argmax margin and score with Gumbel
        assert len(info) == num_step
        w.add("case.states", torch.stack([x[0] for x in info] + [toks.cpu()]).numpy(), "i32")  # (steps + 1, 8, T)
        w.add("case.gaps", torch.stack([x[1] for x in info]).numpy(), "f32")  # (steps, 8, T)
        w.add("case.scores", torch.stack([x[2] for x in info]).numpy(), "f32")
        path = os.path.join(out_dir, f"case{i}.pvf")
        w.save(path)
        print(f"{path}: T={t_len} S={S} text {n_txt} ref {ref[0].shape[1]}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-check", action="store_true")
    ap.add_argument("--dump", metavar="DIR")
    ap.add_argument("--steps", type=int, default=32)
    a = ap.parse_args()
    if a.hf_check:
        sys.exit(0 if hf_check(a.steps) else 1)
    if a.dump:
        dump(a.dump, a.steps)
