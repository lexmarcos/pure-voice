"""How much does W8A8 (int8 weights per output channel and activations per row) change the model's decisions?

f32 simulation (fake quant) on the step-16 states of tests/ref/case*.pvf, with the same probe as
purevoice --check: CFG argmax differing where the reference margin exceeds 1e-3, and |Δ max log-prob|.
Yardstick: HF fp16 (what estudio runs) misses the argmax at ~5.6% with mean |Δlp| ~0.039; the engine's f16, ~0.5% and
~0.003.

  uv run python -I int8_probe.py
"""
import glob, os, struct, sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_omnivoice as R  # noqa: E402


def readpvf(p):
    b = open(p, "rb").read()
    n = struct.unpack("<I", b[8:12])[0]
    DT = {0: np.float32, 7: np.int32, 8: np.int64, 1: np.float16, 9: np.float64}
    out = {}
    for i in range(n):
        name, dt, nd, *rest = struct.unpack("<56sII4IQQ", b[16 + 96 * i:16 + 96 * (i + 1)])
        out[name.rstrip(b"\0").decode()] = np.frombuffer(b[rest[4]:rest[4] + rest[5]], DT[dt]).reshape(rest[:nd])
    return out


GROUP = 0  # 0: one scale per whole row; g > 0: one scale per group of g elements along K


def q_rows(x, bits=8):
    m = 2 ** (bits - 1) - 1
    if GROUP:
        sh = x.shape
        xg = x.reshape(*sh[:-1], sh[-1] // GROUP, GROUP)
        s = xg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / m
        return ((xg / s).round().clamp(-m, m) * s).reshape(sh)
    s = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / m
    return (x / s).round().clamp(-m, m) * s


LIN = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
       "mlp.up_proj", "mlp.down_proj"]


def run(W, Wq, cases, act, skip=(), smooth=None):
    """act: quantize the GEMM inputs per row; skip: matrix names kept in f32 (weight and activation);
    smooth: dict name -> per-input-channel factor (SmoothQuant: x / s, W * s)."""
    import ref_omnivoice as RR

    def lin(x, l, name):
        w = W[f"llm.layers.{l}.{name}.weight"]
        if name in skip:
            return x @ w.T
        if smooth is not None:
            s = smooth[(l, name)]
            x = x / s
            w = Wq[(l, name, "s")]
        else:
            w = Wq[(l, name)]
        if act:
            x = q_rows(x)
        return x @ w.T

    res = []
    for c in cases:
        T = int(c["case.T"][0])
        ids, codes, st = (torch.from_numpy(c[k].astype(np.int64)) for k in ("case.ids", "case.codes", "case.state"))
        n, Rr = ids.shape[0], codes.shape[1]
        Sc = n + Rr + T
        full = torch.full((8, Sc), 1024, dtype=torch.long)
        full[:, :n] = ids
        full[:, n:n + Rr] = codes
        full[:, Sc - T:] = st
        am = torch.zeros(Sc, dtype=torch.bool)
        am[n:] = True

        def fwd(ids_, am_):
            h = RR.embed(W, ids_, am_)
            S = h.shape[0]
            pos = torch.arange(S, device=h.device)
            for l in range(RR.NL):
                p = f"llm.layers.{l}."
                x = RR.rms(h, W[p + "input_layernorm.weight"])
                q = lin(x, l, "self_attn.q_proj").view(S, RR.NH, RR.HD)
                k = lin(x, l, "self_attn.k_proj").view(S, RR.NKV, RR.HD)
                v = lin(x, l, "self_attn.v_proj").view(S, RR.NKV, RR.HD)
                q = RR.rope(RR.rms(q, W[p + "self_attn.q_norm.weight"]), pos)
                k = RR.rope(RR.rms(k, W[p + "self_attn.k_norm.weight"]), pos)
                k = k.repeat_interleave(2, 1)
                v = v.repeat_interleave(2, 1)
                a = torch.softmax(torch.einsum("qhd,khd->hqk", q, k) / 128 ** 0.5, -1)
                o = torch.einsum("hqk,khd->qhd", a, v).reshape(S, -1)
                h = h + lin(o, l, "self_attn.o_proj")
                x = RR.rms(h, W[p + "post_attention_layernorm.weight"])
                g = lin(x, l, "mlp.gate_proj")
                u = lin(x, l, "mlp.up_proj")
                h = h + lin(F.silu(g) * u, l, "mlp.down_proj")
            h = RR.rms(h, W["llm.norm.weight"])
            return (h[-T:] @ W["audio_heads.weight"].T).view(T, 8, 1025).permute(1, 0, 2)

        with torch.inference_mode():
            cl = F.log_softmax(fwd(full, am), -1)
            ul = F.log_softmax(fwd(full[:, -T:], am[-T:]), -1)
            lp = F.log_softmax(cl + 2.0 * (cl - ul), -1)
            lp[..., 1024] = -float("inf")
        pred, lpm = lp.argmax(-1).cpu().numpy(), lp.max(-1)[0].cpu().numpy()
        diff = (pred != c["case.pred"]) & (c["case.gap"] > 1e-3)
        e = np.abs(lpm - c["case.lpmax"])
        res.append((diff.mean(), e.mean(), e.max()))
    r = np.array(res)
    return r[:, 0].mean(), r[:, 1].mean(), r[:, 2].max()


def act_stats(W, cases):
    """max |x| per input channel of each GEMM, over the case states (SmoothQuant calibration)."""
    import ref_omnivoice as RR
    st = {}

    def lin_obs(x, l, name):
        m = x.abs().amax(0)
        st[(l, name)] = torch.maximum(st.get((l, name), m), m)
        return x @ W[f"llm.layers.{l}.{name}.weight"].T

    for c in cases:
        T = int(c["case.T"][0])
        ids, codes, s = (torch.from_numpy(c[k].astype(np.int64)) for k in ("case.ids", "case.codes", "case.state"))
        n, Rr = ids.shape[0], codes.shape[1]
        Sc = n + Rr + T
        full = torch.full((8, Sc), 1024, dtype=torch.long)
        full[:, :n], full[:, n:n + Rr], full[:, Sc - T:] = ids, codes, s
        am = torch.zeros(Sc, dtype=torch.bool)
        am[n:] = True
        with torch.inference_mode():
            h = RR.embed(W, full, am)
            S = h.shape[0]
            pos = torch.arange(S, device=h.device)
            for l in range(RR.NL):
                p = f"llm.layers.{l}."
                x = RR.rms(h, W[p + "input_layernorm.weight"])
                q = lin_obs(x, l, "self_attn.q_proj").view(S, 16, 128)
                k = lin_obs(x, l, "self_attn.k_proj").view(S, 8, 128)
                v = lin_obs(x, l, "self_attn.v_proj").view(S, 8, 128)
                q = RR.rope(RR.rms(q, W[p + "self_attn.q_norm.weight"]), pos)
                k = RR.rope(RR.rms(k, W[p + "self_attn.k_norm.weight"]), pos)
                a = torch.softmax(torch.einsum("qhd,khd->hqk", q, k.repeat_interleave(2, 1)) / 128 ** 0.5, -1)
                o = torch.einsum("hqk,khd->qhd", a, v.repeat_interleave(2, 1)).reshape(S, -1)
                h = h + lin_obs(o, l, "self_attn.o_proj")
                x = RR.rms(h, W[p + "post_attention_layernorm.weight"])
                g = lin_obs(x, l, "mlp.gate_proj")
                u = lin_obs(x, l, "mlp.up_proj")
                h = h + lin_obs(F.silu(g) * u, l, "mlp.down_proj")
    return st


def main():
    global GROUP
    torch.backends.cuda.matmul.allow_tf32 = False
    if len(sys.argv) > 1 and sys.argv[1] == "--groups":
        W = R.load()
        cases = [readpvf(p) for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "tests", "ref",
                                                                   "case*.pvf")))]
        print(f"{'variant':52s} argmax≠ (margin>1e-3) |Δlp| mean    |Δlp| max")
        for g in (128, 64, 32):
            GROUP = g
            Wq = {(l, n): q_rows(W[f"llm.layers.{l}.{n}.weight"]) for l in range(R.NL) for n in LIN}
            for name, kw in [(f"W8 only, groups of {g}", dict(act=False)), (f"W8A8, groups of {g}", dict(act=True))]:
                d, m, x = run(W, Wq, cases, **kw)
                print(f"{name:52s} {d * 100:8.2f}%            {m:.4f}       {x:.3f}", flush=True)
        return
    W = R.load()
    cases = [readpvf(p) for p in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "..", "tests", "ref",
                                                               "case*.pvf")))]
    Wq = {}
    for l in range(R.NL):
        for n in LIN:
            Wq[(l, n)] = q_rows(W[f"llm.layers.{l}.{n}.weight"])
    print(f"{'variant':52s} argmax≠ (margin>1e-3) |Δlp| mean    |Δlp| max")
    for name, kw in [("W8 only (f32 activations)", dict(act=False)),
                     ("W8A8 everything", dict(act=True)),
                     ("W8A8, down_proj in f32", dict(act=True, skip=("mlp.down_proj",))),
                     ("W8A8, o_proj and down_proj in f32", dict(act=True, skip=("mlp.down_proj", "self_attn.o_proj")))]:
        d, m, x = run(W, Wq, cases, **kw)
        print(f"{name:52s} {d * 100:8.2f}%            {m:.4f}       {x:.3f}", flush=True)
    stats = act_stats(W, cases)
    for alpha in (0.5, 0.7):
        sm = {}
        for (l, n), amax in stats.items():
            wmax = W[f"llm.layers.{l}.{n}.weight"].abs().amax(0)
            s = (amax.clamp_min(1e-5) ** alpha / wmax.clamp_min(1e-5) ** (1 - alpha)).clamp_min(1e-5)
            sm[(l, n)] = s
            Wq[(l, n, "s")] = q_rows(W[f"llm.layers.{l}.{n}.weight"] * s)
        d, m, x = run(W, Wq, cases, act=True, smooth=sm)
        print(f"{'W8A8 SmoothQuant alpha ' + str(alpha) + ' (calibrated on the cases themselves)':52s} {d * 100:8.2f}%"
              f"            {m:.4f}       {x:.3f}", flush=True)


if __name__ == "__main__":
    main()
