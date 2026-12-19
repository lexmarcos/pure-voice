"""Converts k2-fsa/OmniVoice (HF safetensors) to the engine's .pvf.

  uv run --project bench python -I tools/convert.py --dtype f16 -o models/omnivoice-f16.pvf
  uv run --project bench python -I tools/convert.py --dtype f32 -o models/omnivoice-f32.pvf   (fidelity)

--dtype applies to the backbone GEMM matrices, the audio_heads and the text table. The audio decoder stays entirely in
f32 (it is ~2% of the time; in f16 the audio error went to ~3e-3 of peak, in f32 it stays at ~1e-5), as do norms, audio
embeddings, RoPE and biases.

Tensors (transformations the engine does not redo):
  arch.omnivoice (i32 [format version, dtype 0=f32 1=f16])
  embed (151676 x 1024): text table; stays in the mmap, the engine copies only the prompt rows
  aemb (8200 x 1024, f32): audio embeddings, row c * 1025 + id
  L{i}.qkv (4096 x 1024 = [q 2048; k 1024; v 1024]), L{i}.o (1024 x 2048), L{i}.gu (6144 x 1024 = [gate; up]),
  L{i}.down (1024 x 3072): W[n][k], k contiguous
  L{i}.in, L{i}.post (1024), L{i}.qn, L{i}.kn (128), norm (1024): f32
  rope.inv (64, f32): 1 / 1e6^(2j / 128), the same computation as HF in f32
  heads (8200 x 1024)
  sched.ts (f64, 65 x 65): row n = the n + 1 generate timesteps for num_step n and t_shift 0.1, as torch computes them
      (vectorized f32 linspace, then t_shift * t / (1 + (t_shift - 1) * t) in f32, then .tolist()); the engine
      does the rest of the schedule computation in double, like Python
  dac.tab (8 x 1024 x 256, f32): fc2(project_out_q(embed_q[code])) without biases; dac.b0 (256): fc2(sum of the
      project_out biases) + fc2 bias. The decoder input is dac.b0 + sum_q dac.tab[q][code]
  dac.c1.w (7 x 1024 x 256) / dac.c1.b: input conv, per tap: W_j[co][ci]
  dac.B{b}.a (snake before the ConvTranspose), dac.B{b}.t.w (2s x Cout x Cin, per tap), dac.B{b}.t.b,
  dac.B{b}.R{r}.a1 / .w1 (7 x C x C) / .b1 / .a2 / .w2 (C x C) / .b2: residual units (dilation 1, 3, 9)
  dac.a (32), dac.c2.w (7 x 1 x 32), dac.c2.b (1)
  tok.* / dur.*: tokenizer and duration estimator tables (tools/tok_tensors.py)
"""
import argparse, glob, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvf import Pvf  # noqa: E402

FORMAT = 1
NL = 28
STRIDES = (8, 5, 4, 2, 3)


def snapshot():
    return glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/*/"))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--no-text", action="store_true", help="without the tokenizer tables (core tests only)")
    a = ap.parse_args()
    from safetensors import safe_open
    snap = snapshot()
    W = {}
    with safe_open(snap + "model.safetensors", "pt") as sf:
        for k in sf.keys():
            W[k] = sf.get_tensor(k)
    with safe_open(snap + "audio_tokenizer/model.safetensors", "pt") as sf:
        for k in sf.keys():
            if k.startswith(("acoustic_decoder.", "fc2.", "quantizer.")):
                W["tok." + k] = sf.get_tensor(k)
    g = lambda k: W[k].float().numpy()  # noqa: E731
    dt = a.dtype
    out = Pvf()
    out.add("arch.omnivoice", np.array([FORMAT, 1 if dt == "f16" else 0], np.int32), "i32")
    assert W["codebook_layer_offsets"].tolist() == [i * 1025 for i in range(8)]

    # --- backbone
    out.add("embed", g("llm.embed_tokens.weight"), dt)
    out.add("aemb", g("audio_embeddings.weight"), "f32")
    for i in range(NL):
        p = f"llm.layers.{i}."
        out.add(f"L{i}.qkv", np.concatenate([g(p + "self_attn.q_proj.weight"), g(p + "self_attn.k_proj.weight"),
                                             g(p + "self_attn.v_proj.weight")]), dt)
        out.add(f"L{i}.o", g(p + "self_attn.o_proj.weight"), dt)
        out.add(f"L{i}.gu", np.concatenate([g(p + "mlp.gate_proj.weight"), g(p + "mlp.up_proj.weight")]), dt)
        out.add(f"L{i}.down", g(p + "mlp.down_proj.weight"), dt)
        out.add(f"L{i}.in", g(p + "input_layernorm.weight"), "f32")
        out.add(f"L{i}.post", g(p + "post_attention_layernorm.weight"), "f32")
        out.add(f"L{i}.qn", g(p + "self_attn.q_norm.weight"), "f32")
        out.add(f"L{i}.kn", g(p + "self_attn.k_norm.weight"), "f32")
    out.add("norm", g("llm.norm.weight"), "f32")
    inv = 1.0 / (1e6 ** (torch.arange(0, 128, 2, dtype=torch.int64).float() / 128))
    out.add("rope.inv", inv.numpy(), "f32")
    out.add("heads", g("audio_heads.weight"), dt)
    ts = np.zeros((65, 65), np.float64)
    for n in range(1, 65):
        t = torch.linspace(0.0, 1.0, n + 1)
        ts[n, :n + 1] = (0.1 * t / (1 + (0.1 - 1) * t)).tolist()
    out.add("sched.ts", ts, "f64")

    # --- audio decoder
    with torch.no_grad():
        fc2w, fc2b = W["tok.fc2.weight"].double(), W["tok.fc2.bias"].double()
        tab, bsum = [], 0
        for q in range(8):
            p = f"tok.quantizer.quantizers.{q}."
            e = W[p + "codebook.embed"].double()  # (1024, 64)
            tab.append((e @ W[p + "project_out.weight"].double().T) @ fc2w.T)  # (1024, 256)
            bsum = bsum + W[p + "project_out.bias"].double()
        out.add("dac.tab", torch.stack(tab).float().numpy(), "f32")
        out.add("dac.b0", (fc2w @ bsum + fc2b).float().numpy(), "f32")
    p = "tok.acoustic_decoder."
    conv = lambda w: np.ascontiguousarray(w.transpose(2, 0, 1))  # (Cout, Cin, K) -> (K, Cout, Cin)  # noqa: E731
    out.add("dac.c1.w", conv(g(p + "conv1.weight")), "f32")
    out.add("dac.c1.b", g(p + "conv1.bias"), "f32")
    for b in range(5):
        pb = f"{p}block.{b}."
        out.add(f"dac.B{b}.a", g(pb + "snake1.alpha").reshape(-1), "f32")
        tw = g(pb + "conv_t1.weight")  # (Cin, Cout, 2s)
        out.add(f"dac.B{b}.t.w", np.ascontiguousarray(tw.transpose(2, 1, 0)), "f32")  # (2s, Cout, Cin)
        out.add(f"dac.B{b}.t.b", g(pb + "conv_t1.bias"), "f32")
        for r in range(3):
            pr = f"{pb}res_unit{r + 1}."
            out.add(f"dac.B{b}.R{r}.a1", g(pr + "snake1.alpha").reshape(-1), "f32")
            out.add(f"dac.B{b}.R{r}.w1", conv(g(pr + "conv1.weight")), "f32")
            out.add(f"dac.B{b}.R{r}.b1", g(pr + "conv1.bias"), "f32")
            out.add(f"dac.B{b}.R{r}.a2", g(pr + "snake2.alpha").reshape(-1), "f32")
            out.add(f"dac.B{b}.R{r}.w2", g(pr + "conv2.weight")[:, :, 0], "f32")
            out.add(f"dac.B{b}.R{r}.b2", g(pr + "conv2.bias"), "f32")
    out.add("dac.a", g(p + "snake1.alpha").reshape(-1), "f32")
    out.add("dac.c2.w", conv(g(p + "conv2.weight")), "f32")
    out.add("dac.c2.b", g(p + "conv2.bias"), "f32")

    # --- text
    if a.no_text:
        pass
    else:
        from tok_tensors import text_tensors
        for name, arr, d in text_tensors(snap):
            out.add(name, arr, d)
    size = out.save(a.out)
    print(f"{a.out}: {len(out.T)} tensors, {size / 2**20:.1f} MiB ({dt})")


if __name__ == "__main__":
    main()
