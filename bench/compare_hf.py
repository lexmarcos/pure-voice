"""Engine (f16) vs HF's fp16 OmniVoice (what estudio runs) on real paragraphs from the estudio projects.

  uv run python -I compare_hf.py [-n 24] [--out results/compare]

Same parameters as estudio (32 steps, guidance 2, voice lucas, language pt, no forced duration). Seeds are not
comparable (the engine's noise is different), so the comparison is distributional: Whisper large-v3 WER on each
audio, duration and generation time (the two interleaved, model already loaded and warmed up; the engine via the CLI,
which reloads the model on every call: the time used is the "total" it measures itself, excluding the load).
Writes the WAVs to --out for listening.
"""
import argparse, glob, json, os, re, subprocess, sys, time

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ref_omnivoice as R  # noqa: E402


def paragraphs(n):
    out = []
    for f in sorted(glob.glob("/home/suel/projects/estudio/projetos/*/falas.json")):
        for line in json.load(open(f)).get("lines", []):
            for p in line.get("paragrafos", []):
                t = p.get("manual") or p.get("falado") or p.get("text")
                if isinstance(t, str) and 40 <= len(t) <= 400:
                    out.append(t.strip())
    out = sorted(set(out))
    rng = np.random.default_rng(7)
    return [out[i] for i in rng.choice(len(out), size=min(n, len(out)), replace=False)]


def norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return s.split()


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=24)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "compare"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    texts = paragraphs(a.n)
    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import VoiceClonePrompt
    m = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
    codes, rtext, rrms = R.voice_prompt()
    prompt = VoiceClonePrompt(ref_audio_tokens=codes.cuda(), ref_text=rtext, ref_rms=rrms)
    m.generate(text="Aquecendo.", language="pt", voice_clone_prompt=prompt)
    cli = [os.path.join(ROOT, "build", "purevoice"), "-m", os.path.join(ROOT, "models", "omnivoice-f16.pvf"), "-v",
           os.path.join(ROOT, "voices", "lucas.pvf")]
    rows = []
    for i, t in enumerate(texts):
        torch.manual_seed(i)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        audio = m.generate(text=t, language="pt", voice_clone_prompt=prompt, num_step=32, guidance_scale=2.0)[0]
        torch.cuda.synchronize()
        th = time.perf_counter() - t0
        hp = os.path.join(a.out, f"{i:02d}-hf.wav")
        sf.write(hp, audio, 24000, subtype="PCM_16")
        ep = os.path.join(a.out, f"{i:02d}-engine.wav")
        r = subprocess.run(cli + ["-t", t, "-o", ep, "--seed", str(i), "--warmup", "400"], capture_output=True, text=True, timeout=300)
        if r.returncode:
            sys.exit(r.stderr)
        te = float(re.search(r"total ([\d.]+) ms", r.stderr).group(1)) / 1e3
        rows.append(dict(i=i, text=t, hf=hp, engine=ep, t_hf=th, t_engine=te, d_hf=len(audio) / 24000,
                         d_engine=sf.info(ep).duration))
        print(f"{i:02d}: HF {th:.2f} s, engine {te:.2f} s | {len(t)} characters", flush=True)
    del m
    torch.cuda.empty_cache()
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", torch_dtype=torch.float16,
                   device="cuda:0")
    for r in rows:
        for k in ("hf", "engine"):
            x, _ = sf.read(r[k], dtype="float32")
            r["asr_" + k] = asr({"array": x, "sampling_rate": 24000},
                                generate_kwargs={"language": "portuguese", "task": "transcribe"})["text"].strip()
            r["wer_" + k] = wer(r["text"], r["asr_" + k])
    json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), ensure_ascii=False, indent=1)
    W = lambda k: np.mean([r[k] for r in rows]) * 100  # noqa: E731
    print(f"\n{len(rows)} paragraphs | mean WER: HF fp16 {W('wer_hf'):.1f}%  engine {W('wer_engine'):.1f}%")
    print(f"total time: HF {sum(r['t_hf'] for r in rows):.1f} s  engine {sum(r['t_engine'] for r in rows):.1f} s | "
          f"audio {sum(r['d_hf'] for r in rows):.0f} s / {sum(r['d_engine'] for r in rows):.0f} s")
    for r in rows:
        if max(r["wer_hf"], r["wer_engine"]) > 0.15:
            print(f"  {r['i']:02d} WER HF {r['wer_hf'] * 100:.0f}% engine {r['wer_engine'] * 100:.0f}%: {r['text'][:70]}")
            print(f"       HF:     {r['asr_hf'][:110]}\n       engine: {r['asr_engine'][:110]}")


if __name__ == "__main__":
    main()
