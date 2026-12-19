"""Checks src/post.c against the Python code it replaces, bit for bit.

  bench/.venv/bin/python tests/post_check.py [--quick]

- pv_postprocess vs OmniVoice._post_process_audio (the real function, called without an instance, with a
  minimal object with sampling_rate = 24000 and OmniVoiceGenerationConfig()): same length and
  same float32 bits, for ref_rms None / 0.05 / 0.0999 / 0.1 / 0.3 (and an exact float32 value).
  When Python raises an exception (empty audio after silence removal with ref_rms None), C must
  return 0 samples.
- pv_wav_write_pcm16 vs soundfile.write(subtype="PCM_16"): byte-for-byte identical files.
- pv_wav_read vs soundfile.read(dtype="float32") (+ channel averaging as in load_audio).
Builds the CLI (tools/post-check.c) with the project flags (no warnings) and also with
-std=gnu11 -ffp-contract=fast, as an extra check (the fade has a barrier against FMA; in
practice the float32 conversion already absorbs the difference, so that build alone does not prove it).
Without the studio WAVs, uses synthetic speech-like signals.
"""
import atexit
import glob
import random
import shutil
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
SR = 24000
REFS = [None, 0.05, 0.0999, 0.1, 0.3, float(np.float32(0.0731)), 0.0, float("nan")]
QUICK = "--quick" in sys.argv

warnings.filterwarnings("ignore")


# ------------------------------------------------------------------------------------------------
# build


def build():
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    srcs = [str(ROOT / "src/post.c"), str(ROOT / "tools/post-check.c")]
    bins = {}
    for name, std in (("post-check", "-std=c11"), ("post-check-gnu", "-std=gnu11")):
        exe = out / name
        cmd = ["gcc", "-O3", "-march=znver3", std, "-Wall", "-Wextra", *srcs, "-lm", "-o", str(exe)]
        if std == "-std=gnu11":
            cmd.insert(4, "-ffp-contract=fast")
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if r.returncode or r.stderr.strip():
            print(" ".join(cmd))
            print(r.stderr)
            sys.exit("build failed (or there were warnings)")
        bins[name] = exe
    return bins


class Cli:
    """Persistent process in batch mode (one command per line on stdin)."""

    def __init__(self, exe):
        self.p = subprocess.Popen([str(exe), "batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, *args):
        self.p.stdin.write(" ".join(str(a) for a in args) + "\n")
        self.p.stdin.flush()
        lines = []
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError("CLI died")
            if ln.startswith(("OK ", "ERR ")):
                return ln.startswith("OK "), lines
            lines.append(ln.strip())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=30)


# ------------------------------------------------------------------------------------------------
# Python reference


def reference():
    from omnivoice.models.omnivoice import OmniVoice, OmniVoiceGenerationConfig

    class Stub:
        sampling_rate = SR

    cfg = OmniVoiceGenerationConfig()
    assert cfg.postprocess_output and cfg.pad_duration == 0.1 and cfg.fade_duration == 0.1

    def run(audio, ref):
        try:
            y = OmniVoice._post_process_audio(Stub(), audio[np.newaxis, :], ref_rms=ref, gen_config=cfg)
        except Exception as e:  # noqa: BLE001
            return e
        assert y.dtype == np.float32 and y.shape[0] == 1, (y.dtype, y.shape)
        return np.ascontiguousarray(y[0])

    return run


# ------------------------------------------------------------------------------------------------
# cases


def f32(x):
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32))


def ms(t):
    return int(round(t * SR / 1000))


def real_files():
    takes = sorted(glob.glob("/home/suel/projects/estudio/projetos/*/voz/**/*.wav", recursive=True))
    finals = sorted(glob.glob("/home/suel/projects/estudio/projetos/*/assets/voz/*.wav"))
    # OmniVoice generates at 24 kHz; the rest (e.g. 48 kHz from other sources) is left out
    takes = [f for f in takes if sf.info(f).samplerate == SR]
    finals = [f for f in finals if sf.info(f).samplerate == SR]
    rnd = random.Random(1234)
    nt, nf = (6, 3) if QUICK else (26, 12)
    pick_t = rnd.sample(takes, min(nt, len(takes)))
    pick_f = rnd.sample(finals, min(nf, len(finals)))
    if finals and not QUICK:  # the longest one, as a load test
        longest = max(finals, key=lambda f: sf.info(f).frames)
        if longest not in pick_f:
            pick_f.append(longest)
    return pick_t + pick_f


def load(f):
    x, sr = sf.read(f, dtype="float32", always_2d=True)
    assert sr == SR, (f, sr)
    return f32(x.mean(axis=1) if x.shape[1] > 1 else x[:, 0])


def fake_speech(seed):
    """Speech-like signal: enveloped harmonic syllables, short pauses, 100 ms of padding."""
    rng = np.random.default_rng(100 + seed)
    out = [np.zeros(ms(100), np.float32)]
    for _ in range(int(rng.integers(8, 20))):
        n = ms(float(rng.uniform(80, 300)))
        t = np.arange(n) / SR
        f0 = rng.uniform(90, 220)
        syl = sum(np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6)) / h for h in range(1, 8))
        syl = syl * np.hanning(n) * rng.uniform(0.05, 0.4) + rng.standard_normal(n) * 0.003
        out += [syl, np.zeros(ms(float(rng.uniform(0, 250))))]
    out.append(np.zeros(ms(100)))
    return f32(np.concatenate(out))


def alt(c, n):
    """Constant-amplitude c/32768 block with alternating sign: audioop rms is exactly c."""
    v = np.full(n, c / 32768.0, dtype=np.float32)
    v[1::2] *= -1
    return v


def synthetic(speech):
    rng = np.random.default_rng(7)
    sp = [s for s in speech[:6]]
    # strip the already applied pad/fade so it looks like raw decoder output
    raw = [s[ms(100): len(s) - ms(100)] for s in sp]
    a, b, c = raw[0], raw[1 % len(raw)], raw[2 % len(raw)]
    cases = {}
    Z = lambda t: np.zeros(ms(t), np.float32)  # noqa: E731

    for g in (300, 499, 500, 501, 600, 990, 1000, 1001, 1011, 1200, 3000):
        cases[f"gap{g}"] = np.concatenate([a, Z(g), b])
    cases["gaps_multi"] = np.concatenate([Z(50), a, Z(700), b, Z(1300), c, Z(3000), a, Z(20)])
    for lvl in (60, 100, 103, 104, 110):
        for g in (600, 1200):
            cases[f"floor{lvl}_{g}"] = np.concatenate([a, alt(lvl, ms(g)), b])
    for db in (-52.0, -50.5, -50.0, -49.5, -48.0):
        amp = 10 ** (db / 20)
        noise = f32(rng.standard_normal(ms(1500)) * amp)
        cases[f"gauss{db}"] = np.concatenate([noise[: ms(400)], a, noise, b, noise[: ms(900)]])
        cases[f"gaussbed{db}"] = f32(np.concatenate([a, Z(1500), b]) + rng.standard_normal(len(a) + ms(1500) + len(b)) * amp)
    for lead in (0, 5, 50, 99, 100, 101, 250, 777, 2000):
        for trail in (0, 13, 100, 101, 640, 2000):
            if QUICK and (lead + trail) % 3:
                continue
            cases[f"edge{lead}_{trail}"] = np.concatenate([Z(lead), b, Z(trail)])
    for dc in (0.01, -0.003, 100 / 32768, -104 / 32768):
        cases[f"dc{dc:.5f}"] = f32(np.concatenate([Z(800), a, Z(1200), b, Z(300)]) + dc)
    cases["clip4"] = f32(np.concatenate([a, Z(600), b]) * 4.0)
    cases["clip_extreme"] = f32(np.concatenate([a * 1e5, [np.inf, -np.inf, 3e38, -3e38, 1.0, -1.0, 1.0001, -1.0001], Z(700), b]))
    cases["nan"] = f32(np.concatenate([a[: ms(800)], [np.nan] * 7, a[ms(800):]]))
    cases["offgrid_small"] = f32(np.concatenate([Z(900), a, Z(900)]) + rng.uniform(-3e-5, 3e-5, len(a) + ms(1800)))
    cases["neg_tiny"] = f32(np.concatenate([a, -np.full(ms(800), 2e-5), b]))
    cases["silence2s"] = Z(2000)
    cases["silence_floor"] = alt(103, ms(2000))
    cases["silence_floor104"] = alt(104, ms(2000))
    cases["silence_noise"] = f32(rng.standard_normal(ms(2500)) * 10 ** (-60 / 20))
    for t in (400, 499, 500, 501, 510, 511):
        cases[f"zeros{t}"] = Z(t)
    for n in (0, 1, 2, 11, 12, 13, 36, 60, 100, 239, 240, 241, 2399, 2400, 2401, 4799, 4800, 4801):
        cases[f"short{n}_noise"] = f32(rng.uniform(-0.3, 0.3, n))
        cases[f"short{n}_speech"] = f32(a[ms(500): ms(500) + n])
    for r in range(24):
        if QUICK and r % 5:
            continue
        for base in (400, 1237, 2503):
            n = 24 * base + r
            x = f32(np.concatenate([a, a])[:n])
            if base == 1237:  # trailing silence to exercise last_slice_start
                x[n // 3:] = 0
            cases[f"len{base}x24+{r}"] = x
    # random structures: speech / silence / noise at the threshold, durations with fractional ms
    for k in range(10 if QUICK else 60):
        parts = []
        for _ in range(rng.integers(1, 7)):
            kind = rng.integers(0, 4)
            n = int(rng.integers(1, 2600)) * 24 + int(rng.integers(0, 24))
            if kind == 0:
                src = raw[int(rng.integers(0, len(raw)))]
                o = int(rng.integers(0, max(1, len(src) - n)))
                parts.append(src[o: o + n] * np.float32(rng.uniform(0.05, 2.0)))
            elif kind == 1:
                parts.append(np.zeros(n, np.float32))
            elif kind == 2:
                parts.append(alt(int(rng.integers(95, 112)), n))
            else:
                parts.append(f32(rng.standard_normal(n) * 10 ** (rng.uniform(-56, -46) / 20)))
        cases[f"rand{k}"] = f32(np.concatenate(parts))
    return {k: f32(v) for k, v in cases.items()}


# ------------------------------------------------------------------------------------------------


def describe(a, b):
    if len(a) != len(b):
        return f"length C={len(a)} Python={len(b)}"
    ia, ib = a.view(np.uint32), b.view(np.uint32)
    d = np.nonzero(ia != ib)[0]
    i = int(d[0])
    return f"{len(d)} samples differ; first at {i}: C={a[i]!r} ({ia[i]:08x}) Python={b[i]!r} ({ib[i]:08x})"


def main():
    bins = build()
    clis = {k: Cli(v) for k, v in bins.items()}
    ref_post = reference()
    tmp = Path(tempfile.mkdtemp(prefix="post_check_"))
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    fin, fout = tmp / "in.f32", tmp / "out.f32"
    stats = {"post_ok": 0, "post_fail": 0, "post_raise": 0, "wav_ok": 0, "wav_fail": 0, "read_ok": 0, "read_fail": 0}
    fails = []

    def fail(kind, msg):
        stats[kind + "_fail"] += 1
        fails.append(f"[{kind}] {msg}")

    files = real_files()
    speech = [load(f) for f in files]
    if len(speech) < 3:
        print("few real WAVs: filling in with synthetic speech")
        speech += [fake_speech(s) for s in range(8)]
    cases = {"real:" + str(Path(f).relative_to("/home/suel/projects/estudio/projetos")): x for f, x in zip(files, speech)}
    n_real = len(cases)
    cases.update(synthetic(speech))
    print(f"{len(cases)} inputs ({n_real} real, {len(cases) - n_real} synthetic) x {len(REFS)} ref_rms")

    t_py = t0 = time.time()
    t_py = 0.0
    wav_inputs = []
    for name, x in cases.items():
        x.tofile(fin)
        for ref in REFS:
            a = time.time()
            want = ref_post(x, ref)
            t_py += time.time() - a
            rs = "none" if ref is None else repr(ref)
            for cname, cli in clis.items():
                ok, _ = cli("post", fin, rs, fout)
                if not ok:
                    fail("post", f"{name} ref={rs} [{cname}]: CLI failed")
                    continue
                got = np.fromfile(fout, dtype=np.float32)
                if isinstance(want, Exception):
                    if len(got) == 0:
                        stats["post_raise"] += 1
                    else:
                        fail("post", f"{name} ref={rs} [{cname}]: Python raised {type(want).__name__}: {want}; C gave {len(got)} samples")
                elif len(got) == len(want) and got.tobytes() == want.tobytes():
                    stats["post_ok"] += 1
                else:
                    fail("post", f"{name} ref={rs} [{cname}]: {describe(got, want)}")
            if not isinstance(want, Exception) and (ref is None or ref == 0.05) and len(wav_inputs) < 400:
                wav_inputs.append((f"post({name}, {rs})", want))
    print(f"pv_postprocess: {time.time() - t0:.1f} s total ({t_py:.1f} s in the Python reference)")

    # ---- WAV writer
    k = np.arange(-32768, 32768, dtype=np.float64)
    grid = np.concatenate([k / 32768, k / 32767, (k + 0.5) / 32768, (k + 0.5) / 32767]).astype(np.float32)
    sweep = np.concatenate([grid, np.nextafter(grid, np.float32(np.inf)), np.nextafter(grid, np.float32(-np.inf))])
    rng = np.random.default_rng(3)
    specials = f32([0.0, -0.0, np.nan, -np.nan, np.inf, -np.inf, 1.0, -1.0, 2.0, -2.0, 1e30, -1e30, 3.4e38, -3.4e38,
                    1e-45, -1e-45, 1e-40, -1e-40, 0.99999994, -0.99999994, 1.0000001, -1.0000001, 32767 / 32768,
                    -32768 / 32768, 0.5 / 32768, -0.5 / 32768, 1.5 / 32768, -1.5 / 32768])
    wav_inputs += [("empty", f32([])), ("specials", specials), ("grid_sweep", f32(sweep)),
                   ("uniform±3", f32(rng.uniform(-3, 3, 1_000_000))), ("normal", f32(rng.standard_normal(200_000) * 0.3))]
    wav_inputs += [(f"input {n}", x) for n, x in list(cases.items())[:: 7]]
    fa, fb = tmp / "py.wav", tmp / "c.wav"
    for name, x in wav_inputs:
        sf.write(fa, x, SR, subtype="PCM_16")
        x.tofile(fin)
        ok, _ = clis["post-check"]("wav", fin, SR, fb)
        a, b = fa.read_bytes(), fb.read_bytes() if ok else b""
        if ok and a == b:
            stats["wav_ok"] += 1
        else:
            i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
            extra = ""
            if i >= 44 and i - 44 < 2 * len(x):
                s = (i - 44) // 2
                extra = f" sample {s}: x={x[s]!r} py={int.from_bytes(a[44 + 2 * s:46 + 2 * s], 'little', signed=True)} c={int.from_bytes(b[44 + 2 * s:46 + 2 * s], 'little', signed=True)}"
            fail("wav", f"{name}: sizes {len(a)}/{len(b)}, first differing byte at {i}{extra}")

    # ---- WAV reader
    stereo16, stereof = tmp / "st16.wav", tmp / "stf.wav"
    st = f32(rng.uniform(-1, 1, (48000, 2)))
    sf.write(stereo16, st, SR, subtype="PCM_16")
    sf.write(stereof, st, SR, subtype="FLOAT")
    monof = tmp / "mf.wav"
    sf.write(monof, st[:, 0], 22050, subtype="FLOAT")
    for f in [*files[:12], str(stereo16), str(stereof), str(monof), str(fa)]:
        data, sr = sf.read(f, dtype="float32", always_2d=True)
        want = f32(np.mean(data.T, axis=0)) if data.shape[1] > 1 else f32(data[:, 0])
        ok, lines = clis["post-check"]("read", f, fout)
        got = np.fromfile(fout, dtype=np.float32) if ok else None
        if ok and lines == [f"{sr} {len(want)}"] and got.tobytes() == want.tobytes():
            stats["read_ok"] += 1
        else:
            fail("read", f"{f}: {lines} vs {sr} {len(want)}")

    # ---- timing on 30 s of raw speech (with silences in between)
    raw = [s[ms(100): len(s) - ms(100)] for s in speech[:8]]
    parts, tot = [], 0
    i = 0
    while tot < 30 * SR:
        parts += [raw[i % len(raw)], np.zeros(ms(700 + 150 * (i % 5)), np.float32)]
        tot += len(parts[-2]) + len(parts[-1])
        i += 1
    x30 = f32(np.concatenate(parts)[: 30 * SR])
    x30.tofile(fin)
    a = time.time()
    for _ in range(3):
        ref_post(x30, None)
    py_ms = (time.time() - a) / 3 * 1e3
    timing = []
    for rs in ("none", "0.05"):
        ok, lines = clis["post-check"]("bench", fin, rs, 300)
        timing += lines
    for c in clis.values():
        c.close()

    print()
    print(f"pv_postprocess   : {stats['post_ok']} bit-identical, {stats['post_raise']} cases where Python raises and C gives 0 samples, "
          f"{stats['post_fail']} failures  (x{len(clis)} binaries: -std=c11 and -std=gnu11 -ffp-contract=fast)")
    print(f"pv_wav_write_pcm16: {stats['wav_ok']} byte-identical files, {stats['wav_fail']} failures")
    print(f"pv_wav_read       : {stats['read_ok']} identical, {stats['read_fail']} failures")
    print("timing (30 s):")
    for t in timing:
        print("  C     :", t)
    print(f"  Python: _post_process_audio with ref_rms None: {py_ms:.1f} ms")
    for f in fails[:25]:
        print("  FAIL", f)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
