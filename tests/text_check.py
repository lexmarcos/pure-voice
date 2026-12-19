"""Checks the C text front-end (src/text.c) against the Python it replaces, id for id and bit for bit.

  uv run --project bench python -I tests/text_check.py [--pvf models/text.pvf] [--random 4000] [--sweep]

Compiles tools/text-check.c (gcc -O3 -march=znver3 -std=c11 -Wall -Wextra -Werror), generates the .pvf if missing
(tools/tok_tensors.py) and compares, per text category:
  tok     pv_tokenize           vs AutoTokenizer(snapshot)(s, add_special_tokens=False).input_ids
  prompt  pv_build_prompt       vs ids[0, :n_txt] of bench/ref_omnivoice.build_inputs (lang pt/None, with and
                                   without reference text, denoise 0/1)
  dur     pv_estimate_duration  vs RuleDurationEstimator().estimate_duration (the same double)
Corpus: falas.json and pronuncias.json from the estudio project, the reference text, hand-written cases, random strings
(fixed seed) and invalid UTF-8 (the C code must return -1). --sweep: every Unicode code point (except U+0000 and
surrogates) in contexts that expose the regex classes and NFC, against HF tokenizers.
--asan: the same with -fsanitize=address,undefined. Exits with a non-zero code on any difference.
"""
import argparse
import glob
import json
import os
import random
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
sys.path.insert(0, os.path.join(ROOT, "tools"))

REF = ("Foi essa curiosidade que me fez ir atrás dos dados. E logo percebi um problema. As informações estavam "
       "espalhadas por vários sites, como o IBGE,")
ESTUDIO = "/home/suel/projects/estudio"

EDGE = [
    "", " ", "  ", "\t", "\n", "\r\n", " \n ", "a", "'", "''", "Olá", "a\u0301", "e\u0301 a\u0300 c\u0327 a\u0303o",
    "Sa\u0303o Joa\u0303o", "n\u0303", "\u0301", "\u0301a", "a\u0323\u0301", "a\u0301\u0323", "\u1e0b\u0323", "q\u0307\u0323",
    "A\u030a", "\u212b", "\u2126", "\u0344", "\u0f73", "\u1100\u1161\u11a8", "\uac00\u11a8", "\u1100\u1161", "한국어 텍스트",
    "\U00011935\U00011930", "a\u1df6\u0301", "a\u0c3c\u0301", "\u0915\u093c", "\u0929",
    "👍", "👍🏽", "👨‍👩‍👧‍👦", "🏳️‍🌈", "❤️", "Olá 🌍! Isso é divertido 🎉", "\u200d", "\ufe0f",
    "你好，世界！", "中文 测试 和 English 混合", "（括号）测试", "全角（テスト）", "我 爱 你", "a 中 b", "中\u3000文",
    "مرحبا بالعالم", "مَرْحَبًا بِالْعَالَم", "Привет, мир!", "नमस्ते दुनिया", "Γειά σου Κόσμε", "שלום עולם", "สวัสดีชาวโลก",
    "1.625", "2,45", "R$ 182", "R$182,50", "3º", "1ª", "90%", "100.000.000", "12345678901234567890", "½ ¾ ²",
    "Em 2024, foi de 35 vírgula 8.",
    "muitos    espaços   aqui", "tab\taqui\t\tdois", "linha1\r\nlinha2\nlinha3\rfim", "  espaço na frente",
    "espaço atrás   ", "\n\nquebra antes", "quebra depois\n\n", " \t \n \r\n x", "a \n b", "x\u00a0y", "x\u2003y",
    "x\u3000y", "x\u0085y", "x\u2028y", "x\x1cy", "x\x1f y", "\x1c", "x \u00a0 y",
    "DON'T", "don't", "it's", "They'Re", "WE'LL", "I'm", "you'VE", "he'd", "'s", "'S", "x'ſ", "'ſt", "'K", "'Ll",
    "rock'n'roll", "'tis", "O'Neil", "''s", "' s",
    "inconstitucionalissimamente", "pneumoultramicroscopicossilicovulcanoconiótico", "a" * 300, "ab" * 200,
    "...!!!", "?!", "?!?!", "—", "– - —", "\"aspas\"", "«guillemets»", "“curvas”", "...", "!!!\n\n", "(a)", "[b]",
    "Ele riu [laughter] e depois [sigh] suspirou.", "[laughter]", "[sigh][sigh]", "Sério [question-en] mesmo?",
    "[laughter ]", "[Laughter]", "[laught", "x[surprise-wa]y", "[dissatisfaction-hnn]", "[[laughter]]",
    "texto <|endoftext|> no meio", "<|text_start|>", "<|text_end|>", "<|im_start|>user", "<tool_call>x</tool_call>",
    "<|text_start|><|text_end|>", "<|lang_start|>pt<|lang_end|>", "<|endoftext", "<<|endoftext|>>", "<|denoise|>",
    "<think>pensando</think>", "a<|endoftext|>\u0301", "<|endoftext|>\u0301",
    "Tudo em JSON. Olá!", "pt", "None", "O Acre tem 888 mil habitantes. Desde 1991, a população mais que dobrou.",
    "\U000105c0\U000105c1", "\U00011f04", "\U0001e030", "\U0001fbf0", "\U00031350", "x\U000e0041y",
]

# classes for random strings
RANGES = [
    (0x20, 0x7E, 30), (0xA0, 0xFF, 8), (0x100, 0x24F, 4), (0x300, 0x36F, 6), (0x370, 0x3FF, 2), (0x400, 0x4FF, 3),
    (0x590, 0x5FF, 1), (0x600, 0x6FF, 3), (0x900, 0x97F, 3), (0xE00, 0xE7F, 1), (0x1100, 0x11FF, 2),
    (0x1DC0, 0x1DFF, 2), (0x1E00, 0x1EFF, 3), (0x2000, 0x206F, 3), (0x20A0, 0x20CF, 1), (0x2100, 0x218F, 1),
    (0x3000, 0x303F, 2), (0x3040, 0x30FF, 2), (0x4E00, 0x9FFF, 4), (0xAC00, 0xD7A3, 2), (0xFF00, 0xFFEF, 2),
    (0x1F300, 0x1FAFF, 4), (0x10000, 0x3134F, 2), (0x1, 0x1F, 1), (0x80, 0x9F, 1),
]
TOKENS = [" ", " ", "\t", "\n", "\r\n", "  ", "'s", "'S", "'ll", "'RE", "'ve", "'D", "'m", "'T", "ſ", "\u212a",
          "<|endoftext|>", "<|text_start|>", "<|im_end|>", "<tool_call>", "<|", "|>", "[laughter]", "[sigh]",
          "[question-en]", "[laugh", "\u200d", "\ufe0f", "👍🏽", "（", "）", "中", "文", "a\u0301", "\u0323",
          "\u0345", "R$ ", "%", "º", "1.625", "2,45", "\u3000", "\u00a0", "\x1c", "...", "?!", "ação", "São",
          "\U00011935\U00011930", "\u1df6", "\U000105c5", "\U00011f10"]


def rand_strings(n, seed):
    rng = random.Random(seed)
    w = [r[2] for r in RANGES]
    out = []
    for _ in range(n):
        k = rng.choice([1, 2, 3, 5, 8, 13, 21, 40, 80])
        s = []
        for _ in range(k):
            if rng.random() < 0.3:
                s.append(rng.choice(TOKENS))
            else:
                a, b, _ = rng.choices(RANGES, weights=w)[0]
                cp = rng.randint(a, b)
                if 0xD800 <= cp < 0xE000:
                    cp = 0x41
                s.append(chr(cp))
        out.append("".join(s))
    return out


def corpus_estudio():
    out = []
    for f in sorted(glob.glob(os.path.join(ESTUDIO, "projetos/*/falas.json"))):
        for line in json.load(open(f, encoding="utf-8")).get("lines", []):
            for k in ("text", "pronuncia"):
                if isinstance(line.get(k), str):
                    out.append(line[k])
            for p in line.get("paragrafos", []) or []:
                if isinstance(p.get("text"), str):
                    out.append(p["text"])
    pr = json.load(open(os.path.join(ESTUDIO, "pronuncias.json"), encoding="utf-8"))
    for k, v in pr["termos"].items():
        out.append(k)
        if isinstance(v, dict):
            out += [x for x in v.values() if isinstance(x, str)]
        elif isinstance(v, str):
            out.append(v)
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def hx(s):
    if s is None:
        return None
    return (s.encode("utf-8") if isinstance(s, str) else s).hex()


class Engine:
    def __init__(self, exe, pvf):
        self.p = subprocess.Popen([exe, pvf], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def run(self, reqs):
        """reqs: list of dicts; returns the responses in the same order (in batches, without deadlocking the pipes)."""
        import threading

        def feed():
            for r in reqs:
                self.p.stdin.write(json.dumps(r) + "\n")
            self.p.stdin.flush()

        th = threading.Thread(target=feed)    # write from a thread: both pipes fill up at the same time
        th.start()
        out = [json.loads(self.p.stdout.readline()) for _ in reqs]
        th.join()
        return out

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def build(tmp, asan=False):
    exe = os.path.join(tmp, "text-check")
    opt = ["-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all"] if asan else ["-O3"]
    cmd = ["gcc", *opt, "-march=znver3", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o", exe,
           os.path.join(ROOT, "tools/text-check.c"), os.path.join(ROOT, "src/text.c"), os.path.join(ROOT, "src/pvf.c"),
           "-lm"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode or r.stderr.strip():
        print(r.stderr)
        sys.exit("compilation failed or emitted warnings")
    return exe


class Report:
    def __init__(self):
        self.counts, self.bad = {}, []

    def check(self, cat, kind, ok, ctx):
        c = self.counts.setdefault((cat, kind), [0, 0])
        c[0] += 1
        if not ok:
            c[1] += 1
            if len(self.bad) < 25:
                self.bad.append((cat, kind, ctx))


def first_diff(a, b):
    if a is None or b is None:
        return 0
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pvf", default=os.path.join(ROOT, "models/text.pvf"))
    ap.add_argument("--random", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--asan", action="store_true", help="build with AddressSanitizer/UBSan (timings are meaningless)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    import numpy as np
    import ref_omnivoice as R
    from omnivoice.utils.duration import RuleDurationEstimator

    snap = R.snapshot()
    if not os.path.exists(a.pvf):
        import tok_tensors
        from pvf import Pvf
        w = Pvf()
        for name, arr, dt in tok_tensors.text_tensors(snap):
            w.add(name, arr, dt)
        w.save(a.pvf)
        print(f"generated {a.pvf}")
    tmp = tempfile.mkdtemp(prefix="text_check_")
    eng = Engine(build(tmp, a.asan), a.pvf)
    tok = AutoTokenizer.from_pretrained(snap)
    est = RuleDurationEstimator()
    dummy_ref = np.zeros((8, 2), np.int64)

    def py_tok(s):
        return tok(s, add_special_tokens=False).input_ids

    def py_prompt(text, ref, lang, denoise):
        ids, am = R.build_inputs(tok, text, ref, dummy_ref if denoise else None, lang, 1)
        n_txt = int((~am).sum())
        return ids[0, :n_txt].tolist()

    cats = {
        "estudio": corpus_estudio(),
        "reference": [REF],
        "manual": EDGE,
        "random": rand_strings(a.random, a.seed),
    }
    rep = Report()
    rng = random.Random(a.seed + 1)
    t0 = time.time()
    for cat, strs in cats.items():
        reqs, exp = [], []
        for s in strs:
            reqs.append({"op": "tok", "text": hx(s)})
            exp.append(("tok", py_tok(s), s))
            if cat == "random":
                variants = [(rng.choice(["pt", None, "en", ""]), rng.choice([None, REF, rng.choice(strs)]),
                             rng.randint(0, 1)) for _ in range(2)]
            else:
                variants = [(l, r, d) for l in ("pt", None) for r in (None, REF) for d in (0, 1)]
            for lang, ref, dn in variants:
                reqs.append({"op": "prompt", "lang": hx(lang), "ref": hx(ref), "text": hx(s), "denoise": dn})
                exp.append(("prompt", py_prompt(s, ref, lang, dn), (s, ref, lang, dn)))
            for n, ref in ((221, REF), (25, "Nice to meet you."), (1, REF), (500, s), (221, None), (100, ""),
                           (0, REF), (221, rng.choice(strs))):
                reqs.append({"op": "dur", "text": hx(s), "ref": hx(ref), "n": n})
                exp.append(("dur", est.estimate_duration(s, ref, n), (s, ref, n)))
        got = eng.run(reqs)
        for (kind, e, ctx), g in zip(exp, got):
            if kind == "dur":
                ok = isinstance(g.get("dur"), (int, float)) and float(g["dur"]) == e
                rep.check(cat, kind, ok, (ctx, e, g.get("dur")))
            else:
                ok = g.get("ids") == e
                rep.check(cat, kind, ok, (ctx, e, g.get("ids"), first_diff(e, g.get("ids"))))
        print(f"  {cat:10s} {len(strs):6d} strings  {time.time() - t0:6.1f} s", flush=True)

    # invalid UTF-8 and small cap: the C code returns -1 (Python has no equivalent)
    bad = [b"\xc0\xaf", b"\xc1\xbf", b"\xe0\x80\xaf", b"\xed\xa0\x80", b"\xed\xbf\xbf", b"\xf0\x80\x80\x80",
           b"\xf4\x90\x80\x80", b"\xf5\x80\x80\x80", b"\xff", b"\xfe", b"\x80", b"abc\xbf", b"abc\xe2\x82",
           b"\xe2\x82", b"ol\xc3", b"\xf0\x9f\x91", b"a\xc3\x28b", b"\xf8\x88\x80\x80\x80"]
    reqs = []
    for b in bad:
        reqs += [{"op": "tok", "text": b.hex()},
                 {"op": "prompt", "lang": None, "ref": None, "text": b.hex(), "denoise": 0},
                 {"op": "prompt", "lang": b.hex(), "ref": None, "text": "61", "denoise": 0},
                 {"op": "prompt", "lang": None, "ref": b.hex(), "text": "61", "denoise": 1},
                 {"op": "dur", "text": b.hex(), "ref": hx(REF), "n": 221},
                 {"op": "dur", "text": "61", "ref": b.hex(), "n": 221}]
    got = eng.run(reqs)
    for r, g in zip(reqs, got):
        ok = g.get("ids", 0) is None or g.get("dur") == -1.0
        rep.check("invalid_utf8", r["op"], ok, (r, g))
    for s in [REF, "a", "<|endoftext|>", "Olá mundo"]:
        n = len(py_tok(s))
        g = eng.run([{"op": "tok", "text": hx(s), "cap": n - 1}, {"op": "tok", "text": hx(s), "cap": n}])
        rep.check("cap", "tok", g[0]["ids"] is None and g[1]["ids"] == py_tok(s), (s, g))

    if a.sweep:
        sweep(eng, rep, snap)

    # timing for a text of ~300 characters
    text300 = (cats["estudio"] and max((s for s in cats["estudio"] if len(s) <= 300), key=len)) or REF
    b = eng.run([{"op": "bench", "text": hx(text300), "iters": 20000}])[0]
    eng.close()
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{'category':14s} {'kind':7s} {'cases':>7s} {'errors':>6s}")
    tot = err = 0
    for (cat, kind), (n, e) in rep.counts.items():
        print(f"{cat:14s} {kind:7s} {n:7d} {e:6d}")
        tot += n
        err += e
    print(f"total {tot} cases, {err} differences")
    print(f"text of {len(text300)} characters ({b['n_tok']} tokens): pv_tokenize {b['us_tok']:.2f} us, "
          f"pv_build_prompt (pt, ref, denoise) {b['us_prompt']:.2f} us, pv_estimate_duration {b['us_dur']:.2f} us; "
          f"pv_text_open {b['open_ms']:.2f} ms")
    for cat, kind, ctx in rep.bad:
        print(f"\n[{cat}/{kind}] {ctx!r}"[:1500])
    sys.exit(1 if err else 0)


def sweep(eng, rep, snap):
    """Every code point in contexts that separate letter/digit/space/other in the regex and expose NFC and
    combining classes; reference: tokenizers (Rust) with the snapshot's tokenizer.json."""
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(os.path.join(snap, "tokenizer.json"))
    ctx = ["a{}a", "a{}!", "{}", "a{}\u0301", "a\u0323{}\u0301", "a\u0301{}", "a{}\u0323", "'{}a", " {} ", "\u1100{}",
           "\n{}\n", "'{}ea", "'r{}a", "'{}la", "'l{}a"]
    cps = [cp for cp in range(1, 0x110000) if not 0xD800 <= cp < 0xE000]
    t0 = time.time()
    for k in range(0, len(cps), 50000):
        strs = [f.format(chr(cp)) for cp in cps[k:k + 50000] for f in ctx]
        exp = [e.ids for e in tk.encode_batch(strs, add_special_tokens=False)]
        got = eng.run([{"op": "tok", "text": hx(s)} for s in strs])
        for s, e, g in zip(strs, exp, got):
            rep.check("sweep", "tok", g["ids"] == e, ([hex(ord(c)) for c in s], e, g["ids"]))
    print(f"  sweep      {len(cps)} code points x {len(ctx)} contexts  {time.time() - t0:6.1f} s", flush=True)


if __name__ == "__main__":
    main()
