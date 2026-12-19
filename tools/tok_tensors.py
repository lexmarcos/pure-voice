"""Text front-end tables (src/text.c) for the .pvf container.

  text_tensors(snapshot_dir) -> [(name, array, dtype)]   (the model converter imports this function)
  uv run --project bench python -I tools/tok_tensors.py -o models/text.pvf

Sources (nothing is typed by hand):
  - the snapshot's tokenizer.json: BPE merges (ids), ids of the 256 ByteLevel bytes, the 33 added tokens;
  - Python 3.11 unicodedata (Unicode 14.0): categories, canonical combining class, decompositions, compositions,
    str.isspace, casefold;
  - HF's tokenizers library (Rust) corrects whatever it sees differently from Python's 14.0 (see _hf_overrides):
    its regex knows ~9.4k letters/digits from Unicode 15/16 that Python's 14.0 does not, and its NFC uses older
    data (51 marks with class 0, U+11938 without decomposition) -- versions inferred by probing
    (tokenizers 0.23.3); regenerate if tokenizers changes. The C tokenizer has
    to reproduce HF, not Python; the duration, on the other hand, uses Python's unicodedata with no correction;
  - omnivoice.utils.duration.RuleDurationEstimator: weights and range table.

Tensors:
  tok.ucd_idx  i32 [4352]          block (of 256 code points) of each 256-code-point range
  tok.ucd_prop u8  [nblocks, 256]  per-code-point properties (bits below)
  tok.ucd_ccc  u8  [nblocks, 256]  canonical combining class as seen by HF's NFC
      0-2  duration class (Python 14.0 category): 0 other, 1 M*, 2 P*/S*, 3 Z*, 4 N*
      3    \\p{L} of the HF regex          4  \\p{N} of the HF regex
      5    \\s of the HF regex (White_Space: 9-D, 85, Zs, Zl, Zp)
      6    Python str.isspace() (strip, re \\s of _combine_text)
      7    NFC may change the text from here on (class != 0, decomposition, or 2nd member of a composition)
  tok.dec_cp   i32 [nd]            code points with a full canonical decomposition (sorted; no Hangul)
  tok.dec_off  i32 [nd + 1]        start of each decomposition in tok.dec_seq
  tok.dec_seq  i32 [*]
  tok.comp     i64 [nc, 2]         (first << 21 | second, composite), sorted by key (no Hangul)
  tok.fold     i32 [nf, 2]         (code point, lowercase ASCII letter) for the regex's (?i:'s|'t|...)
  tok.byte_id  i32 [256]           id of the initial symbol of each byte (ByteLevel)
  tok.merges   i32 [nm, 3]         (left, right, result) in priority order (rank = index)
  tok.added    u8  [*]             contents of the added tokens, \\0-separated
  tok.added_id i32 [na]
  tok.nonverbal u8 [*]             names of the [laughter], [sigh], ... tags from omnivoice._NONVERBAL_PATTERN, \\0-separated
  dur.weights  i64 [nw]            bits of the doubles of RuleDurationEstimator().weights (in dict order)
  dur.special  i32 [7]             index into dur.weights of latin, space, mark, punctuation, digit, cjk, default
  dur.rng_end  i32 [nr]            (inclusive) end of each range of RuleDurationEstimator().ranges
  dur.rng_w    i32 [nr]            weight index of each range
"""
import argparse
import glob
import json
import os
import sys
import unicodedata as ud

import numpy as np

NCP = 0x110000
HANGUL_S, HANGUL_N = 0xAC00, 11172


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def _chars():
    return (cp for cp in range(NCP) if not 0xD800 <= cp < 0xE000)


def _hf_overrides(tk, cat):
    """-> (extra letters and digits of the HF regex, code points whose combining class HF's NFC ignores,
    Python composition pairs that HF does not compose, HF decompositions per code point)."""
    from tokenizers import normalizers
    pt = tk.pre_tokenizer
    nfd, nfc = normalizers.NFD(), normalizers.NFC()
    # 1) regex classes for the code points Python's 14.0 does not know (the assigned ones were checked one by
    #    one: identical; tests/text_check.py --sweep redoes the full sweep)
    extra_l, extra_n = [], []
    for cp in list(range(0x40000)) + list(range(0xE0000, 0xF0000)):
        if 0xD800 <= cp < 0xE000 or cat[cp] != "Cn":
            continue
        c = chr(cp)
        a = len(pt.pre_tokenize_str("a" + c + "a"))
        if a == 1:
            extra_l.append(cp)
        elif a == 3 and len(pt.pre_tokenize_str("a" + c + "!")) == 3:
            extra_n.append(cp)
    # 2) combining class: HF can only have 0 where Python has v > 0 (Unicode stability); checked against
    #    a reference mark that Python would reorder
    ccc0 = []
    for cp in _chars():
        v = ud.combining(chr(cp))
        if not v:
            continue
        c = chr(cp)
        ref = "\u0345" if v < 240 else "\u0301"          # ccc 240 / 230
        s = "a" + ref + c if v < 240 else "a" + c + ref
        h = nfd.normalize_str(s)
        if h != ud.normalize("NFD", s):
            assert h == nfd.normalize_str(s[:2]) + nfd.normalize_str(s[2:]), (hex(cp), h)   # it just did not reorder
            ccc0.append(cp)
    # 3) full decomposition as seen by HF
    dec = {}
    for cp in _chars():
        if HANGUL_S <= cp < HANGUL_S + HANGUL_N:
            continue
        c = chr(cp)
        d = nfd.normalize_str(c)
        if d != c:
            dec[cp] = [ord(x) for x in d]
    return extra_l, extra_n, set(ccc0), dec, nfc


def text_tensors(snapshot_dir):
    assert ud.unidata_version == "14.0.0", f"the duration needs Python 3.11 unicodedata (14.0.0), not {ud.unidata_version}"
    from tokenizers import Tokenizer
    from omnivoice.utils.duration import RuleDurationEstimator

    tj = json.load(open(os.path.join(snapshot_dir, "tokenizer.json"), encoding="utf-8"))
    tk = Tokenizer.from_file(os.path.join(snapshot_dir, "tokenizer.json"))
    assert tj["normalizer"] == {"type": "NFC"}, tj["normalizer"]
    pre = tj["pre_tokenizer"]["pretokenizers"]
    assert pre[0]["pattern"]["Regex"] == (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
                                          r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"), pre[0]
    assert pre[0]["behavior"] == "Isolated" and pre[1]["type"] == "ByteLevel" and not pre[1]["add_prefix_space"]
    m = tj["model"]
    assert m["type"] == "BPE" and not m["ignore_merges"] and not m["byte_fallback"] and m["dropout"] is None
    assert not m["continuing_subword_prefix"] and not m["end_of_word_suffix"]
    vocab = m["vocab"]

    out = []
    # ---- BPE -------------------------------------------------------------------------------------------------
    b2u = _bytes_to_unicode()
    out.append(("tok.byte_id", np.array([vocab[b2u[b]] for b in range(256)]), "i32"))
    mg = np.empty((len(m["merges"]), 3), np.int64)
    for i, p in enumerate(m["merges"]):
        a, b = p if isinstance(p, list) else p.split(" ")
        mg[i] = vocab[a], vocab[b], vocab[a + b]
    out.append(("tok.merges", mg, "i32"))
    added = tj["added_tokens"]
    for t in added:
        assert t["content"].startswith("<"), t        # src/text.c only looks for added tokens starting at '<'
        assert not t["normalized"] and not t["lstrip"] and not t["rstrip"] and not t["single_word"], t
        assert t["content"].isascii() and "\0" not in t["content"]
    out.append(("tok.added", np.frombuffer(b"".join(t["content"].encode() + b"\0" for t in added), np.uint8), "u8"))
    out.append(("tok.added_id", np.array([t["id"] for t in added]), "i32"))

    # ---- Unicode -----------------------------------------------------------------------------------------------
    cat = ["Cs"] * NCP
    for cp in _chars():
        cat[cp] = ud.category(chr(cp))
    extra_l, extra_n, ccc0, hf_dec, hf_nfc = _hf_overrides(tk, cat)
    prop = np.zeros(NCP, np.uint16)
    dcls = {"M": 1, "P": 2, "S": 2, "Z": 3, "N": 4}
    for cp in _chars():
        c, k = chr(cp), cat[cp]
        v = dcls.get(k[0], 0)
        if k[0] == "L":
            v |= 8
        if k[0] == "N":
            v |= 16
        if cp in (9, 10, 11, 12, 13, 0x85) or k in ("Zs", "Zl", "Zp"):
            v |= 32
        if c.isspace():
            v |= 64
        ccc = 0 if cp in ccc0 else ud.combining(c)
        v |= ccc << 8
        prop[cp] = v
    for cp in extra_l:
        prop[cp] |= 8
    for cp in extra_n:
        prop[cp] |= 16

    # primary compositions (Python), only those that HF's NFC also performs
    comp = {}
    for cp in _chars():
        d = ud.decomposition(chr(cp))
        if not d or d.startswith("<"):
            continue
        p = [int(x, 16) for x in d.split()]
        if len(p) != 2 or ud.normalize("NFC", chr(p[0]) + chr(p[1])) != chr(cp):
            continue
        if hf_nfc.normalize_str(chr(p[0]) + chr(p[1])) != chr(cp):
            continue
        comp[(p[0], p[1])] = cp
    maybe = set()
    for cp, d in hf_dec.items():
        maybe.add(cp)
    for (a, b) in comp:
        maybe.add(b)
    maybe.update(range(0x1161, 0x1176))     # Hangul V and T (algorithmic composition)
    maybe.update(range(0x11A8, 0x11C3))
    for cp in _chars():
        if (prop[cp] >> 8) or cp in maybe:
            prop[cp] |= 128

    blocks, idx = {}, np.zeros(NCP // 256, np.int32)
    for b in range(NCP // 256):
        key = prop[b * 256:(b + 1) * 256].tobytes()
        if key not in blocks:
            blocks[key] = len(blocks)
        idx[b] = blocks[key]
    tab = np.zeros((len(blocks), 256), np.uint16)
    for key, i in blocks.items():
        tab[i] = np.frombuffer(key, np.uint16)
    out.append(("tok.ucd_idx", idx, "i32"))
    out.append(("tok.ucd_prop", (tab & 255).astype(np.uint8), "u8"))
    out.append(("tok.ucd_ccc", (tab >> 8).astype(np.uint8), "u8"))

    assert max(len(d) for d in hf_dec.values()) <= 4      # the NFC scratch in src/text.c has 4 per code point
    dcp = sorted(hf_dec)
    off, seq = [0], []
    for cp in dcp:
        seq += hf_dec[cp]
        off.append(len(seq))
    out.append(("tok.dec_cp", np.array(dcp), "i32"))
    out.append(("tok.dec_off", np.array(off), "i32"))
    out.append(("tok.dec_seq", np.array(seq), "i32"))
    ck = sorted((a << 21 | b, c) for (a, b), c in comp.items())
    out.append(("tok.comp", np.array(ck, np.int64), "i64"))

    # (?i:...) of the regex: code points that casefold to one of the contraction letters; checked against HF
    letters = set("strevmld")
    fold = sorted((cp, ord(chr(cp).casefold())) for cp in _chars()
                  if len(chr(cp).casefold()) == 1 and chr(cp).casefold() in letters)
    pt = tk.pre_tokenizer
    for cp, l in fold:
        assert cat[cp][0] == "L"
        s = {"s": "'{}a", "t": "'{}a", "m": "'{}a", "d": "'{}a", "r": "'{}ea", "v": "'{}ea", "e": "'r{}a",
             "l": "'{}la"}[chr(l)].format(chr(cp))
        assert len(pt.pre_tokenize_str(s)) == 2, (hex(cp), pt.pre_tokenize_str(s))
    out.append(("tok.fold", np.array(fold), "i32"))

    # non-verbal tags of _tokenize_with_nonverbal_tags: r"\[(a|b|...)\]"
    import re
    import omnivoice.models.omnivoice as om
    pat = om._NONVERBAL_PATTERN.pattern
    mt = re.fullmatch(r"\\\[\(([-a-z|]+)\)\\\]", pat)
    assert mt, pat
    out.append(("tok.nonverbal", np.frombuffer(b"".join(n.encode() + b"\0" for n in mt.group(1).split("|")), np.uint8),
                "u8"))

    # ---- duration ------------------------------------------------------------------------------------------------
    est = RuleDurationEstimator()
    wk = list(est.weights)
    out.append(("dur.weights", np.array([est.weights[k] for k in wk], np.float64).view(np.int64), "i64"))
    out.append(("dur.special", np.array([wk.index(k) for k in
                                         ("latin", "space", "mark", "punctuation", "digit", "cjk", "default")]), "i32"))
    out.append(("dur.rng_end", np.array([e for e, _ in est.ranges]), "i32"))
    out.append(("dur.rng_w", np.array([wk.index(k) if k in est.weights else wk.index("default")
                                       for _, k in est.ranges]), "i32"))
    return out


def snapshot():
    return glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/*/"))[0]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-o", "--out", default="models/text.pvf")
    ap.add_argument("--snapshot", default=None)
    a = ap.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from pvf import Pvf
    w = Pvf()
    tot = 0
    for name, arr, dt in text_tensors(a.snapshot or snapshot()):
        w.add(name, arr, dt)
        nb = np.asarray(arr).astype(__import__("pvf").DT[dt][1]).nbytes
        tot += nb
        print(f"{name:14s} {dt:4s} {str(np.shape(arr)):18s} {nb / 1024:9.1f} KB")
    size = w.save(a.out)
    print(f"{a.out}: {size / 1024:.1f} KB ({tot / 1024:.1f} KB of data)")
