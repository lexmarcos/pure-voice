"""Compare two local CLI builds with the same inputs, GPU, tuning table and seeds.

From the repository root, save the old executable before rebuilding, then run
    uv run --project bench python -I bench/compare_engine.py build/purevoice-old
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ref_omnivoice import TEXTS  # noqa: E402


def run(engine, text, seed, output):
    request = {"text": text, "seed": seed, "out": str(output)}
    print(json.dumps(request, ensure_ascii=False), file=engine.stdin, flush=True)
    result = json.loads(engine.stdout.readline())
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["ms"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("--candidate", default="build/purevoice")
    parser.add_argument("--model", default="models/omnivoice-f16.pvf")
    parser.add_argument("--voice", default="voices/lucas.pvf")
    parser.add_argument("-n", type=int, default=7)
    args = parser.parse_args()
    if args.n < 1:
        parser.error("-n must be positive")

    with TemporaryDirectory() as tmp, ExitStack() as stack:
        engines = []
        for binary in (args.baseline, args.candidate):
            cmd = [binary, "-m", args.model, "-v", args.voice, "--jsonl", "--warmup", "520"]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8")
            engines.append(stack.enter_context(proc))
        outputs = [Path(tmp) / f"{j}.wav" for j in range(2)]
        for i, text in enumerate(TEXTS):
            samples = [[], []]
            for r in range(args.n + 1):
                # Discard the first pair and alternate which build goes first.
                for j in (r % 2, 1 - r % 2):
                    ms = run(engines[j], text, 1000 + i, outputs[j])
                    if r:
                        samples[j].append(ms)
                if outputs[0].read_bytes() != outputs[1].read_bytes():
                    raise RuntimeError(f"case{i}, run {r}: WAVs differ")
            before, after = map(median, samples)
            print(f"case{i}: {before:.1f} -> {after:.1f} ms ({after / before - 1:+.1%}), identical WAVs", flush=True)


if __name__ == "__main__":
    main()
