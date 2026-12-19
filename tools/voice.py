"""Prepares a reference voice for the engine: WAV + transcript -> voices/<name>.pvf.

  uv run --project bench python -I tools/voice.py --wav ref.wav --text "exact transcript" -o voices/lucas.pvf

Runs OmniVoice.create_voice_clone_prompt itself (the same as estudio: silence removal, trim to a multiple of
960 samples, HiggsAudioV2 encoder = HuBERT + DAC + RVQ, punctuation at the end of the transcript), with only the
audio tokenizer loaded (without the 0.6 B backbone), in f32. The engine has no encoder: the voice is made once.

Tensors: voice.tokens (i32, 8 x R), voice.text (u8, UTF-8 already punctuated), voice.rms (f32, 1).
"""
import argparse, glob, os, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pvf import Pvf  # noqa: E402


def snapshot():
    return glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--k2-fsa--OmniVoice/snapshots/*/"))[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True)
    ap.add_argument("--text", required=True, help="exact transcript of the reference")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    from transformers import HiggsAudioV2TokenizerModel
    from omnivoice.models.omnivoice import OmniVoice
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    tok = HiggsAudioV2TokenizerModel.from_pretrained(snapshot() + "audio_tokenizer", dtype=torch.float32)
    tok = tok.to(a.device).eval()

    class Stub:  # only what create_voice_clone_prompt uses
        audio_tokenizer = tok
        sampling_rate = tok.config.sample_rate
        _asr_pipe = None

    with torch.inference_mode():
        p = OmniVoice.create_voice_clone_prompt(Stub(), ref_audio=a.wav, ref_text=a.text)
    codes = p.ref_audio_tokens.cpu().numpy().astype(np.int32)
    w = Pvf()
    w.add("voice.tokens", codes, "i32")
    w.add_bytes("voice.text", p.ref_text.encode("utf-8"))
    w.add("voice.rms", np.array([p.ref_rms], np.float32), "f32")
    w.save(a.out)
    print(f"{a.out}: {codes.shape[1]} frames ({codes.shape[1] / 25:.2f} s), rms {p.ref_rms:.4f}, text: {p.ref_text}")


if __name__ == "__main__":
    main()
