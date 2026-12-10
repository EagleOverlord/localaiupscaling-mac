"""AudioSR bandwidth-extension worker. Runs inside .venv-audiosr (Python 3.10), NOT the main venv.

Usage: audiosr_worker.py IN.wav OUT.wav --steps N --guidance G --model basic|speech

Design:
  * AudioSR only handles mono and works best on ~5 s segments, so we process the mid (L+R)
    channel in overlapping 5.12 s segments and crossfade them.
  * The model is generative: it can subtly change speech timbre. So we never use its output
    below the source's own bandwidth cutoff. We keep the ORIGINAL audio there and only add
    the model's content above the cutoff (high-pass), to every channel. This also preserves
    the original stereo image.

Protocol (stdout lines): STATUS <text> | PROGRESS <done> <total> | CUTOFF <hz>
"""
import argparse
import os
import sys
import tempfile

# keep model downloads inside the program folder (must be set before huggingface is imported)
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "huggingface")
# Some machines set HF_HUB_ENABLE_HF_TRANSFER=1 globally; that crashes downloads in any Python
# environment that lacks the optional hf_transfer package, so only keep it where it can work.
import importlib.util
if importlib.util.find_spec("hf_transfer") is None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import butter, sosfiltfilt

SR = 48000
WIN = int(5.12 * SR)
OVERLAP = int(0.64 * SR)
HOP = WIN - OVERLAP


def say(*a):
    print(*a, flush=True)


def estimate_cutoff(x, sr_in):
    """Highest frequency with meaningful energy in a mono 48 kHz signal."""
    n = 4096
    if len(x) < n * 4:
        return min(SR / 2, sr_in / 2)
    # sample up to ~400 frames spread over the file
    starts = np.linspace(0, len(x) - n, 400).astype(int)
    win = np.hanning(n)
    spec = np.mean([np.abs(np.fft.rfft(x[s:s + n] * win)) ** 2 for s in starts], axis=0)
    db = 10 * np.log10(spec + 1e-20)
    freqs = np.fft.rfftfreq(n, 1 / SR)
    k = 9  # smooth
    db = np.convolve(db, np.ones(k) / k, mode="same")
    ref = np.median(db[(freqs > 200) & (freqs < 3000)])
    above = np.where(db > ref - 60)[0]
    cutoff = freqs[above.max()] if len(above) else 4000.0
    cutoff = min(cutoff, sr_in / 2)
    return float(np.clip(cutoff, 3000, 23000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=3.5)
    ap.add_argument("--model", default="basic")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    data, sr_in = sf.read(a.inp, dtype="float32", always_2d=True)  # (n, ch)
    x = torch.from_numpy(data.T.copy())
    if sr_in != SR:
        x = torchaudio.functional.resample(x, sr_in, SR)
    x = x.numpy()  # (ch, n)
    mid = x.mean(axis=0)
    n = mid.shape[0]

    cutoff = estimate_cutoff(mid, sr_in)
    say(f"CUTOFF {cutoff:.0f}")
    if cutoff > 20000:
        say("STATUS Source already looks full-band; little to gain.")

    say("STATUS Loading AudioSR model (first run downloads ~6 GB)…")
    from audiosr import build_model, super_resolution
    model = build_model(model_name=a.model, device="auto")
    # The HiFi-GAN vocoder has a layer with >65536 output channels, which MPS can't run
    # (and PYTORCH_ENABLE_MPS_FALLBACK doesn't cover). Run just the vocoder on the CPU.
    if torch.backends.mps.is_available() and not torch.cuda.is_available():
        voc = model.first_stage_model.vocoder.to("cpu")
        voc_forward = voc.forward
        voc.forward = lambda mel: voc_forward(mel.to("cpu"))

    starts = list(range(0, max(n - OVERLAP, 1), HOP))
    total = len(starts)
    acc = np.zeros(n, dtype=np.float32)
    wsum = np.zeros(n, dtype=np.float32)
    with tempfile.TemporaryDirectory() as td:
        tmp = os.path.join(td, "seg.wav")
        for i, s in enumerate(starts):
            seg = mid[s:s + WIN]
            L = len(seg)
            rms = float(np.sqrt(np.mean(seg ** 2)))
            if rms < 1e-4:                      # silence: nothing to extend
                out = np.zeros(L, dtype=np.float32)
            else:
                sf.write(tmp, seg, SR, subtype="FLOAT")
                res = super_resolution(model, tmp, seed=a.seed, ddim_steps=a.steps,
                                       guidance_scale=a.guidance)
                out = np.asarray(res).reshape(-1)[:L].astype(np.float32)
                if len(out) < L:
                    out = np.pad(out, (0, L - len(out)))
                out *= rms / (float(np.sqrt(np.mean(out ** 2))) + 1e-9)  # undo normalisation
            w = np.ones(L, dtype=np.float32)
            f = min(OVERLAP, L)
            if s > 0:
                w[:f] = np.linspace(0, 1, f, dtype=np.float32)
            if s + WIN < n:
                w[-f:] = np.minimum(w[-f:], np.linspace(1, 0, f, dtype=np.float32))
            acc[s:s + L] += out * w
            wsum[s:s + L] += w
            say(f"PROGRESS {i + 1} {total}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

    sr_mid = acc / np.maximum(wsum, 1e-6)
    hp = butter(4, min(cutoff, 22500) / (SR / 2), btype="highpass", output="sos")
    extra = sosfiltfilt(hp, sr_mid).astype(np.float32)
    result = x + extra[None, :]
    peak = float(np.abs(result).max())
    if peak > 0.99:
        result *= 0.99 / peak
    sf.write(a.out, result.T, SR, subtype="PCM_24")
    say("STATUS Done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # surface a readable error to the parent
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
