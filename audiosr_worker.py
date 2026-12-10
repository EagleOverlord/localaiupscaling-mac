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


def auto_batch():
    """How many 5 s segments to diffuse at once. Bigger batches use the GPU better but need
    more memory; ENHANCER_AUDIOSR_BATCH overrides."""
    env = os.environ.get("ENHANCER_AUDIOSR_BATCH")
    if env and env.isdigit() and int(env) > 0:
        return int(env)
    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0] / 2**30
        return int(max(1, min(8, free // 3)))
    return 4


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
    ap.add_argument("--batch", type=int, default=0, help="segments per diffusion call (0 = automatic)")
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

    # --- speed: several segments per diffusion call, and two threads so one batch's
    # CPU-side work (the vocoder, on a Mac) overlaps the next batch's GPU work. A lock keeps
    # the GPU stages one-at-a-time; only the vocoder/post-processing run concurrently.
    import queue
    import threading
    from audiosr.pipeline import make_batch_for_super_resolution, seed_everything

    if torch.cuda.is_available():
        # TF32 matmuls/convs: much faster on RTX 30/40-series with negligible quality impact.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    fp16 = torch.cuda.is_available() and os.environ.get("ENHANCER_AUDIOSR_FP16") == "1"   # opt-in
    B = a.batch or auto_batch()
    say(f"STATUS Processing {total} segments, {B} at a time.")
    gpu_lock = threading.RLock()
    for name in ("get_input", "sample_log", "decode_first_stage"):
        def locked(f):
            def w(*args, **kw):
                with gpu_lock:
                    return f(*args, **kw)
            return w
        setattr(model, name, locked(getattr(model, name)))
    seed_everything(int(a.seed))

    jobs = queue.Queue()
    for i in range(0, total, B):
        jobs.put(list(range(i, min(i + B, total))))
    results = queue.Queue()

    def work(td, wid):
        while True:
            try:
                idxs = jobs.get_nowait()
            except queue.Empty:
                return
            try:
                batches, keep, meta = [], [], {}
                for i in idxs:
                    s0 = starts[i]
                    seg = mid[s0:s0 + WIN]
                    L = len(seg)
                    rms = float(np.sqrt(np.mean(seg ** 2)))
                    meta[i] = (L, rms)
                    if rms < 1e-4:                      # silence: nothing to extend
                        continue
                    padded = np.zeros(WIN, dtype=np.float32)   # same length for all => batchable
                    padded[:L] = seg
                    path = os.path.join(td, f"seg{i}.wav")
                    sf.write(path, padded, SR, subtype="FLOAT")
                    batches.append(make_batch_for_super_resolution(path)[0])
                    keep.append(i)
                outs = {}
                if keep:
                    batch = {k: (torch.cat([d[k] for d in batches], 0) if isinstance(batches[0][k], torch.Tensor)
                                 else batches[0][k]) for k in batches[0]}
                    import contextlib
                    amp = torch.autocast("cuda", dtype=torch.float16) if fp16 else contextlib.nullcontext()
                    with torch.no_grad(), amp:
                        res = model.generate_batch(batch, unconditional_guidance_scale=a.guidance,
                                                   ddim_steps=a.steps, duration=WIN / SR)
                    for j, i in enumerate(keep):
                        L, rms = meta[i]
                        out = np.asarray(res[j]).reshape(-1)[:L].astype(np.float32)
                        if len(out) < L:
                            out = np.pad(out, (0, L - len(out)))
                        out *= rms / (float(np.sqrt(np.mean(out ** 2))) + 1e-9)  # undo normalisation
                        outs[i] = out
                for i in idxs:
                    outs.setdefault(i, np.zeros(meta[i][0], dtype=np.float32))
                results.put((outs, None))
            except Exception as e:
                results.put((None, e))
                return

    with tempfile.TemporaryDirectory() as td:
        threads = [threading.Thread(target=work, args=(td, w), daemon=True) for w in range(2)]
        for t in threads:
            t.start()
        done = 0
        while done < total:
            outs, err = results.get()
            if err is not None:
                raise err
            for i, out in outs.items():
                s0, L = starts[i], len(out)
                w = np.ones(L, dtype=np.float32)
                f = min(OVERLAP, L)
                if s0 > 0:
                    w[:f] = np.linspace(0, 1, f, dtype=np.float32)
                if s0 + WIN < n:
                    w[-f:] = np.minimum(w[-f:], np.linspace(1, 0, f, dtype=np.float32))
                acc[s0:s0 + L] += out * w
                wsum[s0:s0 + L] += w
                done += 1
                say(f"PROGRESS {done} {total}")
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
