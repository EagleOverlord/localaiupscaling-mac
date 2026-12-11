"""SeedVR2 (ByteDance) one-step diffusion video restoration, via the numz standalone CLI.

The CLI lives in ./SeedVR2 (cloned at a pinned commit) and runs in its own virtualenv
(./.venv-seedvr2) that borrows this app's PyTorch through a .pth file, so nothing is downloaded
twice. Models go in ./models/SEEDVR2. The CLI writes a video-only file; we then mux the original
audio back in.
"""
import os
import re
import shutil
import sys
import sysconfig
import threading
from pathlib import Path

import gpus
import paths
from audio_engine import run_proc
from common import Cancelled, deinterlace_filter, find_tool, probe

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler.git"
COMMIT = "f7362118d67db1045f4374428a0f5c814c7d0b7a"       # pinned: the wrapper is in maintenance mode
REPO_DIR = HERE / "SeedVR2"
VENV = HERE / ".venv-seedvr2"
PY = VENV / "bin" / "python"
MARK = VENV / ".seedvr2-ready"
MODEL_DIR = paths.MODELS_DIR / "SEEDVR2"
VAE_FILE = "ema_vae_fp16.safetensors"

# label -> (file, download size in GB)
MODELS = {
    "3B · FP8 (recommended)": ("seedvr2_ema_3b_fp8_e4m3fn.safetensors", 3.4),
    "3B · FP16 (best 3B quality)": ("seedvr2_ema_3b_fp16.safetensors", 6.8),
    "3B · GGUF Q8": ("seedvr2_ema_3b-Q8_0.gguf", 3.7),
    "3B · GGUF Q4 (least memory)": ("seedvr2_ema_3b-Q4_K_M.gguf", 2.0),
    "7B · FP8 (higher quality, needs more memory)": ("seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors", 8.5),
    "7B · FP16 (best quality, 24 GB+)": ("seedvr2_ema_7b_fp16.safetensors", 16.5),
    "7B sharp · FP8 (crisper, more aggressive)": ("seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors", 8.5),
    "7B · GGUF Q4": ("seedvr2_ema_7b-Q4_K_M.gguf", 4.8),
}
RESOLUTIONS = (720, 1080, 1440, 2160)
BATCHES = (5, 9, 17, 33)
COLORS = ("lab", "wavelet", "wavelet_adaptive", "hsv", "adain", "none")


def is_setup():
    return PY.exists() and (REPO_DIR / "inference_cli.py").exists() and MARK.exists()


def model_ready(label):
    f = MODELS[label][0]
    return (MODEL_DIR / f).exists() and (MODEL_DIR / VAE_FILE).exists()


def memory_gb():
    """GPU memory (CUDA) or total unified memory (Apple Silicon); used to pick safe defaults."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:
        pass
    try:
        import psutil
        return psutil.virtual_memory().total / 2**30
    except Exception:
        return 16.0


def default_batch():
    gb = memory_gb()
    return 17 if gb >= 24 else 9 if gb >= 12 else 5


def default_model():
    gb = memory_gb()
    return list(MODELS)[0] if gb >= 8 else list(MODELS)[3]


def _env():
    env = gpus.visible_env(dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore"))
    try:                                    # model downloads use urllib; make sure it has CA certificates
        import certifi
        env.setdefault("SSL_CERT_FILE", certifi.where())
    except Exception:
        pass
    return env


# ------------------------------------------------------------------ one-time setup
def setup(log=print, cancel=None):
    cancel = cancel or threading.Event()

    def run(cmd, what, cwd=None):
        rc, tail = run_proc(cmd, cancel, None, _env(), cwd=cwd)
        if rc != 0:
            raise RuntimeError(f"{what} failed: " + " | ".join(tail[-3:]))

    git = shutil.which("git")
    if not git:
        raise RuntimeError("git is required to set up SeedVR2 (sudo apt install git / brew install git).")
    if not (REPO_DIR / "inference_cli.py").exists():
        log("Downloading SeedVR2 code (pinned version)…")
        REPO_DIR.mkdir(exist_ok=True)
        for args, what in ((["init", "-q"], "git init"),
                           (["remote", "add", "origin", REPO_URL], "git remote"),
                           (["fetch", "-q", "--depth", "1", "origin", COMMIT], "git fetch"),
                           (["checkout", "-q", "FETCH_HEAD"], "git checkout")):
            run([git, *args], what, cwd=REPO_DIR)
    if not PY.exists():
        log("Creating SeedVR2's Python environment…")
        run([sys.executable, "-m", "venv", str(VENV)], "Creating the environment")
        # Borrow this app's PyTorch (and friends) instead of downloading a second copy.
        site = next((VENV / "lib").glob("python*/site-packages"))
        (site / "enhancer_main.pth").write_text(sysconfig.get_paths()["purelib"] + "\n")
    log("Installing SeedVR2's dependencies (a few minutes)…")
    run([str(PY), "-m", "pip", "install", "-q", "--disable-pip-version-check",
         "-r", str(REPO_DIR / "requirements.txt")], "Installing dependencies")
    MARK.write_text(COMMIT)
    log("SeedVR2 is installed.")


# ------------------------------------------------------------------ processing
_PHASES = (("Encoding batch", 0.10), ("Upscaling batch", 0.70), ("Decoding batch", 0.12),
           ("Post-processing batch", 0.08))


def upscale_video(src, dst, model_label, resolution=1080, batch=None, color="lab", tiled=False,
                  tenbit=False, deinterlace="auto", progress=lambda frac, label: None,
                  log=print, cancel=None):
    cancel = cancel or threading.Event()
    src, dst = Path(src), Path(dst)
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    short = min(w, h)
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames -> short side {resolution} px")
    fname = MODELS[model_label][0]
    batch = batch or default_batch()

    work = dst.parent / "_seedvr2_work"
    work.mkdir(exist_ok=True)
    try:
        feed = src
        vf = deinterlace_filter(src, deinterlace, info, log)
        if vf:
            progress(0.0, "De-interlacing…")
            feed = work / "deinterlaced.mp4"
            rc, tail = run_proc([find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(src), "-vf", vf,
                                 "-an", "-c:v", "libx264", "-crf", "12", "-preset", "veryfast",
                                 "-pix_fmt", "yuv420p", str(feed)], cancel)
            if rc != 0:
                raise RuntimeError("De-interlacing failed: " + " | ".join(tail[-3:]))

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        raw = work / "video_only.mp4"
        chunk = batch * 10
        cmd = [str(PY), "-u", str(REPO_DIR / "inference_cli.py"), str(feed), "--output", str(raw),
               "--output_format", "mp4", "--video_backend", "ffmpeg",
               "--model_dir", str(MODEL_DIR), "--dit_model", fname,
               "--resolution", str(resolution), "--batch_size", str(batch), "--uniform_batch_size",
               "--chunk_size", str(chunk), "--temporal_overlap", "3",
               "--color_correction", color]
        if gpus.real_cuda() and len(gpus.indices()) > 1:
            # CUDA_VISIBLE_DEVICES already limits us to this job's GPUs, numbered 0..n-1.
            cmd += ["--cuda_device", ",".join(str(i) for i in range(len(gpus.indices())))]
            log(f"Using {len(gpus.indices())} GPUs (the video is split between them).")
        if tenbit:
            cmd.append("--10bit")
        if tiled:
            cmd += ["--vae_encode_tiled", "--vae_decode_tiled"]
        n_chunks = max(1, -(-total // chunk))
        state = {"chunk": 1, "errors": []}
        pat = re.compile(r"(Encoding|Upscaling|Decoding|Post-processing) batch (\d+)/(\d+)")
        chunk_pat = re.compile(r"[Cc]hunk\s+(\d+)\s*/\s*(\d+)")
        seen_phase = {"p": -1}

        def on_line(line):
            m = chunk_pat.search(line)
            if m:
                state["chunk"] = int(m.group(1))
            m = pat.search(line)
            if m:
                name, i, n = m.group(1), int(m.group(2)), int(m.group(3))
                k = next(j for j, (p, _) in enumerate(_PHASES) if p.startswith(name))
                done_w = sum(wt for _, wt in _PHASES[:k])
                inner = (done_w + _PHASES[k][1] * i / max(n, 1))
                frac = ((state["chunk"] - 1) + inner) / n_chunks
                progress(min(frac, 0.97), f"Chunk {state['chunk']}/{n_chunks} · {name.lower()} {i}/{n}")
            elif line.strip():
                low = line.lower()
                if "error" in low or "traceback" in low:
                    state["errors"].append(line.strip())
                log(line.strip()[:300])

        progress(0.0, "Starting SeedVR2…")
        rc, tail = run_proc(cmd, cancel, on_line, _env())
        if rc != 0 or not raw.exists():
            raise RuntimeError("SeedVR2 failed: " + (state["errors"][-1] if state["errors"] else " | ".join(tail[-3:])))

        progress(0.98, "Adding audio…")
        rc, tail = run_proc([find_tool("ffmpeg"), "-v", "error", "-y", "-i", str(raw), "-i", str(src),
                             "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", *(["-tag:v", "hvc1"] if tenbit else []),
                             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)], cancel)
        if rc != 0:
            raise RuntimeError("Adding the audio failed: " + " | ".join(tail[-3:]))
        log(f"Done: {dst}")
    except Cancelled:
        dst.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
