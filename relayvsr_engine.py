"""RelayVSR (large-small model collaboration, 4x real-world video super-resolution).

Linux + NVIDIA only. RelayVSR pins its own PyTorch 2.10 / diffusers versions, so it lives in its own
environment (./.venv-relayvsr, built with uv from the repository's lock file). The code is cloned
at a pinned commit into ./RelayVSR and the two checkpoints (~10 GB) go to ./models/RelayVSR.
Our own worker (relayvsr_worker.py) runs inside that environment.
"""
import json
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import gpus
import paths
from audio_engine import run_proc
from common import Cancelled, deinterlace_filter, find_tool, probe, video_encoder_args

HERE = Path(__file__).resolve().parent
REPO_URL = "https://github.com/kopperx/RelayVSR.git"
COMMIT = "df964c58ebe20279602b82b75944549096aa2225"
HF_REPO = "kopper/RelayVSR"
REPO_DIR = HERE / "RelayVSR"
VENV = HERE / ".venv-relayvsr"
PY = VENV / "bin" / "python"
MARK = VENV / ".relayvsr-ready"
MODEL_DIR = paths.MODELS_DIR / "RelayVSR"
WORKER = HERE / "relayvsr_worker.py"
WAN, FLASH = "wan.safetensors", "flash.safetensors"

TARGETS = (0, 2160, 1440, 1080, 720)       # output short side; 0 = the native 4x result
WINDOWS = (8, 16, 32)


def supported():
    """RelayVSR needs Linux and a real NVIDIA GPU."""
    return sys.platform == "linux" and gpus.real_cuda()


def is_setup():
    return PY.exists() and MARK.exists() and (REPO_DIR / "refvsr_inference").is_dir()


def models_ready():
    return (MODEL_DIR / WAN).is_file() and (MODEL_DIR / FLASH).is_file()


def _env():
    env = gpus.visible_env(dict(os.environ, PYTHONUNBUFFERED="1", PYTHONWARNINGS="ignore",
                                HF_HOME=str(paths.HF_HOME)))
    try:
        import certifi
        env.setdefault("SSL_CERT_FILE", certifi.where())
    except Exception:
        pass
    return env


def _uv():
    exe = shutil.which("uv")
    if exe:
        return exe
    local = Path(sys.executable).parent / "uv"
    return str(local) if local.exists() else None


# ------------------------------------------------------------------ one-time setup
def setup(log=print, cancel=None):
    cancel = cancel or threading.Event()
    if not supported():
        raise RuntimeError("RelayVSR needs Linux with an NVIDIA GPU.")

    def run(cmd, what, cwd=None, env=None):
        rc, tail = run_proc(cmd, cancel, None, env or _env(), cwd=cwd)
        if rc != 0:
            raise RuntimeError(f"{what} failed: " + " | ".join(tail[-3:]))

    git = shutil.which("git")
    if not git:
        raise RuntimeError("git is required to set up RelayVSR (sudo apt install git).")
    if not (REPO_DIR / "inference.py").exists():
        log("Downloading RelayVSR code (pinned version)…")
        REPO_DIR.mkdir(exist_ok=True)
        for args, what in ((["init", "-q"], "git init"),
                           (["remote", "add", "origin", REPO_URL], "git remote"),
                           (["fetch", "-q", "--depth", "1", "origin", COMMIT], "git fetch"),
                           (["checkout", "-q", "FETCH_HEAD"], "git checkout")):
            run([git, *args], what, cwd=REPO_DIR)
    uv = _uv()
    if not uv:
        log("Installing uv…")
        run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "uv"], "Installing uv")
        uv = _uv()
        if not uv:
            raise RuntimeError("Couldn't find uv after installing it.")
    log("Installing RelayVSR's environment (PyTorch 2.10 for CUDA 12.8, about 3 GB; a few minutes)…")
    env = _env()
    env["UV_PROJECT_ENVIRONMENT"] = str(VENV)
    run([uv, "sync", "--locked", "--extra", "cu128"], "Installing the environment", cwd=REPO_DIR, env=env)
    MARK.write_text(COMMIT)
    log("RelayVSR is installed.")


def download_models(log=print, cancel=None):
    cancel = cancel or threading.Event()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for fname, size in ((FLASH, "0.13 GB"), (WAN, "10 GB")):
        if (MODEL_DIR / fname).is_file():
            continue
        log(f"Downloading {fname} ({size})…")
        code = ("from huggingface_hub import hf_hub_download as d; "
                f"d({HF_REPO!r}, {fname!r}, local_dir={str(MODEL_DIR)!r})")
        rc, tail = run_proc([sys.executable, "-c", code], cancel, None, _env())
        if rc != 0 or not (MODEL_DIR / fname).is_file():
            raise RuntimeError(f"Downloading {fname} failed: " + " | ".join(tail[-3:]))


# ------------------------------------------------------------------ processing
def output_size(w, h, short):
    """(width, height) after the optional downscale from the native 4x result."""
    nw, nh = w * 4, h * 4
    if short and short < min(nw, nh):
        if nw >= nh:
            oh = short // 2 * 2
            return round(nw * oh / nh) // 2 * 2, oh
        ow = short // 2 * 2
        return ow, round(nh * ow / nw) // 2 * 2
    return nw // 2 * 2, nh // 2 * 2


def upscale_video(src, dst, window=16, target=1080, quality="high", deinterlace="auto",
                  progress=lambda frac, label: None, log=print, cancel=None):
    cancel = cancel or threading.Event()
    src, dst = Path(src), Path(dst)
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    ow, oh = output_size(w, h, target)
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames -> RelayVSR 4x = {w * 4}x{h * 4}"
        + (f", then scaled to {ow}x{oh}" if (ow, oh) != (w * 4 // 2 * 2, h * 4 // 2 * 2) else ""))
    if min(w, h) > 720:
        log("Note: RelayVSR always upscales 4x, so a source this large produces a huge, slow result. "
            "Real-ESRGAN or SeedVR2 are usually a better fit.")

    work = dst.parent / "_relayvsr_work"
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
        venc = video_encoder_args(quality, ow, oh)
        log(f"Video encoder: {venc[1]}")
        cmd = [str(PY), "-u", str(WORKER), str(feed), str(dst), "--repo", str(REPO_DIR),
               "--wan", str(MODEL_DIR / WAN), "--flash", str(MODEL_DIR / FLASH),
               "--audio-from", str(src), "--window-size", str(window), "--total", str(total),
               "--fps", info["fps_str"], "--enc", json.dumps(venc), "--out-short", str(target or 0),
               "--ffmpeg", find_tool("ffmpeg")]
        state = {"errors": [], "frac": 0.0}
        pat = re.compile(r"^PROGRESS (\d+) (\d+)")

        def on_line(line):
            m = pat.match(line)
            if m:
                d, t = int(m.group(1)), max(int(m.group(2)), 1)
                state["frac"] = min(d / t, 0.995)
                progress(state["frac"], f"Frame {d}/{t}")
            elif line.startswith("STATUS "):
                log(line[7:])
                progress(state["frac"], line[7:])
            elif line.startswith("ERROR "):
                state["errors"].append(line[6:])
            elif line.strip():
                log(line.strip()[:300])

        progress(0.0, "Starting RelayVSR…")
        rc, tail = run_proc(cmd, cancel, on_line, _env())
        if rc != 0 or not dst.exists():
            raise RuntimeError("RelayVSR failed: " + (state["errors"][-1] if state["errors"] else " | ".join(tail[-3:])))
        log(f"Done: {dst}")
    except Cancelled:
        dst.unlink(missing_ok=True)
        raise
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(work, ignore_errors=True)
