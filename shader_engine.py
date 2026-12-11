"""GLSL shader upscaling (Anime4K, FSRCNNX) through ffmpeg's libplacebo filter.

The shaders are mpv-style user shaders. libplacebo only takes one file, so each preset's chain is joined into
one file. Everything runs inside ffmpeg on the GPU through Vulkan (MoltenVK on a Mac), so frames never
touch Python. Needs an ffmpeg built with libplacebo and a working Vulkan driver; `status()` says whether this
machine has one.
"""
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import audio_engine
import gpus
import paths
from common import (Cancelled, deinterlace_filter, find_tool, probe, urlopen as _urlopen,
                    video_encoder_args)

HERE = Path(__file__).resolve().parent
SHADER_DIR = paths.MODELS_DIR / "shaders"
A4K_COMMIT = "7684e9586f8dcc738af08a1cdceb024cc184f426"       # pinned (MIT licensed shaders)
A4K = f"https://raw.githubusercontent.com/bloc97/Anime4K/{A4K_COMMIT}/glsl/"
FSRCNNX = "https://github.com/igv/FSRCNN-TensorFlow/releases/download/1.1/FSRCNNX_x2_16-0-4-1.glsl"
OUTSCALES = (2, 3, 4)
SCALERS = ("ewa_lanczos", "bicubic", "lanczos", "spline36")


def _a4k(restore, up, up2, denoise_up=None):
    chain = ["Restore/Anime4K_Clamp_Highlights"]
    chain += [denoise_up] if denoise_up else [restore, up]
    return chain + ["Upscale/Anime4K_AutoDownscalePre_x2", "Upscale/Anime4K_AutoDownscalePre_x4", up2]


# label -> (list of shader sources, description)
PRESETS = {
    "Anime4K A · High quality": (
        _a4k("Restore/Anime4K_Restore_CNN_VL", "Upscale/Anime4K_Upscale_CNN_x2_VL", "Upscale/Anime4K_Upscale_CNN_x2_M"),
        "Anime. Cleans up blur and compression, then upscales. The best general anime choice."),
    "Anime4K A · Fast": (
        _a4k("Restore/Anime4K_Restore_CNN_M", "Upscale/Anime4K_Upscale_CNN_x2_M", "Upscale/Anime4K_Upscale_CNN_x2_S"),
        "Anime, lighter and much faster than High quality."),
    "Anime4K B · High quality (softer)": (
        _a4k("Restore/Anime4K_Restore_CNN_Soft_VL", "Upscale/Anime4K_Upscale_CNN_x2_VL", "Upscale/Anime4K_Upscale_CNN_x2_M"),
        "Anime with ringing or aliasing; restores more gently."),
    "Anime4K C · High quality (denoise)": (
        _a4k(None, None, "Upscale/Anime4K_Upscale_CNN_x2_M", denoise_up="Upscale+Denoise/Anime4K_Upscale_Denoise_CNN_x2_VL"),
        "Clean, high-bitrate anime that only needs sharpening and a little denoise."),
    "Anime4K C · Fast": (
        _a4k(None, None, "Upscale/Anime4K_Upscale_CNN_x2_S", denoise_up="Upscale+Denoise/Anime4K_Upscale_Denoise_CNN_x2_M"),
        "Like C, much faster."),
    "FSRCNNX x2 (live action)": (
        [FSRCNNX],
        "Neural 2× for real-life footage. For 3× or 4× the rest of the scaling is done by the scaler below."),
}


# ------------------------------------------------------------------ is it available here?
_cache = {}                                     # ffmpeg path -> (checked_at, ok, reason)


def _candidates():
    seen = []
    for p in (os.environ.get("ENHANCER_PLACEBO_FFMPEG"), HERE / "bin" / "ffmpeg-placebo",
              "/opt/homebrew/opt/ffmpeg-full/bin/ffmpeg", "/usr/local/opt/ffmpeg-full/bin/ffmpeg"):
        if p and Path(p).exists():
            seen.append(str(p))
    try:
        seen.append(find_tool("ffmpeg"))
    except RuntimeError:
        pass
    return list(dict.fromkeys(seen))


def _probe(ffmpeg):
    now = time.time()
    hit = _cache.get(ffmpeg)
    if hit and (hit[1] or now - hit[0] < 60):      # re-test a failure after a minute (so installing ffmpeg-full works)
        return hit[1], hit[2]
    try:
        r = subprocess.run(
            [ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.2:r=5",
             "-vf", "libplacebo=w=128:h=128:format=yuv420p", "-frames:v", "1", "-f", "null", "-"],
            capture_output=True, text=True, timeout=60)
        err = (r.stderr or "").strip()
        if r.returncode == 0:
            res = (True, "")
        elif "No such filter" in err or "libplacebo" in err and "not" in err.lower() and "filter" in err.lower():
            res = (False, "this ffmpeg was built without libplacebo")
        else:
            res = (False, "Vulkan isn't working: " + (err.splitlines()[-1] if err else f"exit code {r.returncode}"))
    except (OSError, subprocess.TimeoutExpired) as e:
        res = (False, f"could not run ffmpeg: {e}")
    _cache[ffmpeg] = (now, *res)
    return res


def status():
    """-> {"supported": bool, "ffmpeg": path|None, "reason": str}."""
    reasons = []
    for f in _candidates():
        ok, why = _probe(f)
        if ok:
            return {"supported": True, "ffmpeg": f, "reason": ""}
        reasons.append(why)
    hint = ("brew install ffmpeg-full molten-vk" if paths.IS_MAC else
            "use an ffmpeg with libplacebo (the Ubuntu apt build has it) and a working Vulkan driver")
    return {"supported": False, "ffmpeg": None,
            "reason": f"Needs an ffmpeg with libplacebo and Vulkan ({reasons[0] if reasons else 'ffmpeg not found'}). {hint}."}


def supported():
    return status()["supported"]


def install(log=print, cancel=None):
    """Install an ffmpeg that has libplacebo, if this machine lets us: Homebrew on a Mac (no admin password
    needed), apt when the server runs as root on Linux. Otherwise explain the command to run."""
    import shutil
    cancel = cancel or threading.Event()
    if status()["supported"]:
        return
    if paths.IS_MAC:
        brew = shutil.which("brew") or next((p for p in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew")
                                             if os.path.exists(p)), None)
        if not brew:
            raise RuntimeError("Homebrew isn't installed. Install it from https://brew.sh, then try again.")
        cmd = [brew, "install", "ffmpeg-full", "molten-vk"]       # molten-vk = Vulkan on top of Metal
    else:
        apt = shutil.which("apt-get")
        if not apt:
            raise RuntimeError("Install an ffmpeg with libplacebo and Vulkan support (and set "
                               "ENHANCER_PLACEBO_FFMPEG to its path if it isn't the default ffmpeg).")
        if os.geteuid() != 0:
            raise RuntimeError("Installing needs administrator rights. Run this in a terminal on the server: "
                               "sudo apt-get install -y ffmpeg libvulkan1")
        cmd = [apt, "install", "-y", "ffmpeg", "libvulkan1"]
    log("Running: " + " ".join(cmd) + " (this can take several minutes)")
    env = dict(os.environ, NONINTERACTIVE="1", HOMEBREW_NO_AUTO_UPDATE="1", DEBIAN_FRONTEND="noninteractive")
    rc, tail = audio_engine.run_proc(cmd, cancel, on_line=lambda l: l and log(l), env=env)
    _cache.clear()
    if rc != 0:
        raise RuntimeError("The install failed: " + " | ".join(tail[-3:]))
    st = status()
    if not st["supported"]:
        raise RuntimeError("Installed, but it still isn't usable: " + st["reason"])


# ------------------------------------------------------------------ shader files
def _fetch(url, dest, log):
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    log(f"Downloading shader {dest.name}…")
    tmp = dest.with_suffix(".part")
    with _urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        f.write(r.read())
    tmp.rename(dest)


def _source_path(src):
    return SHADER_DIR / ("fsrcnnx_x2.glsl" if src == FSRCNNX else "anime4k_" + src.split("/")[-1] + ".glsl")


def shader_files_ready(label):
    return all(_source_path(s).exists() for s in PRESETS[label][0])


def build_shader(label, log=print):
    """Download the preset's shaders (once) and join them into one file; returns its file name."""
    parts = []
    for src in PRESETS[label][0]:
        dest = _source_path(src)
        _fetch(src if src.startswith("http") else A4K + src + ".glsl", dest, log)
        parts.append(dest.read_text())
    name = "preset_" + re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_") + ".glsl"
    out = SHADER_DIR / name
    out.write_text("\n".join(parts))
    return name


# ------------------------------------------------------------------ processing
def output_size(w, h, scale):
    return int(w * scale) // 2 * 2, int(h * scale) // 2 * 2


def upscale_video(src, dst, preset, outscale=2, scaler="ewa_lanczos", quality="high", deinterlace="auto",
                  progress=lambda done, total: None, log=print, cancel=None):
    cancel = cancel or threading.Event()
    src, dst = Path(src), Path(dst)
    st = status()
    if not st["supported"]:
        raise RuntimeError(st["reason"])
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    ow, oh = output_size(w, h, outscale)
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames -> {ow}x{oh}  ({preset})")
    shader = build_shader(preset, log)
    venc = video_encoder_args(quality, ow, oh)
    log(f"Video encoder: {venc[1]}" + ("  (CPU: expect low GPU use)" if venc[1].startswith("libx") else ""))
    vf = []
    deint = deinterlace_filter(src, deinterlace, info, log)
    if deint:
        vf.append(deint)
    vf.append(f"libplacebo=w={ow}:h={oh}:upscaler={scaler}:downscaler={scaler}"
              f":custom_shader_path={shader}:format=yuv420p")
    cmd = [st["ffmpeg"], "-v", "error", "-nostats", "-y", "-progress", "pipe:1"]
    if gpus.count() > 1:                                   # run on the chosen GPU
        cmd += ["-init_hw_device", f"vulkan=vk:{gpus.current()}", "-filter_hw_device", "vk"]
    cmd += ["-i", str(src), "-vf", ",".join(vf), "-map", "0:v:0", "-map", "0:a?", *venc, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)]
    pat = re.compile(r"frame=(\d+)")

    def on_line(line):
        m = pat.match(line)
        if m:
            progress(min(int(m.group(1)), total) if total else int(m.group(1)), total)
        elif line and "=" not in line:
            log(line)

    try:
        rc, tail = audio_engine.run_proc(cmd, cancel, on_line=on_line, cwd=str(SHADER_DIR))
    except Cancelled:
        dst.unlink(missing_ok=True)
        raise
    if rc != 0:
        dst.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg failed: " + " | ".join(tail[-3:]))
    log(f"Done: {dst}")
