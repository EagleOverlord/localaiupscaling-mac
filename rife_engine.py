"""Practical-RIFE frame interpolation engine (Apple Silicon / MPS friendly).

Handles: one-time setup (clone repo + download weights + patch for MPS),
model loading, and the ffmpeg-piped interpolation loop.
"""
import io
import os
import re
import subprocess
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from common import urlopen as _urlopen  # noqa: E402
from common import AsyncWriter, deinterlace_filter, prefetch  # noqa: E402
from common import (Cancelled, find_tool, probe, open_reader, open_writer,  # noqa: E402,F401
                    video_encoder_args, write_frame)

HERE = Path(__file__).resolve().parent
RIFE_DIR = HERE / "Practical-RIFE"
TRAIN_LOG = RIFE_DIR / "train_log"
REPO_URL = "https://github.com/hzwer/Practical-RIFE.git"
WEIGHTS_URL = "https://huggingface.co/hzwer/RIFE/resolve/main/RIFEv4.26_0921.zip"
WEIGHTS_SUBDIR = "RIFEv4.26_0921"

DEVICE_LINE = (
    'device = torch.device("mps" if torch.backends.mps.is_available() '
    'else "cuda" if torch.cuda.is_available() else "cpu")'
)


# --------------------------------------------------------------------- setup
def is_setup():
    return (TRAIN_LOG / "flownet.pkl").exists() and (RIFE_DIR / "model" / "warplayer.py").exists()


def setup(log=print):
    """Clone Practical-RIFE, download v4.26 weights, patch device selection for MPS."""
    if not (RIFE_DIR / "model" / "warplayer.py").exists():
        log("Cloning Practical-RIFE...")
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(RIFE_DIR)], check=True)
    if not (TRAIN_LOG / "flownet.pkl").exists():
        log("Downloading RIFE v4.26 weights (~25 MB)...")
        with _urlopen(WEIGHTS_URL) as r:
            data = r.read()
        TRAIN_LOG.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if name.startswith(WEIGHTS_SUBDIR + "/") and not name.endswith("/") \
                        and "__pycache__" not in name and ".DS_Store" not in name:
                    (TRAIN_LOG / Path(name).name).write_bytes(z.read(name))
        (TRAIN_LOG / "__init__.py").touch()
    # The shipped files only pick cuda/cpu; make them pick MPS too.
    for f in list(TRAIN_LOG.glob("*.py")):
        txt = f.read_text()
        new = re.sub(r'^device = torch\.device\(.*\)\s*$', DEVICE_LINE, txt, flags=re.M)
        if new != txt:
            f.write_text(new)
    log("Setup complete.")


# --------------------------------------------------------------------- model
_models = {}                       # one model per GPU slot


def get_device():
    import gpus
    return gpus.torch_device()


def load_model():
    import torch
    torch.set_grad_enabled(False)      # per-thread setting; each job runs in its own thread
    import gpus
    key = gpus.current()
    if key in _models:
        return _models[key]
    if not is_setup():
        raise RuntimeError("Practical-RIFE is not set up yet.")
    import torch
    sys.path.insert(0, str(RIFE_DIR))
    try:
        from train_log.RIFE_HDv3 import Model
    finally:
        sys.path.remove(str(RIFE_DIR))
    torch.set_grad_enabled(False)
    m = Model()
    m.load_model(str(TRAIN_LOG), -1)
    m.eval()
    m.device()
    _models[key] = m
    return m


# --------------------------------------------------------------------- video
def interpolate_video(src, dst, multiplier=2, scale=1.0, quality="high",
                      scene_detect=True, progress=lambda done, total: None,
                      log=print, cancel=None, deinterlace="auto"):
    """Interpolate `src` to `dst` at `multiplier`x frame rate. Audio is preserved."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
    cancel = cancel or threading.Event()
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    out_fps = fps * multiplier
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames -> {out_fps:.3f} fps")

    model = load_model()
    device = get_device()
    log(f"Using device: {device}")

    tmp = max(128, int(128 / scale))
    ph, pw = ((h - 1) // tmp + 1) * tmp, ((w - 1) // tmp + 1) * tmp
    padding = (0, pw - w, 0, ph - h)

    def to_tensor(frame):
        t = torch.from_numpy(frame).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        return F.pad(t, padding)

    def to_frame(t):
        t = (t[0, :, :h, :w].clamp(0, 1) * 255.0).round().byte()
        return t.permute(1, 2, 0).contiguous().cpu().numpy()

    venc = video_encoder_args(quality, w, h)
    log(f"Video encoder: {venc[1]}" + ("  (CPU: expect low GPU use)" if venc[1].startswith("libx") else ""))
    reader, read_frame = open_reader(src, w, h, deinterlace_filter(src, deinterlace, info, log))
    read_frame = prefetch(read_frame)
    writer = open_writer(src, dst, w, h, out_fps, quality, venc)
    aw = AsyncWriter(writer, depth=12)

    def write(frame):
        aw.write(frame.tobytes())

    ok = False
    try:
        prev = read_frame()
        if prev is None:
            raise RuntimeError("Could not read any frames from the input video.")
        prev_t = to_tensor(prev)
        done = 1
        while True:
            if cancel.is_set():
                raise Cancelled()
            cur = read_frame()
            write(prev)
            if cur is None:
                break
            cur_t = to_tensor(cur)
            # Scene cut: interpolating across it makes ghosting, so just hold the frame.
            cut = scene_detect and float(np.abs(
                prev[::8, ::8].astype(np.int16) - cur[::8, ::8].astype(np.int16)).mean()) > 40
            for i in range(1, multiplier):
                if cut:
                    write(prev)
                else:
                    mid = model.inference(prev_t, cur_t, i / multiplier, scale)
                    write(to_frame(mid))
            prev, prev_t = cur, cur_t
            done += 1
            progress(done, total)
        aw.close()                      # flush queued frames; raises if the encoder failed
        ok = True
    finally:
        read_frame.stop()
        if not ok:
            reader.kill()
            writer.kill()
            try:
                aw.close()
            except Exception:
                pass
        writer.wait()
        reader.wait()
        if not ok and Path(dst).exists():
            Path(dst).unlink(missing_ok=True)
    if writer.returncode != 0:
        raise RuntimeError("ffmpeg failed while writing the output video: " + " | ".join(writer.err_tail))
    log(f"Done: {dst}")
