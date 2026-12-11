"""Shared helpers: ffmpeg/ffprobe discovery, probing, and raw-frame piping."""
import json
import os
import sys
import shutil
import subprocess
import threading

import numpy as np


class Cancelled(Exception):
    pass


def find_tool(name):
    for p in (shutil.which(name), f"/opt/homebrew/bin/{name}", f"/usr/local/bin/{name}"):
        if p and os.path.exists(p):
            return p
    raise RuntimeError(f"{name} not found. Install it with: "
                       + ("brew install ffmpeg" if sys.platform == "darwin" else "sudo apt install ffmpeg"))


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def probe(path):
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,r_frame_rate,avg_frame_rate,nb_frames,duration:format=duration",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    data = json.loads(out)
    s = data["streams"][0]
    num, den = s["r_frame_rate"].split("/")
    fps = float(num) / float(den)
    frames = int(_num(s.get("nb_frames")))
    if frames <= 0:     # MKV etc. often lack a frame count and a stream duration
        dur = _num(s.get("duration")) or _num(data.get("format", {}).get("duration"))
        frames = int(dur * fps)
    if frames <= 0:     # last resort: count packets (reads the container, no decoding)
        r = subprocess.run(
            [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0", "-count_packets",
             "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True)
        frames = int(_num(r.stdout.strip().rstrip(",")))
    return {"width": int(s["width"]), "height": int(s["height"]), "fps": fps,
            "fps_str": s["r_frame_rate"], "frames": frames,
            "duration": frames / fps if fps else 0}


_enc_cache = {}
H264_HW_MAX_PIXELS = 4096 * 2304        # Apple's H.264 hardware encoder fails above ~4K


def encoder_works(args, w, h):
    """Test-encode one blank frame at the real output size, so failures show up before any
    expensive work (e.g. Apple's H.264 encoder can't do 8K, and may be missing when headless)."""
    key = (tuple(args), w, h)
    if key not in _enc_cache:
        r = subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", f"color=c=black:s={w}x{h}:r=1:d=1",
             *args, "-pix_fmt", "yuv420p", "-frames:v", "1", "-f", "null", "-"], capture_output=True)
        _enc_cache[key] = r.returncode == 0
    return _enc_cache[key]


def _hw_h264(quality, mac):
    if mac:
        return ["-c:v", "h264_videotoolbox"] + (["-b:v", "8M"] if quality == "fast" else ["-q:v", "75"])
    return ["-c:v", "h264_nvenc", "-preset", "p3" if quality == "fast" else "p5",
            "-rc", "vbr", "-cq", "26" if quality == "fast" else "21", "-b:v", "0"]


def _hw_hevc(quality, mac):
    if mac:
        return ["-c:v", "hevc_videotoolbox", "-tag:v", "hvc1"] + (["-b:v", "40M"] if quality == "fast" else ["-q:v", "75"])
    return ["-c:v", "hevc_nvenc", "-tag:v", "hvc1", "-preset", "p3" if quality == "fast" else "p5",
            "-rc", "vbr", "-cq", "28" if quality == "fast" else "23", "-b:v", "0"]


def video_encoder_args(quality, w=1920, h=1080):
    """Best encoder that really works for this output size, in preference order."""
    x264 = ["-c:v", "libx264", "-crf", "14" if quality == "max" else ("20" if quality == "fast" else "17"),
            "-preset", "slow" if quality == "max" else "medium"]
    mac = sys.platform == "darwin"
    if quality == "max":
        cands = [x264]
    elif w * h > H264_HW_MAX_PIXELS:       # 8K etc.: use hardware HEVC instead of H.264
        cands = [_hw_hevc(quality, mac), x264]
    else:
        cands = [_hw_h264(quality, mac), x264]
    for c in cands:
        if encoder_works(c, w, h):
            return c
    raise RuntimeError(f"No video encoder on this machine can write {w}x{h} output. "
                       "Choose a smaller output scale.")


DEINTERLACE_MODES = ("auto", "always", "never")
_DEINT_FILTER = "bwdif=mode=send_frame:parity=auto:deint=all"


def detect_interlaced(src, duration=None):
    """Sample ~400 frames with ffmpeg's idet filter. True if most are interlaced."""
    import re
    cmd = [find_tool("ffmpeg"), "-hide_banner", "-nostats"]
    if duration and duration > 120:
        cmd += ["-ss", "30"]          # skip intros/titles, which are often progressive
    cmd += ["-i", str(src), "-an", "-sn", "-frames:v", "400", "-vf", "idet", "-f", "null", "-"]
    try:
        err = subprocess.run(cmd, capture_output=True, text=True, timeout=120).stderr
    except Exception:
        return False
    # ffmpeg can print the summary more than once (some copies are all zeros); sum them.
    rows = re.findall(r"Multi frame detection:\s*TFF:\s*(\d+)\s*BFF:\s*(\d+)\s*Progressive:\s*(\d+)", err)
    if not rows:
        return False
    tff, bff, prog = (sum(int(r[i]) for r in rows) for i in range(3))
    total = tff + bff + prog
    return total > 0 and (tff + bff) / total > 0.5


def deinterlace_filter(src, mode, info, log=print):
    """Return an ffmpeg -vf string (or None) for the requested de-interlace mode."""
    if mode == "never":
        return None
    if mode == "always":
        log("De-interlacing (bwdif).")
        return _DEINT_FILTER
    if detect_interlaced(src, info.get("duration")):
        log("Interlaced video detected; de-interlacing (bwdif).")
        return _DEINT_FILTER
    log("Video looks progressive; not de-interlacing.")
    return None


def open_reader(src, w, h, vf=None):
    """Returns (process, read_frame()) where read_frame gives an HxWx3 uint8 array or None."""
    proc = subprocess.Popen(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(src),
         *(["-vf", vf] if vf else []),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    size = w * h * 3

    def read_frame():
        arr = np.empty((h, w, 3), dtype=np.uint8)       # read straight into the array: one copy, not two
        view, got = memoryview(arr).cast("B"), 0
        while got < size:
            n = proc.stdout.readinto(view[got:])
            if not n:
                return None
            got += n
        return arr

    return proc, read_frame


def open_writer(src, dst, w, h, fps, quality, venc=None):
    """Raw RGB frames in on stdin; audio is taken from `src`. ffmpeg's errors are captured
    in proc.err_tail so a dead encoder can be reported properly."""
    venc = venc or video_encoder_args(quality, w, h)
    proc = subprocess.Popen(
        [find_tool("ffmpeg"), "-v", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps}", "-i", "-",
         "-i", str(src), "-map", "0:v", "-map", "1:a?",
         *venc, "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.err_tail = []

    def drain():
        for line in proc.stderr:
            proc.err_tail = (proc.err_tail + [line.decode(errors='replace').rstrip()])[-8:]

    threading.Thread(target=drain, daemon=True).start()
    return proc


def prefetch(read_frame, depth=6):
    """Decode ahead in a background thread so the GPU isn't waiting on ffmpeg.
    Returns a read_frame() with the same behaviour (None at the end)."""
    import queue
    q = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def work():
        try:
            while not stop.is_set():
                f = read_frame()
                while not stop.is_set():
                    try:
                        q.put(f, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if f is None:
                    return
        except Exception as e:                      # surface decode errors in the main thread
            q.put(e)

    threading.Thread(target=work, daemon=True).start()

    def get():
        f = q.get()
        if isinstance(f, Exception):
            raise f
        return f

    get.stop = stop.set
    return get


class AsyncWriter:
    """Feeds frames to the encoder from a background thread, so encoding overlaps GPU work.
    Errors from the encoder are raised by the next write() or by close()."""

    def __init__(self, proc, depth=6):
        import queue
        self.proc, self.q, self.err = proc, queue.Queue(maxsize=depth), None
        self.t = threading.Thread(target=self._work, daemon=True)
        self.t.start()

    def _work(self):
        while True:
            data = self.q.get()
            if data is None:
                return
            if self.err is None:
                try:
                    write_frame(self.proc, data)
                except Exception as e:
                    self.err = e                    # keep draining so write() never blocks

    def write(self, data):
        if self.err:
            raise self.err
        self.q.put(data)

    def close(self):
        """Flush everything, then close the encoder's stdin. Raises if encoding failed."""
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        if self.err:
            raise self.err


def write_frame(proc, data):
    try:
        proc.stdin.write(data)
    except (BrokenPipeError, OSError):
        proc.wait()
        detail = " | ".join(proc.err_tail) or f"exit code {proc.returncode}"
        raise RuntimeError(f"The video encoder stopped unexpectedly: {detail}") from None


def urlopen(url, timeout=60):
    """urllib.request.urlopen that works even when Python has no root certificates
    (common with python.org installs): uses certifi, else the macOS system bundle."""
    import ssl
    import urllib.request
    try:
        import certifi
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
        if not ctx.cert_store_stats().get("x509_ca") and os.path.exists("/etc/ssl/cert.pem"):
            ctx = ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return urllib.request.urlopen(url, context=ctx, timeout=timeout)


def cuda_lib_env(env=None):
    """Environment for a subprocess so CTranslate2 (faster-whisper) can find the cuDNN/cuBLAS
    libraries that the PyTorch pip wheels install under site-packages/nvidia/*/lib."""
    env = dict(os.environ if env is None else env)
    if sys.platform != "linux":
        return env
    import glob
    import site
    libs = []
    for sp in site.getsitepackages():
        libs += sorted(glob.glob(os.path.join(sp, "nvidia", "*", "lib")))
    if libs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [p for p in [env.get("LD_LIBRARY_PATH")] if p])
    return env


def gpu_label():
    """Short description of the compute device, e.g. 'NVIDIA GeForce RTX 4090' or 'mps'."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if torch.backends.mps.is_available():
            return "Apple GPU (MPS)"
    except Exception:
        pass
    return "CPU"
