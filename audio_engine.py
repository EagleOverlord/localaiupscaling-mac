"""Audio enhancement: DeepFilterNet denoising + AudioSR bandwidth extension.

Pure orchestration (no torch import here): the heavy models run as subprocesses
  * denoise: the standalone `deep-filter` binary (DeepFilterNet, no Python deps)
  * extend : audiosr_worker.py inside the isolated .venv-audiosr (Python 3.10)
"""
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path

import gpus
import paths
from common import Cancelled, find_tool, urlopen as _urlopen

HERE = Path(__file__).resolve().parent
BIN_DIR = HERE / "bin"
DF_BIN = BIN_DIR / "deep-filter"
_DF_BASE = "https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-"
# (platform, machine) -> (release asset suffix, SHA-256 of the asset as downloaded when this was
# written; the downloader refuses anything that doesn't match).
_DF_ASSETS = {
    ("darwin", "arm64"): ("aarch64-apple-darwin",
                          "4601e7f4e4c03e59a4c5b5000216ef3add3e808799cfccd95e14e83ea4611081"),
    ("linux", "x86_64"): ("x86_64-unknown-linux-musl",
                          "70775e251eee44c0f2451a1e833326cf8bcbbe304d3e7cd12851e6fce72ef7da"),
    ("linux", "aarch64"): ("aarch64-unknown-linux-gnu",
                           "14e02a1c0028f3ca0bdf83b62b3336e56ba0556894ef295a95e8573f06557166"),
}
_asset = _DF_ASSETS.get((sys.platform, platform.machine()))
DF_URL = _DF_BASE + _asset[0] if _asset else None
DF_SHA256 = _asset[1] if _asset else None

AS_PY = HERE / ".venv-audiosr" / "bin" / "python"
AS_WORKER = HERE / "audiosr_worker.py"

AUDIO_OUT_EXT = {".wav", ".flac", ".m4a", ".mp3"}

# label -> deep-filter attenuation limit in dB (None = unlimited)
DENOISE_LEVELS = {
    "Light (keeps applause & music)": 6,
    "Medium": 12,
    "Strong": 24,
    "Maximum (speech only)": None,
}
MODES = {
    "Bandwidth extension (AudioSR)": "extend",
    "Denoise (DeepFilterNet)": "denoise",
    "Denoise, then bandwidth extension": "both",
}
AS_MODELS = {"General (speech, music, applause)": "basic", "Speech only": "speech"}


# ------------------------------------------------------------------- readiness
def deepfilter_ready():
    return DF_BIN.exists() and os.access(DF_BIN, os.X_OK)


def ensure_deepfilter(log=print):
    """Download the DeepFilterNet binary (checksum-pinned) if missing."""
    if deepfilter_ready():
        return
    if DF_URL is None:
        raise RuntimeError(f"No DeepFilterNet binary is available for {sys.platform}/{platform.machine()}.")
    BIN_DIR.mkdir(exist_ok=True)
    if not DF_BIN.exists():
        log("Downloading DeepFilterNet (~28 MB)…")
        tmp = DF_BIN.with_suffix(".part")
        with _urlopen(DF_URL, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if digest != DF_SHA256:
            tmp.unlink(missing_ok=True)
            raise RuntimeError("DeepFilterNet download failed its checksum; not installing it.")
        tmp.rename(DF_BIN)
    DF_BIN.chmod(0o755)


def audiosr_env_ready():
    return AS_PY.exists()


def audiosr_model_cached(model_key):
    repo = {"basic": "audiosr_basic", "speech": "audiosr_speech"}[model_key]
    snaps = paths.HF_HUB / f"models--haoheliu--{repo}" / "snapshots"
    return snaps.exists() and any(snaps.glob("*/pytorch_model.bin"))


# --------------------------------------------------------------------- helpers
def has_video(path):
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True).stdout
    return "video" in out


def audio_info(path):
    out = subprocess.run(
        [find_tool("ffprobe"), "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=channels,sample_rate,codec_name:format=duration",
         "-of", "default=nw=1", str(path)], capture_output=True, text=True).stdout
    d = dict(l.split("=", 1) for l in out.splitlines() if "=" in l)
    if "channels" not in d:
        raise RuntimeError("No audio stream found in this file.")
    return {"channels": int(d["channels"]), "rate": int(d["sample_rate"]),
            "codec": d.get("codec_name", "?"), "duration": float(d.get("duration", 0) or 0)}


def run_proc(cmd, cancel, on_line=None, env=None, cwd=None):
    """Run a subprocess, streaming output lines; kill it promptly if `cancel` is set."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, env=env, cwd=cwd)
    stop = threading.Event()

    def watch():
        while not stop.is_set() and p.poll() is None:
            if cancel.is_set():
                p.terminate()
                return
            stop.wait(0.2)

    threading.Thread(target=watch, daemon=True).start()
    tail = []
    try:
        for line in p.stdout:
            line = line.rstrip()
            tail = (tail + [line])[-15:]
            if on_line:
                on_line(line)
    finally:
        stop.set()
        p.wait()
    if cancel.is_set():
        raise Cancelled()
    return p.returncode, tail


def ffmpeg(args, cancel):
    rc, tail = run_proc([find_tool("ffmpeg"), "-v", "error", "-y", *args], cancel)
    if rc != 0:
        raise RuntimeError("ffmpeg failed: " + " | ".join(tail[-3:]))


# ----------------------------------------------------------------------- stages
def denoise(src_wav, dst_wav, nch, atten_db, tmp, cancel, log):
    """Run deep-filter per channel (so stereo is preserved), then re-join."""
    outs = []
    for c in range(nch):
        ch_in = Path(tmp) / f"ch{c}.wav"
        out_dir = Path(tmp) / f"dn{c}"
        out_dir.mkdir()
        if nch == 1:
            ffmpeg(["-i", str(src_wav), "-c:a", "pcm_f32le", str(ch_in)], cancel)
        else:
            ffmpeg(["-i", str(src_wav), "-af", f"pan=mono|c0=c{c}", "-c:a", "pcm_f32le",
                    str(ch_in)], cancel)
        cmd = [str(DF_BIN), "-o", str(out_dir)]
        if atten_db is not None:
            cmd += ["-a", str(atten_db)]
        cmd.append(str(ch_in))
        rc, tail = run_proc(cmd, cancel)
        res = out_dir / ch_in.name
        if rc != 0 or not res.exists():
            raise RuntimeError("DeepFilterNet failed: " + " | ".join(tail[-3:]))
        outs.append(res)
        log(f"Denoised channel {c + 1}/{nch}")
    if nch == 1:
        outs[0].replace(dst_wav)
    else:
        ins = sum([["-i", str(o)] for o in outs], [])
        layout = "stereo" if nch == 2 else f"{nch}c"
        ffmpeg([*ins, "-filter_complex",
                f"{''.join(f'[{i}:a]' for i in range(nch))}join=inputs={nch}:channel_layout={layout}",
                "-c:a", "pcm_f32le", str(dst_wav)], cancel)


def extend(src_wav, dst_wav, model_key, steps, guidance, cancel, log, progress):
    env = gpus.visible_env(dict(os.environ, HF_HOME=str(paths.HF_HOME), HF_HUB_DISABLE_PROGRESS_BARS="1",
                                PYTHONWARNINGS="ignore", PYTORCH_ENABLE_MPS_FALLBACK="1"))
    errors = []

    def on_line(line):
        if line.startswith("PROGRESS "):
            _, d, t = line.split()
            progress(int(d) / int(t))
        elif line.startswith("STATUS "):
            log(line[7:])
        elif line.startswith("CUTOFF "):
            log(f"Detected source bandwidth: ~{float(line[7:]) / 1000:.1f} kHz")
        elif line.startswith("ERROR "):
            errors.append(line[6:])

    rc, tail = run_proc([str(AS_PY), str(AS_WORKER), str(src_wav), str(dst_wav),
                         "--steps", str(steps), "--guidance", str(guidance),
                         "--model", model_key], cancel, on_line, env)
    if rc != 0:
        raise RuntimeError("AudioSR failed: " + (errors[-1] if errors else " | ".join(tail[-3:])))


def process_audio(src, dst, mode, atten_db=12, model_key="basic", steps=50, guidance=3.5,
                  progress=lambda frac, label: None, log=print, cancel=None):
    """mode: 'denoise' | 'extend' | 'both'. Output type is chosen by dst's extension."""
    cancel = cancel or threading.Event()
    src, dst = Path(src), Path(dst)
    info = audio_info(src)
    log(f"Input audio: {info['codec']}, {info['rate']} Hz, {info['channels']} ch, "
        f"{info['duration'] / 60:.1f} min")
    nch = min(info["channels"], 2)
    want_dn = mode in ("denoise", "both")
    want_ex = mode in ("extend", "both")

    if want_dn:
        progress(0.0, "Preparing DeepFilterNet…")
        ensure_deepfilter(log)
    if want_ex and not audiosr_env_ready():
        raise RuntimeError("The AudioSR environment is missing (.venv-audiosr). "
                           "Run ./setup_audio.sh first.")

    is_audio_out = dst.suffix.lower() in AUDIO_OUT_EXT
    if not is_audio_out and not has_video(src):
        raise RuntimeError("The input has no video, so choose an audio output (.wav/.flac/.m4a).")

    # stage budget (fractions of the progress bar)
    b_extract, b_dn, b_ex = 0.03, (0.12 if want_dn else 0.0), (0.80 if want_ex else 0.0)
    b_dn = b_dn if want_ex else (0.92 if want_dn else 0.0)

    with tempfile.TemporaryDirectory(prefix="audio_enh_") as tmp:
        cur = Path(tmp) / "src.wav"
        progress(0.0, "Extracting audio…")
        ffmpeg(["-i", str(src), "-vn", "-map", "0:a:0", "-ac", str(nch), "-ar", "48000",
                "-c:a", "pcm_f32le", str(cur)], cancel)
        done = b_extract

        if want_dn:
            progress(done, "Denoising…")
            nxt = Path(tmp) / "denoised.wav"
            denoise(cur, nxt, nch, atten_db, tmp, cancel, log)
            cur = nxt
            done += b_dn
        if want_ex:
            progress(done, "Extending bandwidth…")
            nxt = Path(tmp) / "extended.wav"
            extend(cur, nxt, model_key, steps, guidance, cancel, log,
                   lambda f: progress(done + b_ex * f, f"Extending bandwidth… {f:.0%}"))
            cur = nxt

        progress(0.97, "Writing output…")
        ext = dst.suffix.lower()
        if is_audio_out:
            codec = {".wav": ["-c:a", "pcm_s24le"], ".flac": ["-c:a", "flac"],
                     ".m4a": ["-c:a", "aac", "-b:a", "256k"],
                     ".mp3": ["-c:a", "libmp3lame", "-q:a", "0"]}[ext]
            ffmpeg(["-i", str(cur), *codec, str(dst)], cancel)
        else:
            ffmpeg(["-i", str(src), "-i", str(cur), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest",
                    "-movflags", "+faststart", str(dst)], cancel)
        progress(1.0, "Done")
    log(f"Done: {dst}")
