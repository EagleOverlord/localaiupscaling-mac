"""Standalone de-interlacing (ffmpeg bwdif) with progress and cancel."""
import re

import audio_engine
from common import Cancelled, detect_interlaced, find_tool, probe, video_encoder_args  # noqa: F401

RATES = {"frame": "send_frame", "field": "send_field"}


def deinterlace_video(src, dst, mode="auto", rate="frame", quality="high",
                      progress=lambda done, total: None, log=print, cancel=None):
    import threading
    cancel = cancel or threading.Event()
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames")
    if mode == "auto":
        log("Checking whether the video is interlaced…")
        if not detect_interlaced(src, info["duration"]):
            raise RuntimeError("This video looks progressive (not interlaced), so there is nothing to "
                               "de-interlace. Choose \"Force\" to process it anyway.")
        log("Interlaced video detected.")
    out_fps = fps * (2 if rate == "field" else 1)
    filt = f"bwdif=mode={RATES[rate]}:parity=auto:deint=all"
    venc = video_encoder_args(quality, w, h)
    log(f"De-interlacing ({rate} rate) -> {out_fps:.3f} fps")
    cmd = [find_tool("ffmpeg"), "-v", "error", "-nostats", "-y", "-progress", "pipe:1", "-i", str(src),
           "-vf", filt, "-map", "0:v:0", "-map", "0:a?", *venc, "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)]
    dur_us = info["duration"] * 1e6

    def on_line(line):
        m = re.match(r"out_time_(?:us|ms)=(\d+)", line)
        if m and dur_us:
            progress(min(int(m.group(1)), dur_us), dur_us)
        elif line and "=" not in line:
            log(line)

    try:
        rc, tail = audio_engine.run_proc(cmd, cancel, on_line=on_line)
    except Cancelled:
        dst.unlink(missing_ok=True)
        raise
    if rc != 0:
        dst.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg failed: " + " | ".join(tail[-3:]))
    log(f"Done: {dst}")
