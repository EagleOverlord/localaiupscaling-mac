"""Combine: put an audio track onto a video (replace the audio, or add it as another track).
The picture is copied without re-encoding, so this is fast and lossless."""
import re
import threading

import audio_engine
from common import Cancelled, find_tool, probe

LENGTHS = ("video", "shortest")
MODES = ("replace", "add")


def combine(video, audio, dst, mode="replace", length="video", offset=0.0,
            progress=lambda done, total: None, log=print, cancel=None):
    cancel = cancel or threading.Event()
    vinfo = probe(video)
    dur = vinfo["duration"]
    keep_orig = False
    if mode == "add":
        try:
            audio_engine.audio_info(video)
            keep_orig = True
        except RuntimeError:
            log("The video has no audio of its own, so the new audio is its only track.")
    log(f"Video: {vinfo['width']}x{vinfo['height']} ~{dur:.1f}s | audio: {audio.name} | "
        f"{'adding as a second track' if keep_orig else 'replacing the audio'}"
        + (f" | offset {offset:+.2f}s" if offset else ""))

    cmd = [find_tool("ffmpeg"), "-v", "error", "-nostats", "-y", "-progress", "pipe:1", "-i", str(video)]
    if offset:
        cmd += ["-itsoffset", f"{offset:.3f}"]
    cmd += ["-i", str(audio), "-map", "0:v:0"]
    new_idx = 0
    if keep_orig:
        cmd += ["-map", "0:a:0"]
        new_idx = 1
    cmd += ["-map", "1:a:0", "-c:v", "copy"]
    if keep_orig:
        cmd += ["-c:a:0", "copy"]
    cmd += [f"-c:a:{new_idx}", "aac", f"-b:a:{new_idx}", "256k"]
    if length == "video":
        cmd += [f"-filter:a:{new_idx}", "apad"]       # pad with silence, then stop with the video
    cmd += ["-shortest"]
    if keep_orig:
        cmd += [f"-metadata:s:a:{new_idx}", "title=Added audio", f"-metadata:s:a:{new_idx}", "handler_name=Added audio"]
    if dst.suffix == ".mp4":
        cmd += ["-movflags", "+faststart"]
    cmd.append(str(dst))

    dur_us = dur * 1e6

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
