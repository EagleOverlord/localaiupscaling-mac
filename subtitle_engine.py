"""Subtitle generation: Whisper (MLX or faster-whisper) transcription -> readable SRT/VTT cues, optional embedding."""
import json
import os
import re
import sys
import tempfile
import threading
from pathlib import Path

import audio_engine
import gpus
import common
import paths
from audio_engine import audio_info, ffmpeg, has_video, run_proc
from common import Cancelled, find_tool  # noqa: F401

HERE = Path(__file__).resolve().parent
WORKER = HERE / "subtitle_worker.py"

# label -> (HF repo, approx download)
# Apple Silicon uses mlx-whisper; everything else uses faster-whisper (CUDA, or CPU as a fallback).
# ENHANCER_WHISPER=faster|mlx overrides the choice.
BACKEND = os.environ.get("ENHANCER_WHISPER") or ("mlx" if sys.platform == "darwin" else "faster")
_MLX_MODELS = {
    "Large v3 Turbo (recommended)": ("mlx-community/whisper-large-v3-turbo", "~1.6 GB"),
    "Large v3 (most accurate, slower)": ("mlx-community/whisper-large-v3-mlx", "~3 GB"),
    "Medium": ("mlx-community/whisper-medium-mlx", "~1.5 GB"),
    "Small (fast, less accurate)": ("mlx-community/whisper-small-mlx", "~0.5 GB"),
}
_FASTER_MODELS = {
    "Large v3 Turbo (recommended)": ("deepdml/faster-whisper-large-v3-turbo-ct2", "~1.6 GB"),
    "Large v3 (most accurate, slower)": ("Systran/faster-whisper-large-v3", "~3 GB"),
    "Medium": ("Systran/faster-whisper-medium", "~1.5 GB"),
    "Small (fast, less accurate)": ("Systran/faster-whisper-small", "~0.5 GB"),
}
MODELS = _MLX_MODELS if BACKEND == "mlx" else _FASTER_MODELS
LANGUAGES = {"Auto-detect": None, "English": "en", "Spanish": "es", "French": "fr", "German": "de",
             "Italian": "it", "Portuguese": "pt", "Dutch": "nl", "Japanese": "ja", "Chinese": "zh",
             "Korean": "ko", "Russian": "ru", "Arabic": "ar", "Hindi": "hi"}
ISO3 = {"en": "eng", "es": "spa", "fr": "fre", "de": "ger", "it": "ita", "pt": "por", "nl": "dut",
        "ja": "jpn", "zh": "chi", "ko": "kor", "ru": "rus", "ar": "ara", "hi": "hin"}

MAX_CHARS = 42          # per line
MAX_LINES = 2
MAX_CUE_SECS = 6.0
MIN_CUE_SECS = 1.0
GAP_BREAK = 0.9         # a pause this long always starts a new cue

# Phrases Whisper tends to invent over applause, music and silence.
HALLUCINATIONS = {
    "thank you", "thanks", "thank you.", "thanks for watching", "thank you for watching",
    "you", "bye", "bye-bye", "so", "oh", "yeah", "uh", "um", "hmm", "mm-hmm",
    "subtitles by the amara.org community", "please subscribe", "like and subscribe",
}


def model_cached(repo):
    snaps = paths.HF_HUB / f"models--{repo.replace('/', '--')}" / "snapshots"
    return snaps.exists() and any(snaps.glob("*/weights.*"))


# --------------------------------------------------------------- cue building
def _norm(t):
    return re.sub(r"[^\w' -]", "", t.lower()).strip()


def filter_segments(segments):
    """Drop likely hallucinations (invented text over applause / music / silence)."""
    kept, prev_text, repeats = [], None, 0
    for s in segments:
        text = s["text"].strip()
        if not text:
            continue
        n = _norm(text)
        weak = s.get("no_speech_prob", 0) > 0.3 or s.get("avg_logprob", 0) < -0.8
        if n in HALLUCINATIONS and weak:
            continue
        if s.get("no_speech_prob", 0) > 0.6 and s.get("avg_logprob", 0) < -1.0:
            continue
        repeats = repeats + 1 if n == prev_text else 0
        prev_text = n
        if repeats >= 2:            # same line a third time in a row: a loop, not speech
            continue
        kept.append(s)
    return kept


def _split_lines(text):
    """Break text into at most MAX_LINES lines of <= MAX_CHARS, balanced, preferring punctuation."""
    text = " ".join(text.split())
    if len(text) <= MAX_CHARS:
        return [text]
    words = text.split(" ")
    best, best_score = None, None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) > MAX_CHARS or len(b) > MAX_CHARS:
            continue
        score = abs(len(a) - len(b)) - (8 if re.search(r"[,.;:?!]$", a) else 0)
        if best_score is None or score < best_score:
            best, best_score = [a, b], score
    return best or [text[:MAX_CHARS], text[MAX_CHARS:]]   # unreachable for sane words


def _chunk_run(run):
    """Split one run of words into evenly sized cues (no stranded one-word cues)."""
    text_len = len("".join(w["word"] for w in run).strip())
    dur = run[-1]["end"] - run[0]["start"]
    n = max(-(-text_len // (MAX_CHARS * MAX_LINES)), int(-(-dur // MAX_CUE_SECS)), 1)
    if n == 1 or len(run) < 2:
        return [run]
    cum, c = [], 0
    for w in run:
        c += len(w["word"])
        cum.append(c)
    cuts = []
    for k in range(1, n):
        target = k * cum[-1] / n
        i = min(range(len(run) - 1), key=lambda j: abs(cum[j] - target) - (6 if re.search(
            r"[,.;:?!]$", run[j]["word"].strip()) else 0))
        cuts.append(i + 1)
    cuts = sorted(set(cuts))
    return [run[a:b] for a, b in zip([0] + cuts, cuts + [len(run)]) if run[a:b]]


def build_cues(segments):
    """segments (with word timings) -> list of (start, end, text) cues."""
    cues = []
    for seg in filter_segments(segments):
        words = seg.get("words") or [{"word": seg["text"], "start": seg["start"], "end": seg["end"]}]
        runs, run = [], []
        for w in words:
            if run:
                paused = w["start"] - run[-1]["end"] > GAP_BREAK
                text = "".join(x["word"] for x in run).strip()
                sentence_end = re.search(r"[.?!]$", run[-1]["word"].strip()) and len(text) >= 25
                if paused or sentence_end:
                    runs.append(run)
                    run = []
            run.append(w)
        if run:
            runs.append(run)
        for r in runs:
            for chunk in _chunk_run(r):
                text = "".join(w["word"] for w in chunk).strip()
                if text:
                    cues.append([chunk[0]["start"], chunk[-1]["end"], text])

    # timing polish: minimum duration without overlapping the next cue
    for i, c in enumerate(cues):
        limit = cues[i + 1][0] - 0.04 if i + 1 < len(cues) else c[0] + 10
        if c[1] - c[0] < MIN_CUE_SECS:
            c[1] = min(c[0] + MIN_CUE_SECS, max(limit, c[1]))
        if i + 1 < len(cues) and c[1] > cues[i + 1][0]:
            c[1] = max(c[0] + 0.1, cues[i + 1][0] - 0.02)
    return [(s, e, "\n".join(_split_lines(t))) for s, e, t in cues]


def _ts(t, sep):
    t = max(t, 0)
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def format_srt(cues):
    return "".join(f"{i}\n{_ts(s, ',')} --> {_ts(e, ',')}\n{t}\n\n"
                   for i, (s, e, t) in enumerate(cues, 1))


def format_vtt(cues):
    return "WEBVTT\n\n" + "".join(f"{_ts(s, '.')} --> {_ts(e, '.')}\n{t}\n\n" for s, e, t in cues)


# ------------------------------------------------------------------- pipeline
def generate(src, dst, model_label, language=None, task="transcribe", prompt="", embed=False,
             progress=lambda frac, label: None, log=print, cancel=None):
    cancel = cancel or threading.Event()
    src, dst = Path(src), Path(dst)
    fmt = dst.suffix.lower()
    if fmt not in (".srt", ".vtt"):
        raise RuntimeError("Choose a .srt or .vtt output file.")
    if embed and not has_video(src):
        raise RuntimeError("Embedding needs a video input.")
    repo = MODELS[model_label][0]
    info = audio_info(src)
    log(f"Input: {info['duration'] / 60:.1f} min of audio")

    with tempfile.TemporaryDirectory(prefix="subs_") as tmp:
        wav, raw = Path(tmp) / "audio.wav", Path(tmp) / "raw.json"
        progress(0.0, "Extracting audio…")
        ffmpeg(["-i", str(src), "-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000",
                "-c:a", "pcm_s16le", str(wav)], cancel)

        errors, state = [], {"lang": language}

        def on_line(line):
            if line.startswith("PROGRESS "):
                _, d, t = line.split()
                f = int(d) / max(int(t), 1)
                progress(0.03 + 0.92 * f, f"Transcribing… {f:.0%}")
            elif line.startswith("STATUS "):
                log(line[7:])
            elif line.startswith("LANG "):
                state["lang"] = state["lang"] or line[5:].strip() or None
                log(f"Language: {line[5:].strip()}")
            elif line.startswith("ERROR "):
                errors.append(line[6:])

        cmd = [sys.executable, str(WORKER), str(wav), str(raw), "--model", repo, "--task", task,
               "--backend", BACKEND]
        if language:
            cmd += ["--language", language]
        if prompt.strip():
            cmd += [f"--prompt={prompt.strip()}"]   # "=" form: a hint starting with "-" is safe
        env = common.cuda_lib_env(gpus.visible_env(dict(
            os.environ, HF_HOME=str(paths.HF_HOME), PYTHONWARNINGS="ignore", PYTHONUNBUFFERED="1")))
        progress(0.03, "Loading model…")
        rc, tail = run_proc(cmd, cancel, on_line, env)
        if rc != 0 or not raw.exists():
            raise RuntimeError("Transcription failed: " + (errors[-1] if errors else " | ".join(tail[-3:])))

        data = json.loads(raw.read_text())
        cues = build_cues(data["segments"])
        if not cues:
            raise RuntimeError("No speech was detected.")
        dst.write_text(format_vtt(cues) if fmt == ".vtt" else format_srt(cues), encoding="utf-8")
        log(f"Wrote {len(cues)} subtitles to {dst.name}")

        if embed:
            progress(0.97, "Embedding subtitles…")
            ext = src.suffix.lower() if src.suffix.lower() in (".mp4", ".mov", ".mkv", ".m4v") else ".mp4"
            out = dst.with_name(f"{src.stem}_subbed{ext}")
            codec = "srt" if ext == ".mkv" else "mov_text"
            lang3 = ISO3.get(data.get("language") or "", "und")
            sub_in = dst
            if fmt == ".vtt":                      # mov_text/srt muxing wants SRT input
                sub_in = Path(tmp) / "subs.srt"
                sub_in.write_text(format_srt(cues), encoding="utf-8")
            ffmpeg(["-i", str(src), "-i", str(sub_in), "-map", "0:v", "-map", "0:a?", "-map", "1:0",
                    "-c", "copy", "-c:s", codec, "-metadata:s:s:0", f"language={lang3}", str(out)], cancel)
            log(f"Embedded copy: {out.name}")
        progress(1.0, "Done")
