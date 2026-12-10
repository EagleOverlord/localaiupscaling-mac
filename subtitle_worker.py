"""Whisper transcription worker (mlx-whisper on Apple Silicon, faster-whisper elsewhere). Runs as a subprocess of the main venv.

Usage: subtitle_worker.py AUDIO.wav OUT.json --model REPO [--language xx] [--task transcribe|translate]
                          [--prompt "names, terms"] [--backend mlx|faster]

Protocol (stdout): STATUS <text> | PROGRESS <done> <total> | LANG <code> | ERROR <msg>
"""
import argparse
import json
import os
import sys
import types

if sys.platform == "darwin":
    # GUI-launched processes often lack Homebrew on PATH; mlx_whisper shells out to `ffmpeg`.
    os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "huggingface")
# Some machines set HF_HUB_ENABLE_HF_TRANSFER=1 globally; that crashes downloads in any Python
# environment that lacks the optional hf_transfer package, so only keep it where it can work.
import importlib.util
if importlib.util.find_spec("hf_transfer") is None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")


def say(*a):
    print(*a, flush=True)


class ProgressBar:
    """Stand-in for tqdm that mlx_whisper drives; reports progress to the parent."""

    def __init__(self, total=None, **kw):
        self.total = total or 0
        self.n = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def update(self, n=1):
        self.n += n
        say(f"PROGRESS {min(self.n, self.total)} {self.total}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--language", default=None)
    ap.add_argument("--task", default="transcribe")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--backend", default="mlx", choices=("mlx", "faster"))
    a = ap.parse_args()
    # TV audio has long applause/music stretches; these settings curb Whisper's habit of
    # inventing text there and of getting stuck repeating itself.
    guard = dict(condition_on_previous_text=False, no_speech_threshold=0.5,
                 compression_ratio_threshold=2.2, hallucination_silence_threshold=2.0)
    if a.backend == "faster":
        segs, lang = transcribe_faster(a, guard)
    else:
        segs, lang = transcribe_mlx(a, guard)
    say(f"LANG {lang or ''}")
    with open(a.out, "w") as f:
        json.dump({"language": lang, "segments": segs}, f)
    say("STATUS Done")


def transcribe_mlx(a, guard):

    say("STATUS Loading Whisper model (first run downloads it)…")
    import mlx_whisper
    tmod = sys.modules["mlx_whisper.transcribe"]
    tmod.tqdm = types.SimpleNamespace(tqdm=ProgressBar)   # progress hook

    say("STATUS Transcribing…")
    result = mlx_whisper.transcribe(
        a.audio, path_or_hf_repo=a.model, language=a.language or None, task=a.task,
        word_timestamps=True, verbose=False, initial_prompt=a.prompt or None, **guard)
    segs = [{
        "start": s["start"], "end": s["end"], "text": s["text"],
        "no_speech_prob": s.get("no_speech_prob", 0.0),
        "avg_logprob": s.get("avg_logprob", 0.0),
        "words": [{"word": w["word"], "start": w["start"], "end": w["end"]}
                  for w in s.get("words", [])],
    } for s in result["segments"]]
    return segs, result.get("language")


def transcribe_faster(a, guard):
    say("STATUS Loading Whisper model (first run downloads it)…")
    from faster_whisper import WhisperModel
    import wave
    import numpy as np
    # The engine hands us 16 kHz mono 16-bit PCM. Load it here rather than letting faster-whisper
    # decode the file with PyAV, whose newest releases break faster-whisper's audio loader.
    with wave.open(a.audio, "rb") as wf:
        audio = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    def run(device, compute):
        model = WhisperModel(a.model, device=device, compute_type=compute)
        say("STATUS Transcribing…")
        gen, info = model.transcribe(audio, language=a.language or None, task=a.task,
                                     word_timestamps=True, initial_prompt=a.prompt or None, **guard)
        total = max(int(info.duration * 10), 1)
        segs = []
        for s in gen:                   # lazy: progress follows the segments as they arrive
            segs.append({
                "start": s.start, "end": s.end, "text": s.text,
                "no_speech_prob": s.no_speech_prob, "avg_logprob": s.avg_logprob,
                "words": [{"word": w.word, "start": w.start, "end": w.end} for w in (s.words or [])],
            })
            say(f"PROGRESS {min(int(s.end * 10), total)} {total}")
        return segs, info.language

    try:
        import ctranslate2
        cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda = False
    if cuda:
        try:
            return run("cuda", "float16")
        except Exception as e:          # typically missing cuDNN/cuBLAS libraries
            say(f"STATUS CUDA failed ({type(e).__name__}: {e}); falling back to the CPU (much slower).")
    return run("cpu", "int8")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
