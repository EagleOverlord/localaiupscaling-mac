"""Whisper (MLX) transcription worker. Runs as a subprocess of the main venv.

Usage: subtitle_worker.py AUDIO.wav OUT.json --model REPO [--language xx] [--task transcribe|translate]
                          [--prompt "names, terms"]

Protocol (stdout): STATUS <text> | PROGRESS <done> <total> | LANG <code> | ERROR <msg>
"""
import argparse
import json
import os
import sys
import types

# GUI-launched processes often lack Homebrew on PATH; mlx_whisper shells out to `ffmpeg`.
os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
os.environ["HF_HOME"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "huggingface")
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
    a = ap.parse_args()

    say("STATUS Loading Whisper model (first run downloads it)…")
    import mlx_whisper
    tmod = sys.modules["mlx_whisper.transcribe"]
    tmod.tqdm = types.SimpleNamespace(tqdm=ProgressBar)   # progress hook

    say("STATUS Transcribing…")
    result = mlx_whisper.transcribe(
        a.audio,
        path_or_hf_repo=a.model,
        language=a.language or None,
        task=a.task,
        word_timestamps=True,
        verbose=False,
        # TV audio has long applause/music stretches; these settings curb Whisper's habit of
        # inventing text there and of getting stuck repeating itself.
        condition_on_previous_text=False,
        no_speech_threshold=0.5,
        compression_ratio_threshold=2.2,
        hallucination_silence_threshold=2.0,
        initial_prompt=a.prompt or None,
    )
    say(f"LANG {result.get('language', '')}")
    segs = [{
        "start": s["start"], "end": s["end"], "text": s["text"],
        "no_speech_prob": s.get("no_speech_prob", 0.0),
        "avg_logprob": s.get("avg_logprob", 0.0),
        "words": [{"word": w["word"], "start": w["start"], "end": w["end"]}
                  for w in s.get("words", [])],
    } for s in result["segments"]]
    with open(a.out, "w") as f:
        json.dump({"language": result.get("language"), "segments": segs}, f)
    say("STATUS Done")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
