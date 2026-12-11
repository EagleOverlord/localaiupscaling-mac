"""Job queue: one worker thread runs jobs one at a time (they all share the GPU).

Jobs and their logs persist to data/jobs.json so the page can be closed and reopened,
and the history survives a server restart.
"""
import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import paths
import audio_engine
import combine_engine
import gpus
import common
import deinterlace_engine
import esrgan_engine
import relayvsr_engine
import rife_engine
import seedvr2_engine
import shader_engine
import subtitle_engine

DATA = paths.DATA_DIR
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
JOBS_FILE = DATA / "jobs.json"
for d in (UPLOADS, OUTPUTS):
    d.mkdir(parents=True, exist_ok=True)

MAX_LOG_LINES = 400
TYPES = ("upscale", "seedvr2", "relayvsr", "shaders", "interpolate", "deinterlace", "combine", "audio", "subtitles")


class OptionError(ValueError):
    pass


def _choice(o, key, allowed, default=None):
    v = o.get(key, default)
    if v not in allowed:
        raise OptionError(f"Invalid {key}: {v!r}")
    return v


def validate(jtype, o, kind):
    """Return a cleaned options dict, or raise OptionError. `kind` is 'video' or 'audio'."""
    out = _validate(jtype, o, kind)
    n = gpus.count()
    g = o.get("gpu", "auto")
    if g in (None, "", "auto"):
        g = "auto"
    elif g == "all":
        if jtype != "seedvr2":
            raise OptionError("Only SeedVR2 can use all GPUs for a single job.")
        if n < 2:
            g = "auto"
    else:
        try:
            g = int(g)
        except (TypeError, ValueError):
            raise OptionError(f"Invalid gpu: {g!r}")
        if not 0 <= g < n:
            raise OptionError(f"This machine has no GPU {g}.")
    out["gpu"] = g
    return out


def _validate(jtype, o, kind):
    if jtype not in TYPES:
        raise OptionError(f"Unknown job type: {jtype!r}")
    if jtype in ("upscale", "seedvr2", "relayvsr", "shaders", "interpolate", "deinterlace", "combine") and kind != "video":
        raise OptionError("This tool needs a video file.")
    q = _choice(o, "quality", ("fast", "high", "max"), "high")
    if jtype == "upscale":
        return {"model": _choice(o, "model", list(esrgan_engine.MODELS)),
                "outscale": int(_choice(o, "outscale", (2, 3, 4), 4)),
                "tile": int(_choice(o, "tile", (0, 128, 256, 512), 256)), "quality": q,
                "deinterlace": _choice(o, "deinterlace", common.DEINTERLACE_MODES, "auto")}
    if jtype == "shaders":
        st = shader_engine.status()
        if not st["supported"]:
            raise OptionError(st["reason"])
        return {"preset": _choice(o, "preset", list(shader_engine.PRESETS)),
                "outscale": int(_choice(o, "outscale", shader_engine.OUTSCALES, 2)),
                "scaler": _choice(o, "scaler", shader_engine.SCALERS, "ewa_lanczos"), "quality": q,
                "deinterlace": _choice(o, "deinterlace", common.DEINTERLACE_MODES, "auto")}
    if jtype == "relayvsr":
        if not relayvsr_engine.supported():
            raise OptionError("RelayVSR needs Linux with an NVIDIA GPU.")
        return {"window": int(_choice(o, "window", relayvsr_engine.WINDOWS, 16)),
                "target": int(_choice(o, "target", relayvsr_engine.TARGETS, 1080)), "quality": q,
                "deinterlace": _choice(o, "deinterlace", common.DEINTERLACE_MODES, "auto")}
    if jtype == "seedvr2":
        b = o.get("batch")
        return {"model": _choice(o, "model", list(seedvr2_engine.MODELS), seedvr2_engine.default_model()),
                "resolution": int(_choice(o, "resolution", seedvr2_engine.RESOLUTIONS, 1080)),
                "batch": int(_choice({"b": b if b not in (None, "") else seedvr2_engine.default_batch()},
                                     "b", seedvr2_engine.BATCHES, seedvr2_engine.default_batch())),
                "color": _choice(o, "color", seedvr2_engine.COLORS, "lab"),
                "tiled": bool(o.get("tiled", False)), "tenbit": bool(o.get("tenbit", False)),
                "deinterlace": _choice(o, "deinterlace", common.DEINTERLACE_MODES, "auto")}
    if jtype == "interpolate":
        return {"mult": int(_choice(o, "mult", (2, 3, 4), 2)),
                "scale": float(_choice(o, "scale", (1.0, 0.5, 0.25), 1.0)),
                "scene": bool(o.get("scene", True)), "quality": q,
                "deinterlace": _choice(o, "deinterlace", common.DEINTERLACE_MODES, "auto")}
    if jtype == "deinterlace":
        return {"mode": _choice(o, "mode", ("auto", "always"), "auto"),
                "rate": _choice(o, "rate", ("frame", "field"), "frame"), "quality": q}
    if jtype == "combine":
        try:
            offset = float(o.get("offset", 0) or 0)
        except (TypeError, ValueError):
            raise OptionError("Audio offset must be a number of seconds.")
        if not -60 <= offset <= 60:
            raise OptionError("Audio offset must be between -60 and 60 seconds.")
        return {"audio_path": str(o.get("audio_path", "")),      # validated by the server
                "mode": _choice(o, "mode", combine_engine.MODES, "replace"),
                "length": _choice(o, "length", combine_engine.LENGTHS, "video"),
                "offset": offset}
    if jtype == "audio":
        mode = _choice(o, "mode", list(audio_engine.MODES.values()), "extend")
        out = _choice(o, "output", ("video", "flac", "wav", "m4a", "mp3"), "video")
        if out == "video" and kind != "video":
            out = "flac"
        return {"mode": mode,
                "denoise": _choice(o, "denoise", list(audio_engine.DENOISE_LEVELS), list(audio_engine.DENOISE_LEVELS)[0]),
                "model": _choice(o, "model", list(audio_engine.AS_MODELS.values()), "basic"),
                "steps": int(_choice(o, "steps", (25, 50, 100), 50)), "output": out}
    lang = o.get("language") or None
    if lang is not None and lang not in subtitle_engine.LANGUAGES.values():
        raise OptionError(f"Invalid language: {lang!r}")
    embed = bool(o.get("embed", False))
    if embed and kind != "video":
        raise OptionError("Embedding needs a video file.")
    return {"model": _choice(o, "model", list(subtitle_engine.MODELS)),
            "language": lang, "task": _choice(o, "task", ("transcribe", "translate"), "transcribe"),
            "hint": str(o.get("hint", ""))[:300], "format": _choice(o, "format", ("srt", "vtt"), "srt"),
            "embed": embed}


class Ctx:
    """What a runner gets: progress/log reporting, cancel flag, and its output folder."""

    def __init__(self, job, mgr, cancel, outdir):
        self.job, self.mgr, self.cancel, self.outdir = job, mgr, cancel, outdir

    def progress(self, frac, label=""):
        self.mgr._update(self.job, progress=max(0.0, min(0.995, float(frac))), status_text=label)

    def log(self, msg):
        self.mgr._log(self.job, str(msg))


# ---------------------------------------------------------------- runners
def _frames(ctx):
    return lambda d, t: ctx.progress(d / t if t else 0, f"Frame {d}/{t or '?'}")


def run_upscale(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_upscaled.mp4"
    ctx.progress(0, "Loading model…")
    esrgan_engine.upscale_video(src, dst, o["model"], float(o["outscale"]), o["tile"], o["quality"],
                                progress=_frames(ctx), log=ctx.log, cancel=ctx.cancel,
                                deinterlace=o["deinterlace"])


def run_relayvsr(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_relayvsr.mp4"
    if not relayvsr_engine.is_setup():
        ctx.progress(0, "Setting up RelayVSR…")
        relayvsr_engine.setup(log=ctx.log, cancel=ctx.cancel)
    if not relayvsr_engine.models_ready():
        ctx.progress(0, "Downloading RelayVSR models…")
        relayvsr_engine.download_models(log=ctx.log, cancel=ctx.cancel)
    relayvsr_engine.upscale_video(src, dst, o["window"], o["target"], o["quality"], o["deinterlace"],
                                  progress=ctx.progress, log=ctx.log, cancel=ctx.cancel)


def run_shaders(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_shaders.mp4"
    ctx.progress(0, "Starting…")
    shader_engine.upscale_video(
        src, dst, o["preset"], o["outscale"], o["scaler"], o["quality"], o["deinterlace"],
        progress=lambda d, t: ctx.progress(d / t if t else 0, f"{int(100 * d / t) if t else 0}%"),
        log=ctx.log, cancel=ctx.cancel)


def run_seedvr2(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_seedvr2.mp4"
    if not seedvr2_engine.is_setup():
        ctx.progress(0, "Setting up SeedVR2…")
        seedvr2_engine.setup(log=ctx.log, cancel=ctx.cancel)
    if not seedvr2_engine.model_ready(o["model"]):
        ctx.log("The model downloads on first use (it can be several GB).")
    seedvr2_engine.upscale_video(
        src, dst, o["model"], o["resolution"], o["batch"], o["color"], o["tiled"], o["tenbit"],
        o["deinterlace"], progress=ctx.progress, log=ctx.log, cancel=ctx.cancel)


def run_interpolate(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_{o['mult']}x_fps.mp4"
    if not rife_engine.is_setup():
        ctx.progress(0, "Setting up Practical-RIFE…")
        rife_engine.setup(log=ctx.log)
    ctx.progress(0, "Loading model…")
    rife_engine.load_model()
    rife_engine.interpolate_video(src, dst, o["mult"], o["scale"], o["quality"], o["scene"],
                                  progress=_frames(ctx), log=ctx.log, cancel=ctx.cancel,
                                  deinterlace=o["deinterlace"])


def run_deinterlace(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}_deinterlaced.mp4"
    ctx.progress(0, "Starting…")
    deinterlace_engine.deinterlace_video(
        src, dst, o["mode"], o["rate"], o["quality"],
        progress=lambda d, t: ctx.progress(d / t if t else 0, f"{int(100 * d / t) if t else 0}%"),
        log=ctx.log, cancel=ctx.cancel)


def run_combine(src, o, ctx):
    ext = ".mkv" if src.suffix.lower() in (".mkv", ".webm") else ".mp4"
    dst = ctx.outdir / f"{src.stem}_combined{ext}"
    ctx.progress(0, "Starting…")
    combine_engine.combine(
        src, Path(o["audio_path"]), dst, o["mode"], o["length"], o["offset"],
        progress=lambda d, t: ctx.progress(d / t if t else 0, f"{int(100 * d / t) if t else 0}%"),
        log=ctx.log, cancel=ctx.cancel)


def run_audio(src, o, ctx):
    if o["output"] == "video":
        ext = src.suffix.lower() if src.suffix.lower() in (".mp4", ".mkv", ".mov") else ".mp4"
    else:
        ext = "." + o["output"]
    dst = ctx.outdir / f"{src.stem}_audio{ext}"
    audio_engine.process_audio(
        src, dst, o["mode"], atten_db=audio_engine.DENOISE_LEVELS[o["denoise"]], model_key=o["model"],
        steps=o["steps"], progress=ctx.progress, log=ctx.log, cancel=ctx.cancel)


def run_subtitles(src, o, ctx):
    dst = ctx.outdir / f"{src.stem}.{o['format']}"
    subtitle_engine.generate(src, dst, o["model"], o["language"], o["task"], o["hint"], o["embed"],
                             progress=ctx.progress, log=ctx.log, cancel=ctx.cancel)


RUNNERS = {"upscale": run_upscale, "seedvr2": run_seedvr2, "relayvsr": run_relayvsr, "shaders": run_shaders, "interpolate": run_interpolate, "deinterlace": run_deinterlace, "combine": run_combine,
           "audio": run_audio, "subtitles": run_subtitles}


# ---------------------------------------------------------------- manager
class JobManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.jobs = {}                    # id -> dict (insertion ordered)
        self.cancels = {}                 # id -> Event (running/queued only)
        self.cond = threading.Condition(self.lock)
        self.busy = [None] * gpus.count()   # job id running on each GPU slot
        self._last_save = 0.0
        self._load()
        threading.Thread(target=self._dispatch, daemon=True, name="job-dispatcher").start()

    # -- persistence
    def _load(self):
        try:
            data = json.loads(JOBS_FILE.read_text())
        except Exception:
            return
        for j in data:
            if j["status"] in ("queued", "running"):
                j.update(status="error", error="The server restarted while this job was running.",
                         finished=time.time())
            self.jobs[j["id"]] = j

    def _save(self, force=False):
        now = time.time()
        if not force and now - self._last_save < 3:
            return
        self._last_save = now
        with self.lock:
            tmp = JOBS_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(list(self.jobs.values())))
            tmp.replace(JOBS_FILE)

    def _update(self, job, **kw):
        with self.lock:
            if kw.get("progress", 0) > 0 and job.get("t0") is None:
                job["t0"], job["p0"] = time.time(), kw["progress"]
            job.update(kw)
        self._save()

    def _log(self, job, msg):
        with self.lock:
            job["log"].append(msg)
            del job["log"][:-MAX_LOG_LINES]

    # -- public API
    def submit(self, jtype, src_path, options, title=None):
        jid = uuid.uuid4().hex[:12]
        job = {"id": jid, "type": jtype, "src": str(src_path), "title": title or Path(src_path).name,
               "options": options, "status": "queued", "progress": 0.0, "status_text": "Queued",
               "log": [], "outputs": [], "error": None, "created": time.time(), "t0": None, "p0": None,
               "started": None, "finished": None}
        with self.lock:
            self.jobs[jid] = job
            self.cancels[jid] = threading.Event()
        self._save(force=True)
        with self.cond:
            self.cond.notify_all()
        return self.view(job)

    @staticmethod
    def _eta(job, now):
        """Seconds left, from the speed measured since the first unit of work finished.
        None until there are ~5 s of measurements (model loading is excluded)."""
        t0, p0, p = job.get("t0"), job.get("p0"), job["progress"]
        if t0 is None or p <= p0 or now - t0 < 5:
            return None
        return (1 - p) * (now - t0) / (p - p0)

    def view(self, job, with_log=False):
        with self.lock:
            v = {k: v for k, v in job.items() if k not in ("log", "t0", "p0")}
            v["outdir"] = str(OUTPUTS / job["id"])
            now = time.time()
            started = job.get("started")
            v["elapsed"] = (now if job["status"] == "running" else job.get("finished") or now) - started if started else None
            v["eta"] = self._eta(job, now) if job["status"] == "running" else None
            if with_log:
                v["log"] = list(job["log"])
            else:
                v["log_tail"] = job["log"][-1] if job["log"] else ""
            return v

    def list(self):
        with self.lock:
            return [self.view(j) for j in reversed(list(self.jobs.values()))]

    def get(self, jid):
        with self.lock:
            return self.jobs.get(jid)

    def cancel(self, jid):
        with self.lock:
            job, ev = self.jobs.get(jid), self.cancels.get(jid)
            if not job or job["status"] not in ("queued", "running"):
                return False
            ev.set()
            if job["status"] == "queued":
                job.update(status="cancelled", status_text="Cancelled", finished=time.time())
                self.cancels.pop(jid, None)
                self.cond.notify_all()
        self._save(force=True)
        return True

    def delete(self, jid):
        if not re.fullmatch(r"[0-9a-f]{12}", jid):
            return False
        with self.lock:
            job = self.jobs.get(jid)
            if not job or job["status"] in ("queued", "running"):
                return False
            outdir = str(OUTPUTS / jid) + os.sep         # another job may be waiting to use this job's result
            if any(o["status"] in ("queued", "running") and str(o.get("src", "")).startswith(outdir)
                   for o in self.jobs.values()):
                return False
            del self.jobs[jid]
        shutil.rmtree(OUTPUTS / jid, ignore_errors=True)
        self._save(force=True)
        return True

    def disk_usage(self):
        total = 0
        for f in OUTPUTS.rglob("*"):
            if f.is_file():
                total += f.stat().st_size
        return total

    # -- scheduling: one job per GPU slot, so jobs on different GPUs run side by side
    def _pick_slots(self, job):
        """GPU slot(s) this queued job could take right now, or None."""
        free = [i for i, b in enumerate(self.busy) if b is None]
        g = job["options"].get("gpu", "auto")
        if g == "auto":
            return free[:1] or None
        if g == "all":
            return list(range(len(self.busy))) if len(free) == len(self.busy) else None
        return [g] if g < len(self.busy) and self.busy[g] is None else None

    def _dispatch(self):
        with self.cond:
            while True:
                started = False
                for job in list(self.jobs.values()):
                    if job["status"] != "queued":
                        continue
                    slots = self._pick_slots(job)
                    if slots is None:
                        if job["options"].get("gpu") == "all":
                            break               # don't let later jobs starve an all-GPU job
                        continue
                    for i in slots:
                        self.busy[i] = job["id"]
                    job.update(status="running", started=time.time(), status_text="Starting…", gpus=slots)
                    threading.Thread(target=self._run_job, args=(job, slots), daemon=True,
                                     name=f"job-{job['id']}").start()
                    started = True
                if not started:
                    self.cond.wait(timeout=2)

    def _run_job(self, job, slots):
        jid = job["id"]
        ev = self.cancels.get(jid) or threading.Event()
        self._save(force=True)
        outdir = OUTPUTS / jid
        outdir.mkdir(parents=True, exist_ok=True)
        ctx = Ctx(job, self, ev, outdir)
        try:
            with gpus.bind(slots):
                RUNNERS[job["type"]](Path(job["src"]), job["options"], ctx)
            files = [{"name": f.name, "size": f.stat().st_size}
                     for f in sorted(outdir.iterdir()) if f.is_file()]
            self._update(job, status="done", progress=1.0, status_text="Done", outputs=files)
        except common.Cancelled:
            shutil.rmtree(outdir, ignore_errors=True)
            self._update(job, status="cancelled", status_text="Cancelled")
        except Exception as e:  # noqa: BLE001 - surface any engine failure to the UI
            self._log(job, f"ERROR: {e}")
            self._update(job, status="error", error=str(e), status_text="Failed")
        finally:
            self._update(job, finished=time.time())
            self.cancels.pop(jid, None)
            self._save(force=True)
            with self.cond:
                for i in slots:
                    if self.busy[i] == jid:
                        self.busy[i] = None
                self.cond.notify_all()
