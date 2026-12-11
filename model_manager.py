"""Model manager: list everything the app has downloaded, with sizes, and delete or (re)download it.

Every entry is built here from the engines' own tables; the browser only ever sends an entry id, never a
path, and deletion is limited to paths inside the program folder.
"""
import shutil
import threading
import time
from pathlib import Path

import audio_engine
import esrgan_engine
import paths
import relayvsr_engine
import rife_engine
import seedvr2_engine
import shader_engine
import subtitle_engine

HERE = paths.HERE
_lock = threading.Lock()
_state = {}            # id -> {"running": bool, "error": str|None}
_size_cache = {}       # path -> (time, bytes)


# ------------------------------------------------------------------ sizes
def _size(path):
    now = time.time()
    hit = _size_cache.get(path)
    if hit and now - hit[0] < 15:
        return hit[1]
    total = 0
    try:
        if path.is_file() or path.is_symlink():
            total = path.stat().st_size
        elif path.is_dir():
            for p in path.rglob("*"):
                try:
                    if p.is_file() and not p.is_symlink():
                        total += p.stat().st_size
                except OSError:
                    pass
    except OSError:
        pass
    _size_cache[path] = (now, total)
    return total


def _hf_dir(repo):
    return paths.HF_HUB / f"models--{repo.replace('/', '--')}"


def _hf_download(repo, filename=None):
    def run(log, cancel):
        from huggingface_hub import hf_hub_download, snapshot_download
        log(f"Downloading {repo}…")
        if filename:
            hf_hub_download(repo, filename)
        else:
            snapshot_download(repo)
    return run


# ------------------------------------------------------------------ registry
def _entries():
    """-> list of dicts: id, group, label, note, paths (what delete removes), installed, download (fn|None)."""
    out = []

    def add(id_, group, label, note, pths, installed, download=None):
        out.append({"id": id_, "group": group, "label": label, "note": note, "paths": pths,
                    "installed": installed, "download": download})

    for name, (fname, _url, _arch, desc) in esrgan_engine.MODELS.items():
        add("esrgan:" + fname, "Upscale: Real-ESRGAN", name, desc, [esrgan_engine.MODEL_DIR / fname],
            esrgan_engine.model_ready(name),
            lambda log, cancel, n=name: esrgan_engine.download_model(n, log, cancel))

    add("rife", "Frame rate", "RIFE v4.26 (frame interpolation)", "Code and weights; about 25 MB.",
        [rife_engine.RIFE_DIR], rife_engine.is_setup(), lambda log, cancel: rife_engine.setup(log))

    for label, (fname, gb) in seedvr2_engine.MODELS.items():
        add("seedvr2:" + fname, "Upscale: SeedVR2", "SeedVR2 " + label, f"About {gb} GB. Downloads automatically the first time a job uses it.",
            [seedvr2_engine.MODEL_DIR / fname], (seedvr2_engine.MODEL_DIR / fname).exists())
    add("seedvr2:vae", "Upscale: SeedVR2", "SeedVR2 VAE (needed by every SeedVR2 model)", "Downloads automatically with the first SeedVR2 job.",
        [seedvr2_engine.MODEL_DIR / seedvr2_engine.VAE_FILE], (seedvr2_engine.MODEL_DIR / seedvr2_engine.VAE_FILE).exists())
    add("seedvr2:env", "Upscale: SeedVR2", "SeedVR2 program and Python environment",
        "Reinstalled automatically by the next SeedVR2 job.",
        [seedvr2_engine.REPO_DIR, seedvr2_engine.VENV], seedvr2_engine.is_setup(),
        lambda log, cancel: seedvr2_engine.setup(log, cancel))

    add("ffmpeg-placebo", "Upscale: GLSL shaders", "ffmpeg with libplacebo (runs the shaders)",
        "Installed with Homebrew on a Mac (ffmpeg-full, keg-only; your normal ffmpeg is untouched), or apt on Linux if the server is root.",
        [], shader_engine.supported(), lambda log, cancel: shader_engine.install(log, cancel))
    def get_shaders(log, cancel):
        for label in shader_engine.PRESETS:
            shader_engine.build_shader(label, log)

    add("shaders", "Upscale: GLSL shaders", "Anime4K and FSRCNNX shaders (all presets)", "About 3 MB. Needs an ffmpeg with libplacebo to run.",
        [shader_engine.SHADER_DIR], all(shader_engine.shader_files_ready(k) for k in shader_engine.PRESETS), get_shaders)

    if relayvsr_engine.supported() or relayvsr_engine.MODEL_DIR.exists() or relayvsr_engine.VENV.exists():
        add("relayvsr:models", "Upscale: RelayVSR", "RelayVSR models", "About 10 GB.",
            [relayvsr_engine.MODEL_DIR], relayvsr_engine.models_ready(),
            lambda log, cancel: relayvsr_engine.download_models(log, cancel) if relayvsr_engine.supported() else
            (_ for _ in ()).throw(RuntimeError("RelayVSR needs Linux with an NVIDIA GPU.")))
        add("relayvsr:env", "Upscale: RelayVSR", "RelayVSR program and Python environment",
            "About 3 GB. Reinstalled automatically by the next RelayVSR job.",
            [relayvsr_engine.REPO_DIR, relayvsr_engine.VENV], relayvsr_engine.is_setup(),
            lambda log, cancel: relayvsr_engine.setup(log, cancel) if relayvsr_engine.supported() else
            (_ for _ in ()).throw(RuntimeError("RelayVSR needs Linux with an NVIDIA GPU.")))

    for label, key in audio_engine.AS_MODELS.items():
        repo = "haoheliu/audiosr_" + key
        add("audiosr:" + key, "Audio", f"AudioSR: {label}", "About 6 GB.", [_hf_dir(repo)],
            audio_engine.audiosr_model_cached(key), _hf_download(repo, "pytorch_model.bin"))
    add("audiosr:env", "Audio", "AudioSR Python environment", "Recreate it with ./setup_audio.sh.",
        [HERE / ".venv-audiosr"], audio_engine.audiosr_env_ready())
    add("deepfilter", "Audio", "DeepFilterNet (noise removal)", "About 28 MB.",
        [audio_engine.DF_BIN], audio_engine.DF_BIN.exists(), lambda log, cancel: audio_engine.ensure_deepfilter(log))

    for label, (repo, size) in subtitle_engine.MODELS.items():
        add("whisper:" + repo, "Subtitles", f"Whisper {label}", f"{size}.", [_hf_dir(repo)],
            subtitle_engine.model_cached(repo), _hf_download(repo))
    return out


def _find(id_):
    return next((e for e in _entries() if e["id"] == id_), None)


# ------------------------------------------------------------------ public API
def listing():
    rows = []
    for e in _entries():
        st = _state.get(e["id"], {})
        running = bool(st.get("running"))
        size = sum(_size(p) for p in e["paths"])
        rows.append({"id": e["id"], "group": e["group"], "label": e["label"], "note": e["note"],
                     "installed": e["installed"], "bytes": size, "downloading": running,
                     "error": st.get("error"), "can_download": e["download"] is not None,
                     "can_delete": bool(e["paths"])})
    total = sum(r["bytes"] for r in rows)
    free = shutil.disk_usage(paths.MODELS_DIR if paths.MODELS_DIR.exists() else HERE).free
    return {"models": rows, "total_bytes": total, "free_bytes": free}


def start_download(id_):
    e = _find(id_)
    if e is None:
        raise KeyError(id_)
    if e["download"] is None:
        raise ValueError("This item is downloaded automatically the first time a job needs it.")
    with _lock:
        if _state.get(id_, {}).get("running"):
            raise ValueError("Already downloading.")
        _state[id_] = {"running": True, "error": None}

    def work():
        try:
            e["download"](lambda *a: None, threading.Event())
            _state[id_] = {"running": False, "error": None}
        except Exception as ex:
            _state[id_] = {"running": False, "error": str(ex)[:300]}
        _size_cache.clear()

    threading.Thread(target=work, daemon=True).start()


def delete(id_):
    e = _find(id_)
    if e is None:
        raise KeyError(id_)
    if _state.get(id_, {}).get("running"):
        raise ValueError("It is downloading right now.")
    freed = 0
    for p in e["paths"]:
        p = Path(p)
        try:
            p.resolve().relative_to(HERE)            # never delete outside the program folder
        except ValueError:
            raise ValueError("Refusing to delete a path outside the program folder.")
        if p.resolve() == HERE or not (p.exists() or p.is_symlink()):
            continue
        freed += _size(p)
        if p.is_dir() and not p.is_symlink():
            shutil.rmtree(p)
        else:
            p.unlink()
    _state.pop(id_, None)
    _size_cache.clear()
    esrgan_engine._cache.clear()                     # release the in-memory copy of any deleted model
    return freed


# ------------------------------------------------------------------ uploads
def _uploads_dir():
    import jobs
    return jobs.UPLOADS


def uploads_listing():
    d = _uploads_dir()
    rows = []
    for p in sorted(d.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True) if d.exists() else []:
        if p.is_file() and not p.is_symlink() and p.suffix != ".part":
            st = p.stat()
            rows.append({"name": p.name, "bytes": st.st_size, "modified": st.st_mtime})
    return {"uploads": rows, "total_bytes": sum(r["bytes"] for r in rows)}


def _in_use(active_jobs):
    """Paths that queued or running jobs still need (their source, and any extra file in their options)."""
    used = set()
    for j in active_jobs:
        vals = [j.get("src")] + [v for v in (j.get("options") or {}).values() if isinstance(v, str)]
        for v in vals:
            try:
                if v:
                    used.add(Path(v).resolve())
            except OSError:
                pass
    return used


def delete_uploads(names, active_jobs):
    """Delete uploaded files by name. Files a queued or running job needs are kept. -> (freed, kept)."""
    d = _uploads_dir().resolve()
    used = _in_use(active_jobs)
    freed, kept = 0, []
    for name in names:
        p = (d / Path(name).name)                         # basename only: no folders, no ../
        if p.parent.resolve() != d or p.is_symlink() or not p.is_file():
            continue
        if p.resolve() in used:
            kept.append(p.name)
            continue
        freed += p.stat().st_size
        p.unlink()
    return freed, kept
