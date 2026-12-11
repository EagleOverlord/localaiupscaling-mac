"""Web interface for the AI video enhancer. Run: python server.py [--host H] [--port P]

Everything under /api requires a login. State lives in ./data (uploads, outputs, job history,
config). The first run generates a password and prints it once.
"""
import argparse
import asyncio
import getpass
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import socket
import time
from pathlib import Path

import paths
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

import audio_engine
import common
import esrgan_engine
import gpus
import jobs as jobs_mod
import relayvsr_engine
import rife_engine
import seedvr2_engine
import shader_engine
import subtitle_engine
import model_manager
import monitor
import updater

HERE = paths.HERE
CONFIG_FILE = paths.DATA_DIR / "config.json"
SESSION_DAYS = 30
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".ts", ".mpg", ".mpeg", ".wmv", ".flv"}
AUDIO_EXT = {".wav", ".flac", ".m4a", ".mp3", ".aac", ".ogg", ".opus"}
MEDIA_EXT = VIDEO_EXT | AUDIO_EXT


# ------------------------------------------------------------------ config/auth
def _hash_pw(password, salt):
    return hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1).hex()


def load_config():
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if CONFIG_FILE.exists():
        return json.loads(CONFIG_FILE.read_text())
    cfg = {"secret": secrets.token_hex(32), "roots": []}
    pw = secrets.token_urlsafe(9)
    set_password(cfg, pw)
    print("\n" + "=" * 60 + f"\n  First run. Your login password is:\n\n      {pw}\n\n"
          "  (change it any time with: python server.py --set-password)\n" + "=" * 60 + "\n", flush=True)
    return cfg


def save_config(cfg):
    CONFIG_FILE.write_text(json.dumps(cfg, indent=2))
    CONFIG_FILE.chmod(0o600)


def set_password(cfg, password):
    salt = secrets.token_hex(16)
    cfg["pw_salt"], cfg["pw_hash"] = salt, _hash_pw(password, salt)
    save_config(cfg)


CFG = None
JOBS = None
fail_log = {}      # ip -> [timestamps of recent failed logins]


def _sign(expiry):
    return hmac.new(bytes.fromhex(CFG["secret"]), str(expiry).encode(), hashlib.sha256).hexdigest()


def make_token():
    exp = int(time.time()) + SESSION_DAYS * 86400
    return f"{exp}.{_sign(exp)}"


def valid_token(tok):
    try:
        exp, sig = tok.split(".", 1)
        return int(exp) > time.time() and hmac.compare_digest(sig, _sign(int(exp)))
    except Exception:
        return False


def require_auth(request: Request):
    if not valid_token(request.cookies.get("session", "")):
        raise HTTPException(401, "Login required")


app = FastAPI(title="AI Video Enhancer", docs_url=None, redoc_url=None, openapi_url=None)
api = Depends(require_auth)


@app.post("/api/login")
async def login(request: Request, response: Response):
    ip = request.client.host if request.client else "?"
    now = time.time()
    recent = [t for t in fail_log.get(ip, []) if now - t < 300]
    fail_log[ip] = recent
    if len(recent) >= 5:
        raise HTTPException(429, "Too many failed attempts. Try again in a few minutes.")
    try:
        pw = str((await request.json()).get("password", ""))
    except Exception:
        pw = ""
    ok = hmac.compare_digest(_hash_pw(pw, CFG["pw_salt"]), CFG["pw_hash"])
    if not ok:
        fail_log[ip].append(now)
        await asyncio.sleep(1)
        raise HTTPException(401, "Wrong password")
    secure = request.url.scheme == "https" or request.headers.get("x-forwarded-proto") == "https"
    response.set_cookie("session", make_token(), max_age=SESSION_DAYS * 86400, httponly=True,
                        samesite="strict", secure=secure)
    return {"ok": True}


@app.post("/api/logout")
def logout(response: Response):
    response.delete_cookie("session")
    return {"ok": True}


@app.get("/api/me")
def me(_=api):
    return {"ok": True}


# ------------------------------------------------------------------ file access
def roots():
    out = [{"label": "Uploads", "path": jobs_mod.UPLOADS}, {"label": "Results", "path": jobs_mod.OUTPUTS}]
    lib = HERE / "library"
    lib.mkdir(exist_ok=True)
    out.append({"label": "Library (drop files here on the Mac)", "path": lib})
    default = next((p for p in (Path.home() / "Movies", Path.home() / "Videos") if p.is_dir()), None)
    extra = [Path(p) for p in CFG.get("roots", [])] or ([default] if default else [])
    out += [{"label": p.name or str(p), "path": p} for p in extra if p.is_dir()]
    return [{"label": r["label"], "path": r["path"].resolve()} for r in out]


def safe_path(p, must_exist=True):
    """Resolve p and make sure it lies inside a configured root (blocks ../ and symlink escapes)."""
    try:
        rp = Path(p).expanduser().resolve()
    except Exception:
        raise HTTPException(400, "Bad path")
    if not any(rp == r["path"] or r["path"] in rp.parents for r in roots()):
        raise HTTPException(403, "That location isn't available.")
    if must_exist and not rp.exists():
        raise HTTPException(404, "Not found")
    return rp


@app.get("/api/files")
def list_files(path: str = "", _=api):
    if not path:
        return {"path": "", "parent": None,
                "entries": [{"name": r["label"], "path": str(r["path"]), "dir": True} for r in roots()]}
    d = safe_path(path)
    if not d.is_dir():
        raise HTTPException(400, "Not a folder")
    entries = []
    for f in sorted(d.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower())):
        if f.name.startswith("."):
            continue
        try:
            if f.is_dir():
                entries.append({"name": f.name, "path": str(f), "dir": True})
            elif f.suffix.lower() in MEDIA_EXT:
                st = f.stat()
                entries.append({"name": f.name, "path": str(f), "dir": False,
                                "size": st.st_size, "mtime": st.st_mtime})
        except OSError:
            continue
    is_root = any(d == r["path"] for r in roots())
    return {"path": str(d), "parent": "" if is_root else str(d.parent), "entries": entries}


@app.put("/api/upload")
async def upload(request: Request, name: str, _=api):
    base = re.sub(r"[^\w.\- ()]+", "_", Path(name).name).strip(". ") or "upload"
    if Path(base).suffix.lower() not in MEDIA_EXT:
        raise HTTPException(400, "Unsupported file type.")
    size = int(request.headers.get("content-length", 0))
    if size and size > shutil.disk_usage(jobs_mod.UPLOADS).free - 2 * 1024 ** 3:
        raise HTTPException(507, "Not enough free disk space on the server.")
    dest = jobs_mod.UPLOADS / base
    if dest.exists():
        dest = jobs_mod.UPLOADS / f"{int(time.time())}_{base}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                await run_in_threadpool(f.write, chunk)
        tmp.replace(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"path": str(dest), "name": dest.name}


@app.delete("/api/files")
def delete_file(path: str, _=api):
    f = safe_path(path)
    if jobs_mod.UPLOADS.resolve() not in f.parents:
        raise HTTPException(403, "Only uploaded files can be deleted here.")
    f.unlink()
    return {"ok": True}


@app.get("/api/probe")
def probe(path: str, _=api):
    f = safe_path(path)
    if not f.is_file():
        raise HTTPException(400, "Not a file")
    out = {"name": f.name, "size": f.stat().st_size, "kind": "audio", "video": None, "audio": None}
    try:
        if audio_engine.has_video(f):
            out["kind"], out["video"] = "video", common.probe(f)
        try:
            out["audio"] = audio_engine.audio_info(f)
        except RuntimeError:
            pass
    except Exception as e:  # unreadable/corrupt media
        raise HTTPException(400, f"Could not read this file: {e}")
    if out["video"] is None and out["audio"] is None:
        raise HTTPException(400, "No video or audio found in this file.")
    return out


# ------------------------------------------------------------------ options/status
@app.get("/api/options")
def options(_=api):
    return {
        "gpus": gpus.info(),
        "upscale": {
            "models": [{"id": k, "desc": v[3], "ready": esrgan_engine.model_ready(k)}
                       for k, v in esrgan_engine.MODELS.items()],
            "outscales": [2, 3, 4], "tiles": [0, 128, 256, 512], "default_tile": esrgan_engine.default_tile()},
        "relayvsr": {"supported": relayvsr_engine.supported(), "ready": relayvsr_engine.is_setup(),
                     "models_ready": relayvsr_engine.models_ready(), "windows": list(relayvsr_engine.WINDOWS),
                     "targets": list(relayvsr_engine.TARGETS)},
        "shaders": {**{k: v for k, v in shader_engine.status().items() if k != "ffmpeg"},
                    "presets": [{"id": k, "desc": v[1]} for k, v in shader_engine.PRESETS.items()],
                    "outscales": list(shader_engine.OUTSCALES), "scalers": list(shader_engine.SCALERS)},
        "seedvr2": {
            "ready": seedvr2_engine.is_setup(),
            "models": [{"id": k, "size": v[1], "ready": seedvr2_engine.model_ready(k)}
                       for k, v in seedvr2_engine.MODELS.items()],
            "resolutions": list(seedvr2_engine.RESOLUTIONS), "batches": list(seedvr2_engine.BATCHES),
            "colors": list(seedvr2_engine.COLORS), "default_model": seedvr2_engine.default_model(),
            "default_batch": seedvr2_engine.default_batch(), "memory_gb": round(seedvr2_engine.memory_gb())},
        "interpolate": {"ready": rife_engine.is_setup(), "mults": [2, 3, 4], "scales": [1.0, 0.5, 0.25]},
        "audio": {
            "modes": [{"id": v, "label": k} for k, v in audio_engine.MODES.items()],
            "denoise": list(audio_engine.DENOISE_LEVELS),
            "models": [{"id": v, "label": k, "ready": audio_engine.audiosr_model_cached(v)}
                       for k, v in audio_engine.AS_MODELS.items()],
            "steps": [25, 50, 100],
            "audiosr_env": audio_engine.audiosr_env_ready(),
            "deepfilter": audio_engine.deepfilter_ready()},
        "subtitles": {
            "models": [{"id": k, "size": v[1], "ready": subtitle_engine.model_cached(v[0])}
                       for k, v in subtitle_engine.MODELS.items()],
            "languages": [{"id": v, "label": k} for k, v in subtitle_engine.LANGUAGES.items()]},
    }


@app.get("/api/status")
def status(_=api):
    du = shutil.disk_usage(paths.DATA_DIR)
    return {"device": str(esrgan_engine.get_device()), "gpu": common.gpu_label(), "host": socket.gethostname(),
            "disk_free": du.free, "outputs_size": JOBS.disk_usage(),
            "queued": sum(j["status"] == "queued" for j in JOBS.list()),
            "running": sum(j["status"] == "running" for j in JOBS.list())}


# ------------------------------------------------------------------ system stats
@app.get("/api/stats")
def stats(_=api):
    return monitor.get()


# ------------------------------------------------------------------ update
@app.get("/api/update")
async def update_check(_=api):
    return await run_in_threadpool(updater.check)


@app.post("/api/update")
async def update_apply(_=api):
    if any(j["status"] in ("queued", "running") for j in JOBS.list()):
        raise HTTPException(409, "Jobs are queued or running. Wait for them to finish (or cancel them) first.")
    try:
        res = await run_in_threadpool(updater.apply)
    except RuntimeError as e:
        raise HTTPException(400, str(e))
    updater.restart_soon()
    return res


# ------------------------------------------------------------------ model manager
@app.get("/api/models")
async def models_list(_=api):
    return await run_in_threadpool(model_manager.listing)


@app.post("/api/models/{mid:path}/download")
async def models_download(mid: str, _=api):
    try:
        model_manager.start_download(mid)
    except KeyError:
        raise HTTPException(404, "Unknown model.")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True}


@app.post("/api/models/{mid:path}/delete")
async def models_delete(mid: str, _=api):
    if any(j["status"] in ("queued", "running") for j in JOBS.list()):
        raise HTTPException(409, "Jobs are queued or running. Wait for them to finish (or cancel them) first.")
    try:
        freed = await run_in_threadpool(model_manager.delete, mid)
    except KeyError:
        raise HTTPException(404, "Unknown model.")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"ok": True, "freed": freed}


@app.get("/api/uploads")
async def uploads_list(_=api):
    return await run_in_threadpool(model_manager.uploads_listing)


@app.post("/api/uploads/delete")
async def uploads_delete(request: Request, _=api):
    body = await request.json()
    names = [str(n) for n in body.get("names", [])] if isinstance(body, dict) else []
    if body.get("all"):
        names = [r["name"] for r in model_manager.uploads_listing()["uploads"]]
    with JOBS.lock:
        active = [dict(j) for j in JOBS.jobs.values() if j["status"] in ("queued", "running")]
    freed, kept = await run_in_threadpool(model_manager.delete_uploads, names, active)
    return {"ok": True, "freed": freed, "kept": kept}


# ------------------------------------------------------------------ jobs
@app.get("/api/jobs")
def list_jobs(_=api):
    return JOBS.list()


@app.post("/api/jobs")
async def create_job(request: Request, _=api):
    body = await request.json()
    src = safe_path(body.get("path", ""))
    if not src.is_file():
        raise HTTPException(400, "Choose a file first.")
    info = await run_in_threadpool(probe, str(src), None)
    options = dict(body.get("options") or {})
    if body.get("type") == "combine":
        asrc = safe_path(options.get("audio_path", ""))
        if not asrc.is_file():
            raise HTTPException(400, "Choose the audio file to add.")
        ainfo = await run_in_threadpool(probe, str(asrc), None)
        if not ainfo["audio"]:
            raise HTTPException(400, "The chosen audio file has no audio in it.")
        options["audio_path"] = str(asrc)
    try:
        opts = jobs_mod.validate(body.get("type"), options, info["kind"])
    except jobs_mod.OptionError as e:
        raise HTTPException(400, str(e))
    return JOBS.submit(body["type"], src, opts)


def _job(jid):
    j = JOBS.get(jid)
    if not j:
        raise HTTPException(404, "No such job")
    return j


@app.get("/api/jobs/{jid}")
def get_job(jid: str, _=api):
    return JOBS.view(_job(jid), with_log=True)


@app.post("/api/jobs/{jid}/cancel")
def cancel_job(jid: str, _=api):
    _job(jid)
    return {"ok": JOBS.cancel(jid)}


@app.post("/api/jobs/{jid}/retry")
def retry_job(jid: str, _=api):
    j = _job(jid)
    if j["status"] in ("queued", "running"):
        raise HTTPException(400, "Already in progress")
    src = Path(j["src"])
    if not src.exists():
        raise HTTPException(410, "The source file no longer exists.")
    return JOBS.submit(j["type"], src, j["options"], j["title"])


@app.delete("/api/jobs/{jid}")
def delete_job(jid: str, _=api):
    _job(jid)
    if not JOBS.delete(jid):
        raise HTTPException(400, "Can't delete a job that is queued or running, or whose result another "
                                 "queued job is using. Cancel or wait for it first.")
    return {"ok": True}


@app.get("/api/jobs/{jid}/files/{name}")
def download(jid: str, name: str, _=api):
    j = _job(jid)
    if name not in [o["name"] for o in j["outputs"]]:
        raise HTTPException(404, "No such file")
    return FileResponse(jobs_mod.OUTPUTS / jid / name, filename=name)


@app.exception_handler(HTTPException)
async def http_exc(_, exc):
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


app.mount("/", StaticFiles(directory=HERE / "static", html=True), name="static")


# ------------------------------------------------------------------ main
def main():
    global CFG, JOBS
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0", help="0.0.0.0 = reachable from other machines")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--set-password", action="store_true")
    a = ap.parse_args()
    CFG = load_config()
    if a.set_password:
        pw = getpass.getpass("New password: ")
        if len(pw) < 8 or pw != getpass.getpass("Repeat: "):
            raise SystemExit("Passwords must match and be at least 8 characters.")
        set_password(CFG, pw)
        print("Password updated.")
        return
    JOBS = jobs_mod.JobManager()
    import uvicorn
    print(f"Serving on http://{socket.gethostname()}:{a.port}  (bound to {a.host})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
