"""In-app updates: fast-forward the git checkout to origin/main, then restart the server."""
import os
import subprocess
import sys
import threading
import time

import paths

HERE = paths.HERE
BRANCH = "origin main"
_lock = threading.Lock()


def _git(*args, timeout=60):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    r = subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True,
                       timeout=timeout, env=env)
    return r.returncode, (r.stdout or "").strip(), (r.stderr or "").strip()


def check():
    """Fetch and compare. Never changes the working tree."""
    out = {"available": False, "can_update": False, "behind": 0, "commits": [], "reason": ""}
    try:
        if not (HERE / ".git").exists():
            out["reason"] = "Not a git checkout (installed from a zip?), so it can't self-update."
            return out
        rc, cur, _ = _git("rev-parse", "--short", "HEAD")
        out["current"] = cur if rc == 0 else "?"
        rc, _, err = _git("fetch", "--quiet", "origin", "main", timeout=60)
        if rc != 0:
            out["reason"] = "Couldn't reach GitHub: " + (err.splitlines()[-1] if err else "fetch failed")
            return out
        rc, n, _ = _git("rev-list", "--count", "HEAD..FETCH_HEAD")
        out["behind"] = int(n) if rc == 0 and n.isdigit() else 0
        rc, latest, _ = _git("rev-parse", "--short", "FETCH_HEAD")
        out["latest"] = latest
        if out["behind"]:
            _, log, _ = _git("log", "--format=%s", "-n", "10", "HEAD..FETCH_HEAD")
            out["commits"] = log.splitlines()
            out["available"] = True
            rc, dirty, _ = _git("status", "--porcelain", "--untracked-files=no")
            rc2, ahead, _ = _git("rev-list", "--count", "FETCH_HEAD..HEAD")
            if dirty:
                out["reason"] = "Local changes to program files would be overwritten; update by hand."
            elif ahead.isdigit() and int(ahead) > 0:
                out["reason"] = "This copy has local commits that aren't on GitHub; update by hand."
            else:
                out["can_update"] = True
    except FileNotFoundError:
        out["reason"] = "git isn't installed on this machine."
    except subprocess.TimeoutExpired:
        out["reason"] = "Timed out contacting GitHub."
    return out


def apply():
    """Pull, install changed dependencies, and restart. Returns a summary dict."""
    if not _lock.acquire(blocking=False):
        raise RuntimeError("An update is already in progress.")
    try:
        info = check()
        if not info["can_update"]:
            raise RuntimeError(info["reason"] or "Already up to date.")
        _, old, _ = _git("rev-parse", "HEAD")
        rc, _, err = _git("merge", "--ff-only", "FETCH_HEAD")
        if rc != 0:
            raise RuntimeError("git couldn't fast-forward: " + (err.splitlines()[-1] if err else "error"))
        _, changed, _ = _git("diff", "--name-only", old, "HEAD")
        changed = changed.splitlines()
        notes = []
        if "requirements.txt" in changed:
            r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
                               cwd=HERE, capture_output=True, text=True, timeout=900)
            if r.returncode != 0:
                notes.append("pip install failed: " + (r.stderr.strip().splitlines() or ["?"])[-1])
            else:
                notes.append("Dependencies updated.")
        if "setup_audio.sh" in changed:
            notes.append("Audio setup changed; re-run ./setup_audio.sh if audio extension misbehaves.")
        _, new, _ = _git("rev-parse", "--short", "HEAD")
        return {"to": new, "notes": notes}
    finally:
        _lock.release()


def restart_soon(delay=1.0):
    """Re-exec this process (same PID, so launchd keeps supervising it)."""
    def go():
        time.sleep(delay)
        os.execv(sys.executable, [sys.executable, *sys.argv])
    threading.Thread(target=go, daemon=True).start()
