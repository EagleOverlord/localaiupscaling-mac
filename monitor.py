"""Live CPU / RAM / GPU usage and temperatures for the header display.

Sampled in a background thread, but only while the browser is polling (so an idle server does
no work). Everything degrades to None when a sensor isn't available:
  * macOS: CPU/RAM via psutil; GPU load via ioreg (no root needed); temperatures only if the
    optional `macmon` tool is installed (brew install macmon), because Apple doesn't expose
    them without root otherwise.
  * Linux: CPU/RAM via psutil; CPU temperature from the kernel sensors; NVIDIA GPU load,
    temperature and memory from nvidia-smi.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import psutil

POLL_INTERVAL = 2.0
IDLE_AFTER = 20.0        # stop sampling if nobody asked for this long

_lock = threading.Lock()
_latest = {}
_last_request = 0.0
_thread = None


def _run(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


# ------------------------------------------------------------------ macOS
def _mac_gpu():
    out = _run(["ioreg", "-r", "-d", "1", "-w", "0", "-c", "IOAccelerator"])
    m = re.search(r'"Device Utilization %"\s*=\s*(\d+)', out)
    name = None
    n = re.search(r'"model"\s*=\s*"([^"]+)"', out)
    if n:
        name = n.group(1)
    return {"name": name or "Apple GPU", "pct": int(m.group(1)) if m else None,
            "temp": None, "mem_used": None, "mem_total": None}


def _mac_temps():
    """(cpu_temp, gpu_temp) from macmon if it's installed, else (None, None)."""
    exe = shutil.which("macmon") or next(
        (p for p in ("/opt/homebrew/bin/macmon", "/usr/local/bin/macmon") if os.path.exists(p)), None)
    if not exe:
        return None, None
    out = _run([exe, "pipe", "-s", "1", "-i", "500"], timeout=8)
    for line in reversed(out.strip().splitlines()):
        try:
            t = json.loads(line).get("temp", {})
            return t.get("cpu_temp_avg"), t.get("gpu_temp_avg")
        except Exception:
            continue
    return None, None


# ------------------------------------------------------------------ Linux
def _linux_cpu_temp():
    try:
        temps = psutil.sensors_temperatures()
    except Exception:
        return None
    for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "cpu-thermal", "acpitz"):
        vals = [s.current for s in temps.get(key, []) if s.current]
        if vals:
            return max(vals)
    return None


def _nvidia():
    """One dict per NVIDIA GPU (empty list when there is no nvidia-smi)."""
    if not shutil.which("nvidia-smi"):
        return []
    out = _run(["nvidia-smi", "--query-gpu=name,utilization.gpu,temperature.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits"])

    def num(s):
        try:
            return float(s)
        except ValueError:
            return None
    gpus = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        mu, mt = num(parts[3]), num(parts[4])
        gpus.append({"name": parts[0], "pct": num(parts[1]), "temp": num(parts[2]),
                     "mem_used": mu * 2**20 if mu is not None else None,
                     "mem_total": mt * 2**20 if mt is not None else None})
    return gpus


# ------------------------------------------------------------------ sampling
def _sample():
    vm = psutil.virtual_memory()
    snap = {"cpu": {"pct": psutil.cpu_percent(interval=None), "temp": None, "cores": psutil.cpu_count()},
            "ram": {"used": vm.total - vm.available, "total": vm.total, "pct": vm.percent},
            "gpu": None, "notes": []}
    if sys.platform == "darwin":
        snap["gpu"] = _mac_gpu()
        snap["gpus"] = [snap["gpu"]]
        cpu_t, gpu_t = _mac_temps()
        snap["cpu"]["temp"] = cpu_t
        snap["gpu"]["temp"] = gpu_t
        if cpu_t is None:
            snap["notes"].append("Temperatures need macmon: brew install macmon")
    else:
        snap["cpu"]["temp"] = _linux_cpu_temp()
        snap["gpus"] = _nvidia()
        snap["gpu"] = snap["gpus"][0] if snap["gpus"] else None
    snap["time"] = time.time()
    return snap


def _loop():
    global _latest, _thread
    psutil.cpu_percent(interval=None)        # prime: the first reading is meaningless
    time.sleep(0.5)
    while time.time() - _last_request < IDLE_AFTER:
        t0 = time.time()
        try:
            snap = _sample()
            with _lock:
                _latest = snap
        except Exception as e:               # never let monitoring kill anything
            with _lock:
                _latest = dict(_latest, error=str(e))
        time.sleep(max(0.2, POLL_INTERVAL - (time.time() - t0)))
    with _lock:
        _thread = None


def get():
    """Latest snapshot ({} for the very first call while the first sample is taken)."""
    global _last_request, _thread
    _last_request = time.time()
    with _lock:
        if _thread is None or not _thread.is_alive():
            _thread = threading.Thread(target=_loop, daemon=True)
            _thread.start()
        first = not _latest
    if first:                                 # very first call: wait for the first sample
        for _ in range(20):
            time.sleep(0.1)
            with _lock:
                if _latest:
                    break
    with _lock:
        return dict(_latest)
