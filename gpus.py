"""Which GPUs exist and which one(s) the current job thread owns.

* CUDA machines: one slot per NVIDIA GPU. A job thread is bound to a slot with bind(); in-process
  engines then use that device, and subprocess tools get CUDA_VISIBLE_DEVICES restricted to it.
* Apple Silicon / CPU: a single slot.
* ENHANCER_FAKE_GPUS=N pretends there are N slots (for testing the scheduler without hardware).
"""
import contextlib
import os
import threading

_tl = threading.local()


def _torch():
    import torch
    return torch


def _real_cuda_count():
    try:
        t = _torch()
        return t.cuda.device_count() if t.cuda.is_available() else 0
    except Exception:
        return 0


def fake_count():
    v = os.environ.get("ENHANCER_FAKE_GPUS", "")
    return int(v) if v.isdigit() and int(v) > 0 else 0


def real_cuda():
    """True when slots map to real CUDA devices."""
    return _real_cuda_count() > 0 and not fake_count()


def count():
    return fake_count() or max(1, _real_cuda_count())


def info():
    """[{index, name, mem_gb}] for the UI and the scheduler."""
    out = []
    n = _real_cuda_count()
    for i in range(count()):
        if n and i < n:
            p = _torch().cuda.get_device_properties(i)
            out.append({"index": i, "name": p.name, "mem_gb": round(p.total_memory / 2**30)})
        else:
            from common import gpu_label
            out.append({"index": i, "name": gpu_label(), "mem_gb": None})
    return out


def indices():
    """Slot indices owned by the current thread ([0] when not bound)."""
    return list(getattr(_tl, "indices", [0]))


def current():
    return indices()[0]


@contextlib.contextmanager
def bind(idx):
    """Make the calling thread use GPU slot(s) `idx` (an int or a list of ints)."""
    idx = [idx] if isinstance(idx, int) else list(idx)
    prev = getattr(_tl, "indices", None)
    _tl.indices = idx
    if real_cuda():
        _torch().cuda.set_device(idx[0])          # the CUDA current device is per-thread
    try:
        yield
    finally:
        if prev is None:
            del _tl.indices
        else:
            _tl.indices = prev


def torch_device():
    t = _torch()
    if t.backends.mps.is_available():
        return t.device("mps")
    if t.cuda.is_available():
        return t.device("cuda", current() if real_cuda() else 0)
    return t.device("cpu")


def visible_env(env=None):
    """Environment for a subprocess so it sees only this job's GPU(s)."""
    env = dict(os.environ if env is None else env)
    if real_cuda() and count() > 1:
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in indices())
    return env
