"""Real-ESRGAN video upscaling engine (Apple Silicon / MPS friendly).

The network architectures are re-implemented here (they are small) so we don't
depend on the `basicsr` / `realesrgan` pip packages, which break with recent PyTorch.
"""
import os
import threading
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import gpus  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from common import urlopen as _urlopen  # noqa: E402
from common import AsyncWriter, deinterlace_filter, prefetch  # noqa: E402
from common import (Cancelled, open_reader, open_writer, probe, video_encoder_args,  # noqa: E402,F401
                    write_frame)

HERE = Path(__file__).resolve().parent
from paths import MODELS_DIR as MODEL_DIR  # noqa: E402
BASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/"

# name -> (file, url, arch, description)
MODELS = {
    "General (RealESRGAN_x4plus)": (
        "RealESRGAN_x4plus.pth", BASE + "v0.1.0/RealESRGAN_x4plus.pth", ("rrdb", 23),
        "Best quality for real-life footage. Slowest."),
    "General 2× (RealESRGAN_x2plus)": (
        "RealESRGAN_x2plus.pth", BASE + "v0.2.1/RealESRGAN_x2plus.pth", ("rrdb_x2", 23),
        "Native 2× (sharper than resizing a 4× result down). Same speed class as General."),
    "Anime (x4plus_anime_6B)": (
        "RealESRGAN_x4plus_anime_6B.pth", BASE + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        ("rrdb", 6), "Anime / illustration, high quality."),
    "Anime video (animevideov3)": (
        "realesr-animevideov3.pth", BASE + "v0.2.5.0/realesr-animevideov3.pth", ("compact", 16),
        "Anime video, very fast, small model."),
    "General compact (realesr-general-x4v3)": (
        "realesr-general-x4v3.pth", BASE + "v0.2.5.0/realesr-general-x4v3.pth", ("compact", 32),
        "Real-life footage, much faster than General, a bit less detailed. Good for noisy or compressed video."),
}


# ------------------------------------------------------------- architectures
class ResidualDenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf, gc=32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(nf, gc)
        self.rdb2 = ResidualDenseBlock(nf, gc)
        self.rdb3 = ResidualDenseBlock(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    """RRDBNet: x4 (RealESRGAN_x4plus, anime_6B) or x2 (RealESRGAN_x2plus, which pixel-unshuffles its input)."""

    def __init__(self, num_block=23, nf=64, gc=32, scale=4):
        super().__init__()
        self.scale = scale
        self.conv_first = nn.Conv2d(12 if scale == 2 else 3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        h, w = x.shape[-2:]
        if self.scale == 2:
            if h % 2 or w % 2:                                  # pixel-unshuffle needs even sides
                x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
            x = F.pixel_unshuffle(x, 2)
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        out = self.conv_last(self.lrelu(self.conv_hr(feat)))
        return out[:, :, :h * self.scale, :w * self.scale]


class SRVGGNetCompact(nn.Module):
    """Compact VGG-style net used by realesr-animevideov3 (x4)."""

    def __init__(self, num_conv=16, nf=64, upscale=4):
        super().__init__()
        self.upscale = self.scale = upscale
        body = [nn.Conv2d(3, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        for _ in range(num_conv):
            body += [nn.Conv2d(nf, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        body.append(nn.Conv2d(nf, 3 * upscale * upscale, 3, 1, 1))
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


# ---------------------------------------------------------------- model mgmt
_cache = {}


def get_device():
    return gpus.torch_device()


def model_ready(name):
    return (MODEL_DIR / MODELS[name][0]).exists()


def download_model(name, log=print, cancel=None):
    fname, url, _, _ = MODELS[name]
    MODEL_DIR.mkdir(exist_ok=True)
    dest = MODEL_DIR / fname
    if dest.exists():
        return dest
    tmp = dest.with_suffix(".part")
    log(f"Downloading {fname}…")
    with _urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        got, last = 0, -1
        while True:
            if cancel is not None and cancel.is_set():
                f.close()
                tmp.unlink(missing_ok=True)
                raise Cancelled()
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            pct = int(100 * got / total) if total else 0
            if pct // 25 != last:
                last = pct // 25
                log(f"  {got / 1e6:.0f} / {total / 1e6:.0f} MB")
    tmp.rename(dest)
    return dest


def load_model(name, log=print, cancel=None):
    key = (name, gpus.current())              # one copy per GPU
    if key in _cache:
        return _cache[key]
    path = download_model(name, log, cancel)
    kind, n = MODELS[name][2]
    if kind == "compact":
        net = SRVGGNetCompact(num_conv=n)
    else:
        net = RRDBNet(num_block=n, scale=2 if kind == "rrdb_x2" else 4)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    net.load_state_dict(sd, strict=True)
    dev = get_device()
    dt = _dtype(dev)
    net.eval().to(dev, dtype=dt)
    if dev.type == "cuda":
        net.to(memory_format=torch.channels_last)    # lets the tensor cores do more of the work
    net.dt = dt
    for p in net.parameters():
        p.requires_grad_(False)
    for k in [k for k in _cache if k[1] == key[1]]:    # keep one model per GPU in memory
        del _cache[k]
    _cache[key] = net
    return net


if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True        # tiles are a fixed size, so autotuning pays off


def default_tile():
    """Bigger tiles keep a big GPU busier and waste less on overlap; 256 is the safe choice elsewhere."""
    try:
        if get_device().type == "mps" and os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") >= 30 * 2**30:
            return 512

        if torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory >= 10 * 2**30:
            return 512
    except Exception:
        pass
    return 256


def _dtype(device):
    """Run the whole model in fp16 on GPUs (converted once, not per tile); ENHANCER_FP32=1 turns it off."""
    if device.type in ("cuda", "mps") and not os.environ.get("ENHANCER_FP32"):
        return torch.float16
    return torch.float32


@torch.no_grad()
def upscale_tensor(net, img, tile=256, pad=16):
    img = img.to(getattr(net, "dt", torch.float32))
    if img.device.type == "cuda":
        img = img.contiguous(memory_format=torch.channels_last)
    return _upscale_tensor(net, img, tile, pad).float()


def _spans(n, tile):
    """Split n pixels into equal-sized chunks no bigger than `tile` (no thin leftover strip at the end)."""
    k = -(-n // tile)
    size = -(-n // k)
    size += size % 2                                  # keep tile edges on even pixels
    return [(a, min(a + size, n)) for a in range(0, n, size)]


def _upscale_tensor(net, img, tile, pad):
    """img: 1x3xHxW float 0..1 on device -> 1x3x(sH)x(sW), s = the model's native scale. Tiled to bound memory."""
    s = getattr(net, "scale", 4)
    _, _, h, w = img.shape
    if tile <= 0 or (h <= tile and w <= tile):
        return net(img)
    out = torch.zeros(1, 3, h * s, w * s, device=img.device, dtype=img.dtype)
    for y, ye in _spans(h, tile):
        for x, xe in _spans(w, tile):
            y0, y1 = max(y - pad, 0), min(ye + pad, h)
            x0, x1 = max(x - pad, 0), min(xe + pad, w)
            o = net(img[:, :, y0:y1, x0:x1])
            ty, tx = (y - y0) * s, (x - x0) * s
            th, tw = (ye - y) * s, (xe - x) * s
            out[:, :, y * s:ye * s, x * s:xe * s] = o[:, :, ty:ty + th, tx:tx + tw]
    return out


# --------------------------------------------------------------------- video
def upscale_video(src, dst, model_name, outscale=4.0, tile=256, quality="high",
                  progress=lambda done, total: None, log=print, cancel=None, deinterlace="auto"):
    cancel = cancel or threading.Event()
    info = probe(src)
    w, h, fps, total = info["width"], info["height"], info["fps"], info["frames"]
    # yuv420p needs even dimensions
    ow, oh = int(w * outscale) // 2 * 2, int(h * outscale) // 2 * 2
    log(f"Input: {w}x{h} @ {fps:.3f} fps, ~{total} frames -> {ow}x{oh}")

    net = load_model(model_name, log, cancel)
    device = get_device()
    log(f"Using device: {device}")

    venc = video_encoder_args(quality, ow, oh)     # fail fast if nothing can encode this size
    log(f"Video encoder: {venc[1]}" + ("  (CPU: expect low GPU use)" if venc[1].startswith("libx") else ""))
    reader, read_frame = open_reader(src, w, h, deinterlace_filter(src, deinterlace, info, log))
    read_frame = prefetch(read_frame)
    writer = open_writer(src, dst, ow, oh, info["fps_str"], quality, venc)
    aw = AsyncWriter(writer)
    ok = False
    try:
        done = 0
        pending = None                  # previous frame's result, still on the GPU

        def flush(res):
            nonlocal done
            aw.write(res.cpu().numpy())             # waits for that frame only; the next one is already queued
            done += 1
            progress(done, total)

        while True:
            if cancel.is_set():
                raise Cancelled()
            frame = read_frame()
            if frame is None:
                break
            t = torch.from_numpy(frame).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            out = upscale_tensor(net, t, tile)
            if out.shape[-2:] != (oh, ow):
                out = F.interpolate(out, size=(oh, ow), mode="bicubic", align_corners=False,
                                    antialias=True)
            res = (out[0].clamp(0, 1) * 255.0).round().byte().permute(1, 2, 0).contiguous()
            if pending is not None:
                flush(pending)
            pending = res
        if pending is not None:
            flush(pending)
        if done == 0:
            raise RuntimeError("Could not read any frames from the input video.")
        aw.close()                      # flush queued frames; raises if the encoder failed
        ok = True
    finally:
        read_frame.stop()
        if not ok:
            reader.kill()
            writer.kill()
            try:
                aw.close()
            except Exception:
                pass
        writer.wait()
        reader.wait()
        if not ok:
            Path(dst).unlink(missing_ok=True)
    if writer.returncode != 0:
        raise RuntimeError("ffmpeg failed while writing the output video: " + " | ".join(writer.err_tail))
    log(f"Done: {dst}")
