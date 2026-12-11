"""RelayVSR worker. Runs inside RelayVSR's own environment (./.venv-relayvsr), NOT the app's.

It drives the same steps as RelayVSR's inference.py (pinned commit) but reports progress, encodes with
ffmpeg (so hardware encoders, audio and optional downscaling work), and never touches PyAV for output.

Protocol (stdout): STATUS <text> | PROGRESS <done> <total> | ERROR <msg>
"""
import argparse
import json
import subprocess
import sys
from fractions import Fraction
from pathlib import Path


def say(*a):
    print(*a, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--repo", required=True, help="Path of the RelayVSR checkout (for its package)")
    ap.add_argument("--wan", required=True)
    ap.add_argument("--flash", required=True)
    ap.add_argument("--audio-from", default=None)
    ap.add_argument("--window-size", type=int, default=16)
    ap.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total", type=int, default=0)
    ap.add_argument("--fps", default=None, help="Override fps, e.g. 30000/1001")
    ap.add_argument("--enc", default="[]", help="JSON list of ffmpeg video-encoder args")
    ap.add_argument("--out-short", type=int, default=0, help="Scale output to this short side (0 = native 4x)")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--cpu-threads", type=int, default=8)
    a = ap.parse_args()

    sys.path.insert(0, a.repo)
    import torch
    from refvsr_inference.checkpoints import load_checkpoints
    from refvsr_inference.media import input_fps, iter_frames
    from refvsr_inference.models.wan.sampling import WanVSRPipeline
    from refvsr_inference.runtime.streaming import CollaborativeFrameStream, InputFrame

    torch.set_num_threads(a.cpu_threads)
    fps = input_fps(a.input, a.fps)
    device = torch.device(a.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    say("STATUS Loading RelayVSR models (about 10 GB)…")
    with torch.no_grad():
        wan, flash = load_checkpoints(Path(a.wan), Path(a.flash), device=device, dtype=dtype)
        sampler = WanVSRPipeline(
            scheduler_config={"num_train_timesteps": 1000, "shift": 5.0},
            sampling={"execution_mode": "streaming", "num_inference_steps": 1, "timesteps": [1000],
                      "guidance_scale": 1.0, "seed": a.seed,
                      "kv_cache_window_size": wan.temporal_context_frames},
        )
        sampler.prepare_streaming(model=wan, prompt_embeds=wan.prompt_embeds, device=device, compute_dtype=dtype)
        stream = CollaborativeFrameStream(
            wan_model=wan, flash_model=flash, wan_pipeline=sampler, prompt_embeds=wan.prompt_embeds,
            device=device, compute_dtype=dtype, window_size=a.window_size, seed=a.seed)

        frames = iter_frames(a.input)
        packets = (InputFrame(i, rgb, source_time=i / float(fps)) for i, rgb in enumerate(frames))
        say("STATUS Upscaling…")
        proc = None
        written = 0
        try:
            for result in stream.frames(packets):
                rgb = result.rgb[0].add(1).mul_(127.5).clamp_(0, 255).to(torch.uint8)
                frame = rgb.permute(1, 2, 0).contiguous().cpu().numpy()
                h, w = frame.shape[:2]
                if proc is None:                   # first frame tells us the real output size
                    proc = start_ffmpeg(a, w, h, fps)
                try:
                    proc.stdin.write(frame.tobytes())
                except (BrokenPipeError, OSError):
                    proc.wait()
                    raise RuntimeError("The video encoder stopped unexpectedly (ffmpeg exit code "
                                       f"{proc.returncode}).")
                written += 1
                say(f"PROGRESS {written} {max(a.total, written)}")
        finally:
            packets.close()
            frames.close()
            if proc is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.wait()
        if proc is None or written == 0:
            raise RuntimeError("RelayVSR produced no frames.")
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg failed while writing the output (exit code {proc.returncode}).")
    say("STATUS Done")


def start_ffmpeg(a, w, h, fps):
    fr = Fraction(str(fps)).limit_denominator(100000)
    cmd = [a.ffmpeg, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", f"{fr.numerator}/{fr.denominator}", "-i", "-"]
    if a.audio_from:
        cmd += ["-i", a.audio_from, "-map", "0:v", "-map", "1:a?"]
    vf = []
    if a.out_short and a.out_short < min(w, h):
        if w >= h:
            nh = a.out_short // 2 * 2
            nw = round(w * nh / h) // 2 * 2
        else:
            nw = a.out_short // 2 * 2
            nh = round(h * nw / w) // 2 * 2
        vf.append(f"scale={nw}:{nh}:flags=lanczos")
    elif w % 2 or h % 2:
        vf.append(f"scale={w // 2 * 2}:{h // 2 * 2}:flags=lanczos")
    if vf:
        cmd += ["-vf", ",".join(vf)]
    cmd += json.loads(a.enc) + ["-pix_fmt", "yuv420p"]
    if a.audio_from:
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", a.output]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR {type(e).__name__}: {e}", flush=True)
        sys.exit(1)
