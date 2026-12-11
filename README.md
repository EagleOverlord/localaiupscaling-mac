# Video Enhancer

A self-hosted web app for AI video and audio enhancement. It runs on Apple Silicon Macs (Metal/MPS)
and on Linux machines with an NVIDIA GPU (CUDA), for example a headless Mac mini or Ubuntu box.
Upload files and manage jobs from any browser.

| Tool | What it does | Built on |
|---|---|---|
| **Upscale** | Increase resolution 2×–4× | [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) |
| | *SeedVR2 engine* | Heavy AI restoration that rebuilds detail (experimental, see limitations) | [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) via [numz's standalone CLI](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler) |
| | *RelayVSR engine* | Large-small model 4× video super-resolution (Linux + NVIDIA only; experimental) | [RelayVSR](https://github.com/kopperx/RelayVSR) |
| **Frame rate** | Smooth motion by generating in-between frames (24 → 48 fps) | [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) |
| **Audio** | Denoise and/or restore missing high frequencies | [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet), [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) |
| **Combine** | Put an audio track onto a video (replace or add as an extra track), no re-encoding of the picture | ffmpeg |
| **Subtitles** | Generate `.srt` / `.vtt`, optionally embedded into a copy of the video | [Whisper](https://github.com/openai/whisper) via [mlx-whisper](https://github.com/ml-explore/mlx-examples) (Mac) or [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Linux) |

Everything runs locally on your machine. Nothing is sent to a cloud service (models are downloaded
once, then cached in `./models`).

## Features

- Browser UI that also works on a phone: upload from your device or browse files on the server.
- Job queue (one job at a time, since they share the GPU) with progress, time remaining, logs,
  cancel, retry and download. Jobs keep running if you close the tab and survive a server restart.
- Live CPU, RAM and GPU usage (plus temperatures where the machine exposes them) in the header.
  On a Mac, temperatures need the optional `brew install macmon`; on Linux they come from the kernel
  sensors and `nvidia-smi`.
- Password login, and file access restricted to a few configured folders.
- Models live inside the project folder, so it is self-contained.
- De-interlacing for the Upscale and Frame rate tools (Auto-detect / Always / Never), using ffmpeg's bwdif.
- Multiple GPUs: with two or more NVIDIA GPUs, each GPU runs its own job at the same time. Pick a
  GPU per job (or leave it on Automatic), and the queue shows which GPU each job is on. SeedVR2 can
  also split a single video across all GPUs. A single Real-ESRGAN, RIFE or audio job still uses one
  GPU; it doesn't get faster with more.
- In-app updates: when GitHub has newer commits an **Update available** button appears in the header.
- Model manager and uploads: the **Models** button in the header lists every model and tool environment with its size and the free disk space. Delete what you don't use, or download models ahead of time. Deleting is blocked while jobs are queued or running. The same dialog lists your uploaded files with a delete button for each (and **Delete all**); files that queued or running jobs use are always kept.
  It fast-forwards the git checkout, reinstalls dependencies if they changed, and restarts the server.
  It refuses while jobs are queued or running, and when you have local edits.
- Output above 4K automatically uses hardware HEVC, because hardware H.264 encoders top out around 4K.
- On NVIDIA GPUs, Real-ESRGAN runs in fp16 (about twice as fast). Set `ENHANCER_FP32=1` to turn that off.

## Requirements

**Apple Silicon Mac** (macOS 14 or later): uses PyTorch's MPS backend and Apple's MLX.
- [Homebrew](https://brew.sh) packages: `ffmpeg`, `git`, and for audio extension `uv`.

**Linux with an NVIDIA GPU** (developed against Ubuntu): uses CUDA.
- A recent NVIDIA driver (CUDA 12 capable). The PyTorch wheels bring their own CUDA libraries, so
  you don't need the CUDA toolkit. `nvidia-smi` should work.
- `sudo apt install ffmpeg git python3-venv`. Video is encoded with NVENC when available
  (otherwise x264 on the CPU).

Both: Python 3.10 or newer, and roughly 8 GB of disk for all models (AudioSR alone is about 6 GB),
plus room for your videos.

## Install

```bash
git clone https://github.com/EagleOverlord/localaiupscaling-mac.git && cd localaiupscaling-mac
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt     # picks mlx-whisper on Mac, faster-whisper on Linux

# Optional: bandwidth extension (AudioSR needs old libraries, so it gets its own Python 3.10 env)
.venv/bin/pip install uv      # or: brew install uv
./setup_audio.sh
```

Models download automatically the first time each tool is used:

| Model | Size |
|---|---|
| Real-ESRGAN (3 variants) | 2 MB – 64 MB |
| RIFE v4.26 (plus the Practical-RIFE code, cloned from GitHub) | 25 MB |
| Whisper large-v3-turbo (other sizes available; MLX build on Mac, CTranslate2 build on Linux) | about 1.6 GB |
| AudioSR | about 6 GB |
| DeepFilterNet binary (per platform, checksum-checked) | about 28–39 MB |

## Run

```bash
./run.sh            # http://<this-machine>:8080
./run.sh 9000       # different port
```

On first start a login password is printed once. It is stored hashed, so it can't be shown again.
Change it with `python server.py --set-password`.

### Keep it running

```bash
./install_service.sh
```

- **macOS:** installs a launchd user agent that starts at login, restarts on a crash, and prevents
  idle sleep. Turn on automatic login for that user so the GPU is available after a reboot. Remove
  it with the command printed at the top of `install_service.sh`.
- **Linux:** installs a systemd user service (`systemctl --user status video-enhancer`) and enables
  lingering so it keeps running after you log out and across reboots (you may be asked to run
  `sudo loginctl enable-linger $USER` once).

Logs go to `logs/server.log` on both. The login password is printed there on first start.

## Security

The server is meant for a trusted network.

- Every API route requires login (HttpOnly, SameSite=Strict cookie). Failed logins are delayed and
  rate-limited. File access is limited to the uploads folder, `library/`, and any folders listed in
  `data/config.json` (`"roots": [...]`; default `~/Movies`).
- **Traffic is plain HTTP.** For access from outside your home, put it behind
  [Tailscale](https://tailscale.com) or an SSH tunnel. Do not expose the port to the internet.
- State (uploads, outputs, job history, password hash, session secret) is in `./data`. It is
  gitignored. Don't commit or share that folder.

## Performance

Measured on an M1 Max (Mac), per 854×480 frame. The CUDA path has not been benchmarked; an RTX-class
GPU is generally several times faster than this for every tool:

| Task | Time per frame |
|---|---|
| Upscale, General (`RealESRGAN_x4plus`) | 2.9 s |
| Upscale, General 2× (`RealESRGAN_x2plus`) | similar to General |
| Upscale, Anime 6B | 1.0 s |
| Upscale, Anime video (`animevideov3`) | 0.10 s |
| Upscale, General compact (`realesr-general-x4v3`) | 0.09 s (480p→1080p frame, M1 Max) |
| Frame rate, RIFE (model only) | 0.024 s |
| Subtitles, Whisper large-v3-turbo | about 10× real time (rough, on synthetic speech) |
| Audio extension, AudioSR | about 4× slower than real time at 50 steps |

Audio bandwidth extension processes several 5-second segments per batch (automatic, based on free
GPU memory; override with `ENHANCER_AUDIOSR_BATCH=n`) and overlaps CPU and GPU work. On NVIDIA GPUs
it uses TF32; `ENHANCER_AUDIOSR_FP16=1` additionally turns on fp16 (faster, but not verified for
quality).

Upscaling is by far the slowest tool. A 14-minute 480p clip with the General model would take
many hours; the Anime video model takes under an hour. Output above 4K is possible but each frame
is around 100 MB uncompressed, so 2× is usually the sensible choice for 1080p sources.

## Layout

```
server.py            web server (FastAPI): login, files, upload, jobs API
jobs.py              job queue, option validation, runners
static/              the browser UI (plain HTML/CSS/JS, no build step)
esrgan_engine.py     Real-ESRGAN (network code included, no basicsr dependency)
rife_engine.py       Practical-RIFE setup and interpolation
audio_engine.py      audio pipeline; audiosr_worker.py runs in the isolated Python 3.10 env
subtitle_engine.py   Whisper transcription -> readable subtitle cues; subtitle_worker.py runs it
common.py            ffmpeg helpers, encoder selection
paths.py             data/model locations
```

## Known limitations

- The DeepFilterNet denoise mode had not been run end to end when this was written; the bandwidth
  extension, subtitle, upscale and frame-rate tools were. Report anything that fails.
- Denoising is built for speech, so strong settings also suppress applause and music.
- Whisper can invent captions over applause and music; a filter removes the common ones, but skim
  the output.
- Output is always H.264 (or HEVC above 4K) in MP4 with AAC audio. Subtitle and extra audio
  tracks from the source are not carried over.
- De-interlacing keeps the frame rate (one frame per frame, not per field), and doesn't undo
  3:2 pulldown (telecined film); use Never for that kind of source.
- **Multi-GPU is untested on real hardware** (simulated with two slots on one Mac GPU: the scheduler,
  GPU choice, queue display and "all GPUs" ordering were exercised, the CUDA device binding was not).
- **The CUDA/Linux path was written without access to an NVIDIA machine.** The shared logic and the
  faster-whisper worker were tested on a Mac, but CUDA, NVENC and the Linux DeepFilterNet binary have
  not been run. Please report anything that fails. If CUDA can't be used by Whisper it falls back to
  the (much slower) CPU and says so in the job log.
- **SeedVR2 (Upscale tab, engine = SeedVR2) is experimental.** It was wired up but never run end to
  end by its author. First use installs its dependencies into `./.venv-seedvr2` and downloads the
  chosen model (2 to 16 GB) into `./models/SEEDVR2`. It wants a lot of GPU memory (3B models: about
  12 GB or more; 7B: 24 GB or more). Its upstream wrapper is in maintenance mode, so the code is
  pinned to one commit.
- **RelayVSR (Upscale tab, engine = RelayVSR) is experimental and Linux + NVIDIA only.** It always
  upscales exactly 4× (the result can be scaled down afterwards), so it suits small sources. First use
  builds its own environment in `./.venv-relayvsr` (PyTorch 2.10 for CUDA 12.8, about 3 GB, installed
  with `uv`) and downloads about 10 GB of models into `./models/RelayVSR`. The job wiring, progress,
  encoding, audio and downscaling were tested against a stand-in model; the real model was not run.
- Not tested on Intel Macs or Windows.

## Credits and licenses

This project only contains glue code. The models and tools it drives belong to their authors, and
each has its own license, so check them before any commercial use. In particular, AudioSR's model
weights are published for non-commercial use.

[Practical-RIFE](https://github.com/hzwer/Practical-RIFE) ·
[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) ·
[AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) ·
[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) ·
[Whisper](https://github.com/openai/whisper) ·
[mlx-whisper](https://github.com/ml-explore/mlx-examples)

The code in this repository is released under the MIT License (see `LICENSE`).
