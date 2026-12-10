#!/usr/bin/env bash
# One-time setup for the Audio tab's bandwidth extension (AudioSR).
# AudioSR pins old libraries (numpy<=1.23, librosa 0.9.2, transformers 4.30) that need Python 3.10,
# so it lives in its own environment and is run as a subprocess.
set -e
cd "$(dirname "$0")"
UV=$(command -v uv || true)
[ -n "$UV" ] || UV=.venv/bin/uv
[ -x "$UV" ] || { echo "Install uv first (macOS: brew install uv; Linux: .venv/bin/pip install uv)"; exit 1; }
# uv uses an installed Python 3.10 if it finds one, otherwise downloads one.
"$UV" venv --python 3.10 .venv-audiosr
"$UV" pip install --python .venv-audiosr/bin/python "torch<2.6" "torchaudio<2.6" "torchvision<0.21" audiosr matplotlib "setuptools<81"
echo "AudioSR environment ready. The ~6 GB model downloads on first use."
