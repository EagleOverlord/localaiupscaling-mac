#!/bin/zsh
# One-time setup for the Audio tab's bandwidth extension (AudioSR).
# AudioSR pins old libraries (numpy<=1.23, librosa 0.9.2, transformers 4.30) that need Python 3.10,
# so it lives in its own environment and is run as a subprocess.
set -e
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "Install uv first: brew install uv"; exit 1; }
PY310=/opt/homebrew/bin/python3.10
[ -x "$PY310" ] || { echo "Need Python 3.10: brew install python@3.10"; exit 1; }
uv venv --python "$PY310" .venv-audiosr
uv pip install --python .venv-audiosr/bin/python "torch<2.6" "torchaudio<2.6" "torchvision<0.21" audiosr matplotlib "setuptools<81"
echo "AudioSR environment ready. The ~6 GB model downloads on first use."
