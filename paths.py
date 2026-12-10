"""Central locations. Importing this module points Hugging Face downloads at ./models."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ENHANCER_DATA", HERE / "data"))   # uploads, outputs, job history, config
MODELS_DIR = HERE / "models"                 # Real-ESRGAN weights live directly in here
HF_HOME = MODELS_DIR / "huggingface"         # AudioSR + Whisper (Hugging Face cache layout)
HF_HUB = HF_HOME / "hub"

os.environ["HF_HOME"] = str(HF_HOME)         # override: keep everything inside the program folder
IS_MAC = sys.platform == "darwin"
if IS_MAC:
    # launchd/ssh start processes with a minimal PATH; make sure Homebrew tools (ffmpeg) are found.
    os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
