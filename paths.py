"""Central locations. Importing this module points Hugging Face downloads at ./models."""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("ENHANCER_DATA", HERE / "data"))   # uploads, outputs, job history, config
MODELS_DIR = HERE / "models"                 # Real-ESRGAN weights live directly in here
HF_HOME = MODELS_DIR / "huggingface"         # AudioSR + Whisper (Hugging Face cache layout)
HF_HUB = HF_HOME / "hub"

os.environ["HF_HOME"] = str(HF_HOME)         # override: keep everything inside the program folder
# Some machines set HF_HUB_ENABLE_HF_TRANSFER=1 globally; that crashes downloads in any Python
# environment that lacks the optional hf_transfer package, so only keep it where it can work.
if importlib.util.find_spec("hf_transfer") is None:
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
IS_MAC = sys.platform == "darwin"
if IS_MAC:
    # launchd/ssh start processes with a minimal PATH; make sure Homebrew tools (ffmpeg) are found.
    os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")
