import ctypes
import importlib.metadata
import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import ctranslate2

from quarry.config import WHISPER_MODEL, ZEROGPU_DURATION_S

try:
    import spaces  # only there on a Space with ZeroGPU
except ImportError:
    spaces = None

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

_model: "WhisperModel | None" = None
_model_lock = threading.Lock()


def _on_zerogpu() -> bool:
    return os.getenv("SPACES_ZERO_GPU", "").lower() in ("1", "true")


def pick_whisper_device() -> tuple[str, str]:
    # On ZeroGPU only a function that asked for the GPU may touch CUDA.
    # CTranslate2's MPS backend is still experimental, so Apple Silicon runs int8 on CPU.
    if not _on_zerogpu() and ctranslate2.get_cuda_device_count() > 0:
        return "cuda", "float16"
    return "cpu", "int8"


def _get_model() -> "WhisperModel":
    """Load the whisper model once; tasks run in parallel threads."""
    global _model
    with _model_lock:
        if _model is None:
            from faster_whisper import WhisperModel as Model

            device, compute_type = pick_whisper_device()
            _model = Model(WHISPER_MODEL, device=device, compute_type=compute_type)
        return _model


def _transcribe(model: "WhisperModel", path: str) -> str:
    segments, _info = model.transcribe(path)
    return " ".join(segment.text.strip() for segment in segments).strip()


def _load_cublas() -> None:
    """Load the CUDA 12 math library CTranslate2 looks for; torch brings the CUDA 13 one."""
    files = importlib.metadata.files("nvidia-cublas-cu12") or []
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        for file in files:
            if file.name == name:
                ctypes.CDLL(str(file.locate()), mode=ctypes.RTLD_GLOBAL)


def _gpu(function: Callable[[str, str], str]) -> Callable[[str, str], str]:
    return function if spaces is None else spaces.GPU(duration=ZEROGPU_DURATION_S)(function)


@_gpu
def _transcribe_on_zerogpu(model_dir: str, path: str) -> str:
    """Runs in a process of its own that holds the GPU until it returns."""
    from faster_whisper import WhisperModel as Model

    _load_cublas()
    return _transcribe(Model(model_dir, device="cuda", compute_type="float16"), path)


def transcribe_audio(path: Path) -> str:
    if _on_zerogpu():
        try:
            from faster_whisper import download_model

            # Fetched here, so that no GPU time goes into the download.
            return _transcribe_on_zerogpu(download_model(WHISPER_MODEL), str(path))
        except Exception as exc:
            # No quota left, no GPU free, a CUDA error: the CPU is slower but always there.
            logger.warning("transcribing on the CPU, the GPU failed: %s", type(exc).__name__)
    return _transcribe(_get_model(), str(path))
