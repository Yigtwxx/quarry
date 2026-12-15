import threading
from pathlib import Path
from typing import TYPE_CHECKING

import ctranslate2

from quarry.config import WHISPER_MODEL

if TYPE_CHECKING:
    from faster_whisper import WhisperModel

_model: "WhisperModel | None" = None
_model_lock = threading.Lock()


def pick_whisper_device() -> tuple[str, str]:
    # CTranslate2's MPS backend is still experimental, so Apple Silicon runs int8 on CPU.
    if ctranslate2.get_cuda_device_count() > 0:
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


def transcribe_audio(path: Path) -> str:
    segments, _info = _get_model().transcribe(str(path))
    return " ".join(segment.text.strip() for segment in segments).strip()
