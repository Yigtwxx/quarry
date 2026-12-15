import wave
from pathlib import Path
from types import SimpleNamespace

import faster_whisper
import pytest
from faster_whisper.audio import decode_audio

from quarry import audio


def test_installed_pyav_can_decode_audio_for_whisper(tmp_path: Path) -> None:
    # faster-whisper 1.2.1 breaks on PyAV 19, and only when it opens a real file.
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16_000)
        clip.writeframes(b"\x00\x00" * 16_000)
    assert len(decode_audio(str(path))) == 16_000


class FakeModel:
    """Stands in for WhisperModel and remembers where it was asked to run."""

    made: list[tuple[str, str, str]] = []

    def __init__(self, model: str, device: str, compute_type: str) -> None:
        self.made.append((model, device, compute_type))

    def transcribe(self, path: str) -> tuple[list[SimpleNamespace], None]:
        return [SimpleNamespace(text=" hello "), SimpleNamespace(text="there ")], None


@pytest.fixture
def fake_whisper(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    monkeypatch.setattr(FakeModel, "made", [])
    monkeypatch.setattr(faster_whisper, "WhisperModel", FakeModel)
    monkeypatch.setattr(faster_whisper, "download_model", lambda name: f"/models/{name}")
    monkeypatch.setattr(audio, "_model", None)
    monkeypatch.setattr(audio, "_load_cublas", lambda: None)
    return FakeModel.made


def test_zerogpu_transcribes_on_the_gpu(
    fake_whisper: list[tuple[str, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SPACES_ZERO_GPU", "true")
    assert audio.transcribe_audio(Path("memo.mp3")) == "hello there"
    # The weights are fetched before the GPU is requested, so only a path arrives there.
    assert fake_whisper == [("/models/small", "cuda", "float16")]


def test_zerogpu_falls_back_to_the_cpu(
    fake_whisper: list[tuple[str, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def no_gpu(model_dir: str, path: str) -> str:
        raise RuntimeError("quota details")

    def asked_for_devices() -> int:
        raise AssertionError("CUDA must not be touched outside the GPU call")

    monkeypatch.setenv("SPACES_ZERO_GPU", "true")
    monkeypatch.setattr(audio, "_transcribe_on_zerogpu", no_gpu)
    monkeypatch.setattr(audio.ctranslate2, "get_cuda_device_count", asked_for_devices)
    assert audio.transcribe_audio(Path("memo.mp3")) == "hello there"
    assert fake_whisper == [("small", "cpu", "int8")]
    assert "RuntimeError" in caplog.text
    assert "quota details" not in caplog.text


def test_other_machines_do_not_ask_for_a_zerogpu(
    fake_whisper: list[tuple[str, str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def not_here(model_dir: str, path: str) -> str:
        raise AssertionError("no ZeroGPU on this machine")

    monkeypatch.delenv("SPACES_ZERO_GPU", raising=False)
    monkeypatch.setattr(audio, "_transcribe_on_zerogpu", not_here)
    monkeypatch.setattr(audio.ctranslate2, "get_cuda_device_count", lambda: 1)
    assert audio.transcribe_audio(Path("memo.mp3")) == "hello there"
    assert fake_whisper == [("small", "cuda", "float16")]
