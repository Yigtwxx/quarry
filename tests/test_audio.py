import wave
from pathlib import Path

from faster_whisper.audio import decode_audio


def test_installed_pyav_can_decode_audio_for_whisper(tmp_path: Path) -> None:
    # faster-whisper 1.2.1 breaks on PyAV 19, and only when it opens a real file.
    path = tmp_path / "silence.wav"
    with wave.open(str(path), "wb") as clip:
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16_000)
        clip.writeframes(b"\x00\x00" * 16_000)
    assert len(decode_audio(str(path))) == 16_000
