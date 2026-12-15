from pathlib import Path

import ctranslate2
import pytest

from quarry.attachments import prepare_attachment
from quarry.audio import pick_whisper_device


class FakeUpload:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, path: Path) -> str:
        self.calls += 1
        return "file_123"


def fake_transcribe(path: Path) -> str:
    return "hello world"


def test_image_block(tmp_path: Path) -> None:
    f = tmp_path / "pic.png"
    f.write_bytes(b"\x89PNG fake")
    upload = FakeUpload()
    att = prepare_attachment(f, "pic.png", upload, fake_transcribe)
    assert att.blocks[0]["type"] == "image"
    assert att.blocks[0]["source"]["media_type"] == "image/png"
    assert att.blocks[0]["source"]["type"] == "base64"
    assert upload.calls == 0


def test_python_file_inline_and_uploaded(tmp_path: Path) -> None:
    f = tmp_path / "script.py"
    f.write_text("print('hi')\n", encoding="utf-8")
    upload = FakeUpload()
    att = prepare_attachment(f, "script.py", upload, fake_transcribe)
    assert "print('hi')" in att.blocks[0]["text"]
    assert {"type": "container_upload", "file_id": "file_123"} in att.blocks
    assert upload.calls == 1
    assert "code execution container" in att.note


def test_text_file_is_truncated(tmp_path: Path) -> None:
    f = tmp_path / "big.txt"
    f.write_text("a" * 150_000, encoding="utf-8")
    att = prepare_attachment(f, "big.txt", FakeUpload(), fake_transcribe)
    text = att.blocks[0]["text"]
    assert text.endswith("[truncated]")
    assert len(text) < 101_000


def test_uppercase_extension_is_image(tmp_path: Path) -> None:
    f = tmp_path / "photo.PNG"
    f.write_bytes(b"\x89PNG fake")
    upload = FakeUpload()
    att = prepare_attachment(f, "photo.PNG", upload, fake_transcribe)
    assert att.blocks[0]["type"] == "image"
    assert att.blocks[0]["source"]["media_type"] == "image/png"
    assert upload.calls == 0


def test_truncation_boundary(tmp_path: Path) -> None:
    exact = tmp_path / "exact.txt"
    exact.write_text("a" * 100_000, encoding="utf-8")
    att = prepare_attachment(exact, "exact.txt", FakeUpload(), fake_transcribe)
    assert "[truncated]" not in att.blocks[0]["text"]

    over = tmp_path / "over.txt"
    over.write_text("a" * 100_001, encoding="utf-8")
    att = prepare_attachment(over, "over.txt", FakeUpload(), fake_transcribe)
    assert att.blocks[0]["text"].endswith("[truncated]")


def test_xlsx_only_uploaded(tmp_path: Path) -> None:
    f = tmp_path / "data.xlsx"
    f.write_bytes(b"PK fake")
    att = prepare_attachment(f, "data.xlsx", FakeUpload(), fake_transcribe)
    assert att.blocks == [{"type": "container_upload", "file_id": "file_123"}]


def test_audio_transcribed(tmp_path: Path) -> None:
    f = tmp_path / "clip.mp3"
    f.write_bytes(b"ID3 fake")
    upload = FakeUpload()
    att = prepare_attachment(f, "clip.mp3", upload, fake_transcribe)
    assert "hello world" in att.blocks[0]["text"]
    assert upload.calls == 0


def test_missing_file_note() -> None:
    upload = FakeUpload()
    att = prepare_attachment(None, "x.xlsx", upload, fake_transcribe)
    assert att.blocks == []
    assert "could not be downloaded" in att.note
    assert upload.calls == 0


def test_no_file_name() -> None:
    att = prepare_attachment(None, "", FakeUpload(), fake_transcribe)
    assert att.blocks == []
    assert att.note == ""


def test_pick_whisper_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 0)
    assert pick_whisper_device() == ("cpu", "int8")
    monkeypatch.setattr(ctranslate2, "get_cuda_device_count", lambda: 1)
    assert pick_whisper_device() == ("cuda", "float16")
