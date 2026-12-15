import base64
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Uploader = Callable[[Path], str]
Transcriber = Callable[[Path], str]

IMAGE_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".flac"}
TEXT_EXTS = {".py", ".txt", ".md", ".json", ".csv", ".tsv", ".xml", ".html"}
MAX_TEXT_CHARS = 100_000


@dataclass
class Attachment:
    blocks: list[dict[str, Any]]  # content blocks added to the first user message
    note: str  # one paragraph: what was attached and how to use it


def _upload_block(file_id: str) -> dict[str, Any]:
    return {"type": "container_upload", "file_id": file_id}


def prepare_attachment(
    path: Path | None, file_name: str, upload: Uploader, transcribe: Transcriber
) -> Attachment:
    if not file_name:
        return Attachment(blocks=[], note="")
    if path is None:
        note = f"The task refers to an attached file ({file_name}) but it could not be downloaded."
        return Attachment(blocks=[], note=note)

    name = path.name
    ext = path.suffix.lower()

    if ext in IMAGE_TYPES:
        data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
        block = {
            "type": "image",
            "source": {"type": "base64", "media_type": IMAGE_TYPES[ext], "data": data},
        }
        return Attachment(blocks=[block], note=f"The attached image ({name}) is shown above.")

    if ext in AUDIO_EXTS:
        text = f"Transcript of {name}:\n{transcribe(path)}"
        note = (
            "The attached audio was transcribed automatically; "
            "small transcription errors are possible."
        )
        return Attachment(blocks=[{"type": "text", "text": text}], note=note)

    if ext in TEXT_EXTS:
        content = path.read_text(encoding="utf-8", errors="replace")
        if len(content) > MAX_TEXT_CHARS:
            content = content[:MAX_TEXT_CHARS] + "\n[truncated]"
        blocks = [
            {"type": "text", "text": f"Contents of {name}:\n{content}"},
            _upload_block(upload(path)),
        ]
        note = (
            f"The attached file {name} is shown above and is also available in the code "
            "execution container (run it rather than simulating it)."
        )
        return Attachment(blocks=blocks, note=note)

    note = (
        f"The attached file {name} is in the code execution container; "
        "find it with `ls` and open it with code."
    )
    return Attachment(blocks=[_upload_block(upload(path))], note=note)
