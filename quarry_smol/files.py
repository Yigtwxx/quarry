"""Attachments for the smolagents version, read here and handed over as text or images.

The framework runs the model's code on this machine. A library that opens a spreadsheet opens
any path and any URL as well, the blocked domains included, so the code gets none of them.
"""

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import docx
import openpyxl
import pptx
import pypdf
from docx.table import Table
from PIL import Image

from quarry.attachments import AUDIO_EXTS, IMAGE_TYPES, MAX_TEXT_CHARS, Transcriber
from quarry.audio import transcribe_audio

VARIABLE = "attached_file"  # what the whole text is called in the agent's code


@dataclass
class SmolAttachment:
    text: str = ""  # goes in front of the question
    content: str | None = None  # the whole text, for the agent's code
    images: list[Image.Image] = field(default_factory=list)


def _csv(rows: list[list[object]]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue().strip("\n")


def _read_xlsx(path: Path) -> str:
    book = openpyxl.load_workbook(path, data_only=True)
    return "\n\n".join(
        f"Sheet {sheet.title}:\n{_csv([list(row) for row in sheet.iter_rows(values_only=True)])}"
        for sheet in book.worksheets
    )


def _read_docx(path: Path) -> str:
    return "\n".join(
        _csv([[cell.text for cell in row.cells] for row in part.rows])
        if isinstance(part, Table)
        else part.text
        for part in docx.Document(str(path)).iter_inner_content()
    )


def _read_pptx(path: Path) -> str:
    slides = []
    for number, slide in enumerate(pptx.Presentation(str(path)).slides, start=1):
        texts = [shape.text_frame.text for shape in slide.shapes if shape.has_text_frame]
        slides.append("\n".join([f"Slide {number}", *texts]))
    return "\n\n".join(slides)


def _read_pdf(path: Path) -> str:
    pages = pypdf.PdfReader(path).pages
    return "\n\n".join(f"Page {n}\n{page.extract_text()}" for n, page in enumerate(pages, start=1))


_READERS = {".xlsx": _read_xlsx, ".docx": _read_docx, ".pptx": _read_pptx, ".pdf": _read_pdf}


def load_attachment(path: Path, transcribe: Transcriber = transcribe_audio) -> SmolAttachment:
    """Raises for a file that is neither an image, audio, a known document nor UTF-8 text."""
    ext = path.suffix.lower()
    if ext in IMAGE_TYPES:
        image = Image.open(path)
        image.load()
        return SmolAttachment(f"The attached image ({path.name}) is shown.", images=[image])
    if ext in AUDIO_EXTS:
        title = f"Transcript of {path.name} (automatic, small errors are possible)"
        content = transcribe(path)
    else:
        title = f"Contents of {path.name}"
        content = _READERS[ext](path) if ext in _READERS else path.read_text(encoding="utf-8")
    shown = content
    if len(content) > MAX_TEXT_CHARS:
        shown = content[:MAX_TEXT_CHARS] + "\n[truncated]"
    note = f"The whole text is also in the Python variable {VARIABLE}."
    return SmolAttachment(f"{title}:\n{shown}\n\n{note}", content=content)
