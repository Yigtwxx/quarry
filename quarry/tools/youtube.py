"""YouTube tools: transcript and sampled video frames."""

import base64
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import requests
from pydantic import BaseModel, Field
from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi

from quarry.tools.errors import ToolError

TRANSCRIPT_DESCRIPTION = (
    "Use to read what is said in a YouTube video; fall back to web_search if it fails."
)
FRAMES_DESCRIPTION = (
    "Use to look at what is shown in a YouTube video: returns frames sampled over a time range."
)
MAX_FRAMES = 24
MAX_TRANSCRIPT_CHARS = 60_000
MAX_DOWNLOAD_BYTES = 300 * 1024 * 1024
FRAME_WIDTH = 768
HTTP_TIMEOUT_S = 30  # per transcript request, the same as yt-dlp's socket timeout below
_ID_RE = re.compile(r"[A-Za-z0-9_-]{11}")


class TranscriptInput(BaseModel):
    url: str = Field(description="YouTube video URL.")


class FramesInput(BaseModel):
    url: str = Field(description="YouTube video URL.")
    start_s: int = Field(default=0, ge=0, description="Start of the range in seconds.")
    end_s: int | None = Field(default=None, ge=1, description="End of the range in seconds.")
    every_s: float = Field(default=2.0, gt=0, description="Seconds between frames.")
    max_frames: int = Field(default=16, ge=1, description="Frames to return (capped at 24).")


def extract_video_id(url: str) -> str | None:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.").removeprefix("m.")
    candidate: str | None = None
    parts = [p for p in parsed.path.split("/") if p]
    if host == "youtu.be" and parts:
        candidate = parts[0]
    elif host in ("youtube.com", "music.youtube.com", "youtube-nocookie.com"):
        if parsed.path == "/watch":
            candidate = parse_qs(parsed.query).get("v", [None])[0]
        elif len(parts) >= 2 and parts[0] in ("shorts", "embed", "live", "v"):
            candidate = parts[1]
    if candidate and _ID_RE.fullmatch(candidate):
        return candidate
    return None


def _require_id(url: str) -> str:
    video_id = extract_video_id(url)
    if video_id is None:
        raise ToolError("not a recognised YouTube URL")
    return video_id


class _TimeoutSession(requests.Session):
    """A session whose requests all time out, also when the caller passes no timeout."""

    def request(self, method: str | bytes, url: str | bytes, **kwargs: Any) -> requests.Response:  # noqa: ANN401
        kwargs.setdefault("timeout", HTTP_TIMEOUT_S)
        return super().request(method, url, **kwargs)


def transcript_session() -> requests.Session:
    """The HTTP session for the transcript library, which sets no timeout of its own."""
    return _TimeoutSession()


def fetch_transcript(video_id: str) -> list[tuple[float, str]]:
    # The library still adds its own headers to the session it is given.
    transcripts = YouTubeTranscriptApi(http_client=transcript_session()).list(video_id)
    try:
        transcript = transcripts.find_transcript(["en"])
    except NoTranscriptFound:
        # no English track: take the first available one, any language
        transcript = next(iter(transcripts), None)
        if transcript is None:
            raise
    fetched = transcript.fetch()
    return [(snippet.start, snippet.text) for snippet in fetched]


def _clock(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def run_transcript(args: BaseModel) -> list[dict[str, Any]]:
    assert isinstance(args, TranscriptInput)
    video_id = _require_id(args.url)
    try:
        snippets = fetch_transcript(video_id)
    except Exception as exc:
        raise ToolError(f"transcript unavailable ({type(exc).__name__}); try web_search") from exc
    if not snippets:
        raise ToolError("transcript unavailable (empty); try web_search")
    lines = [f"[{_clock(start)}] {text}" for start, text in snippets]
    text = "\n".join(lines)
    if len(text) > MAX_TRANSCRIPT_CHARS:
        text = text[:MAX_TRANSCRIPT_CHARS] + "\n[truncated]"
    return [{"type": "text", "text": text}]


def download_video(url: str, folder: Path) -> Path:
    import yt_dlp

    options: dict[str, Any] = {
        # smallest video-only stream that is at least 360p
        "format": "bv*[height>=360]/bv*/b",
        "format_sort": ["+res"],
        "outtmpl": str(folder / "video.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 3,
        "max_filesize": MAX_DOWNLOAD_BYTES,
        "cachedir": False,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        path = Path(ydl.prepare_filename(info)) if info else None
    # yt-dlp skips over-size files without raising, so check the file exists
    if path is None or not path.is_file():
        raise ToolError("video not downloaded (over the 300 MB size cap or unavailable)")
    return path


def run_frames(args: BaseModel) -> list[dict[str, Any]]:
    assert isinstance(args, FramesInput)
    _require_id(args.url)
    if args.end_s is not None and args.end_s <= args.start_s:
        raise ToolError("end_s must be greater than start_s")
    max_frames = min(args.max_frames, MAX_FRAMES)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        try:
            video = download_video(args.url, folder)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"video download failed ({type(exc).__name__})") from exc
        command = ["ffmpeg", "-nostdin", "-v", "error", "-ss", str(args.start_s)]
        if args.end_s is not None:
            command += ["-t", str(args.end_s - args.start_s)]
        command += [
            "-i", str(video),
            "-vf", f"fps=1/{args.every_s},scale={FRAME_WIDTH}:-2",
            "-frames:v", str(max_frames),
            "-q:v", "4",
            str(folder / "frame_%03d.jpg"),
        ]  # fmt: skip
        try:
            subprocess.run(command, check=True, timeout=120, capture_output=True)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
            raise ToolError(f"frame extraction failed ({type(exc).__name__})") from exc
        frames = sorted(folder.glob("frame_*.jpg"))
        if not frames:
            raise ToolError("no frames in that range")
        content: list[dict[str, Any]] = []
        for index, frame in enumerate(frames):
            timestamp = args.start_s + index * args.every_s
            content.append({"type": "text", "text": f"[t={timestamp:g}s]"})
            data = base64.standard_b64encode(frame.read_bytes()).decode("ascii")
            content.append(
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": data},
                }
            )
        return content
