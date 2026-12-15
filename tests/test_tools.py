import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import chess.engine
import pytest
import requests

from quarry import config
from quarry.tools import CLIENT_TOOLS, chess_tool, execute_client_tool, extract_video_id
from quarry.tools import youtube as youtube_module
from quarry.tools.errors import ToolError

MATE_FEN = "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1"
HAS_STOCKFISH = (
    shutil.which("stockfish") is not None or shutil.which("/usr/games/stockfish") is not None
)


def _text(content: list[dict]) -> str:
    return " ".join(b.get("text", "") for b in content if b["type"] == "text")


def test_definitions_shape() -> None:
    assert set(CLIENT_TOOLS) == {
        "chess_best_move",
        "youtube_transcript",
        "youtube_frames",
        "open_url",
    }
    for tool in CLIENT_TOOLS.values():
        definition = tool.definition()
        assert definition["eager_input_streaming"] is True
        assert definition["name"] == tool.name
        assert definition["description"]
        assert definition["input_schema"]["type"] == "object"
    assert "fen" in CLIENT_TOOLS["chess_best_move"].definition()["input_schema"]["required"]
    assert CLIENT_TOOLS["open_url"].definition()["input_schema"]["required"] == ["url"]


def test_only_open_url_can_be_called_from_code() -> None:
    definitions = {name: tool.definition() for name, tool in CLIENT_TOOLS.items()}
    assert definitions["open_url"]["allowed_callers"] == ["code_execution_20260120"]
    for name, definition in definitions.items():
        assert "strict" not in definition
        if name != "open_url":
            assert "allowed_callers" not in definition


def test_unknown_tool_is_error() -> None:
    assert execute_client_tool("nope", {})[1] is True


def test_validation_error_is_error() -> None:
    assert execute_client_tool("chess_best_move", {})[1] is True


def test_invalid_fen_is_error() -> None:
    content, is_error = execute_client_tool("chess_best_move", {"fen": "not a fen"})
    assert is_error is True
    assert "invalid" in _text(content).lower()


def test_run_exception_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(_: object) -> list[dict]:
        raise RuntimeError("boom")

    tool = CLIENT_TOOLS["chess_best_move"]
    monkeypatch.setitem(
        CLIENT_TOOLS,
        "chess_best_move",
        type(tool)(tool.name, tool.description, tool.input_model, boom),
    )
    content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN})
    assert is_error is True
    assert "RuntimeError" in _text(content)


@pytest.mark.skipif(not HAS_STOCKFISH, reason="stockfish binary not installed")
def test_stockfish_finds_mate() -> None:
    content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN})
    assert is_error is False
    text = _text(content)
    assert "Rd8#" in text
    assert "mate in 1" in text


def test_extract_video_id() -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=3") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/embed/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("https://example.com") is None


def test_transcript_failure_suggests_search(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_video_id: str) -> list[tuple[float, str]]:
        raise ConnectionError("blocked")

    monkeypatch.setattr(youtube_module, "fetch_transcript", fail)
    content, is_error = execute_client_tool(
        "youtube_transcript", {"url": "https://youtu.be/abcdefghijk"}
    )
    assert is_error is True
    assert "web_search" in _text(content)
    assert "ConnectionError" in _text(content)


def test_transcript_formats_lines(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        youtube_module, "fetch_transcript", lambda _v: [(0.0, "hello"), (65.4, "world")]
    )
    content, is_error = execute_client_tool(
        "youtube_transcript", {"url": "https://youtu.be/abcdefghijk"}
    )
    assert is_error is False
    assert _text(content) == "[00:00] hello\n[01:05] world"


def test_frames_bad_url_is_error() -> None:
    content, is_error = execute_client_tool("youtube_frames", {"url": "https://example.com"})
    assert is_error is True
    assert content[0]["type"] == "text"


def test_frames_download_failure_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_a: object, **_k: object) -> str:
        raise OSError("no network")

    monkeypatch.setattr(youtube_module, "download_video", fail)
    content, is_error = execute_client_tool(
        "youtube_frames", {"url": "https://youtu.be/abcdefghijk", "max_frames": 99}
    )
    assert is_error is True
    assert "OSError" in _text(content)


def test_mated_score_wording() -> None:
    mated = chess.engine.PovScore(chess.engine.Mate(-3), chess.WHITE)
    winning = chess.engine.PovScore(chess.engine.Mate(2), chess.WHITE)
    assert chess_tool._format_score(mated) == "mated in 3"
    assert chess_tool._format_score(winning) == "mate in 2"


def test_transcript_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        youtube_module, "fetch_transcript", lambda _v: [(float(i), "x" * 100) for i in range(1000)]
    )
    content, is_error = execute_client_tool(
        "youtube_transcript", {"url": "https://youtu.be/abcdefghijk"}
    )
    text = _text(content)
    assert is_error is False
    assert text.endswith("\n[truncated]")
    assert len(text) <= youtube_module.MAX_TRANSCRIPT_CHARS + len("\n[truncated]")


@pytest.fixture
def clip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         "testsrc=duration=6:size=320x240:rate=5", str(path)],
        check=True, capture_output=True,
    )  # fmt: skip
    monkeypatch.setattr(youtube_module, "download_video", lambda *_a, **_k: path)
    return path


FRAMES_URL = "https://youtu.be/abcdefghijk"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_frames_success(clip: Path) -> None:
    content, is_error = execute_client_tool(
        "youtube_frames", {"url": FRAMES_URL, "every_s": 1.0, "max_frames": 4}
    )
    assert is_error is False
    texts = [b["text"] for b in content if b["type"] == "text"]
    images = [b for b in content if b["type"] == "image"]
    assert texts == ["[t=0s]", "[t=1s]", "[t=2s]", "[t=3s]"]
    assert len(images) == 4
    assert all(i["source"]["media_type"] == "image/jpeg" for i in images)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_frames_cap_is_24(clip: Path) -> None:
    content, is_error = execute_client_tool(
        "youtube_frames", {"url": FRAMES_URL, "every_s": 0.2, "max_frames": 99}
    )
    assert is_error is False
    assert sum(b["type"] == "image" for b in content) == 24


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_frames_respect_range(clip: Path) -> None:
    content, is_error = execute_client_tool(
        "youtube_frames", {"url": FRAMES_URL, "start_s": 2, "end_s": 5, "every_s": 1.0}
    )
    assert is_error is False
    texts = [b["text"] for b in content if b["type"] == "text"]
    assert texts == ["[t=2s]", "[t=3s]", "[t=4s]"]


def test_frames_size_cap_reason_reaches_model(monkeypatch: pytest.MonkeyPatch) -> None:
    message = "video not downloaded (over the 300 MB size cap or unavailable)"

    def capped(*_a: object, **_k: object) -> Path:
        raise ToolError(message)

    monkeypatch.setattr(youtube_module, "download_video", capped)
    content, is_error = execute_client_tool("youtube_frames", {"url": FRAMES_URL})
    assert is_error is True
    assert _text(content) == message


def _swap_run(monkeypatch: pytest.MonkeyPatch, name: str, run: Any) -> None:  # noqa: ANN401
    tool = CLIENT_TOOLS[name]
    replacement = type(tool)(tool.name, tool.description, tool.input_model, run)
    monkeypatch.setitem(CLIENT_TOOLS, name, replacement)


def test_tool_that_hangs_becomes_an_error_after_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def hang(_: object) -> list[dict]:
        release.wait(10)
        return [{"type": "text", "text": "too late"}]

    _swap_run(monkeypatch, "youtube_frames", hang)
    try:
        content, is_error = execute_client_tool(
            "youtube_frames", {"url": FRAMES_URL}, deadline_s=0.05
        )
    finally:
        release.set()
    assert is_error is True
    assert _text(content) == "youtube_frames took longer than 0.05 s"


def test_tool_deadline_is_four_minutes() -> None:
    assert config.TOOL_DEADLINE_S == 240.0
    assert execute_client_tool.__kwdefaults__ == {"from_code": False, "deadline_s": 240.0}


def test_tool_with_a_shorter_deadline_of_its_own_stops_at_that(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def hang(_: object) -> list[dict]:
        release.wait(10)
        return [{"type": "text", "text": "too late"}]

    tool = CLIENT_TOOLS["chess_best_move"]
    quick = type(tool)(tool.name, tool.description, tool.input_model, hang, deadline_s=0.05)
    monkeypatch.setitem(CLIENT_TOOLS, "chess_best_move", quick)
    try:
        content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN})
    finally:
        release.set()
    assert (_text(content), is_error) == ("chess_best_move took longer than 0.05 s", True)


def test_the_callers_deadline_wins_when_it_is_the_shorter_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()

    def hang(_: object) -> list[dict]:
        release.wait(10)
        return [{"type": "text", "text": "too late"}]

    tool = CLIENT_TOOLS["chess_best_move"]
    slow = type(tool)(tool.name, tool.description, tool.input_model, hang, deadline_s=60.0)
    monkeypatch.setitem(CLIENT_TOOLS, "chess_best_move", slow)
    try:
        content, is_error = execute_client_tool(
            "chess_best_move", {"fen": MATE_FEN}, deadline_s=0.05
        )
    finally:
        release.set()
    assert (_text(content), is_error) == ("chess_best_move took longer than 0.05 s", True)


def test_call_from_code_uses_the_run_for_code_when_the_tool_has_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def direct(_: object) -> list[dict]:
        return [{"type": "text", "text": "direct"}]

    def from_code(_: object) -> list[dict]:
        return [{"type": "text", "text": "from code"}]

    tool = CLIENT_TOOLS["chess_best_move"]
    both = type(tool)(tool.name, tool.description, tool.input_model, direct, from_code)
    monkeypatch.setitem(CLIENT_TOOLS, "chess_best_move", both)
    args = {"fen": MATE_FEN}
    assert _text(execute_client_tool("chess_best_move", args)[0]) == "direct"
    assert _text(execute_client_tool("chess_best_move", args, from_code=True)[0]) == "from code"
    assert both.definition()["allowed_callers"] == ["code_execution_20260120"]


def test_call_from_code_to_a_tool_without_a_run_for_code_runs_it_as_usual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _swap_run(monkeypatch, "chess_best_move", lambda _: [{"type": "text", "text": "direct"}])
    content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN}, from_code=True)
    assert (_text(content), is_error) == ("direct", False)


def test_tool_runs_on_a_daemon_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[threading.Thread] = []

    def run(_: object) -> list[dict]:
        seen.append(threading.current_thread())
        return [{"type": "text", "text": "done"}]

    _swap_run(monkeypatch, "chess_best_move", run)
    content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN})
    assert (_text(content), is_error) == ("done", False)
    # A daemon thread: one that never returns must not hold the process open at exit.
    assert seen[0] is not threading.current_thread()
    assert seen[0].daemon is True


def test_tool_error_from_the_worker_thread_keeps_its_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(_: object) -> list[dict]:
        raise ToolError("no legal moves in this position")

    _swap_run(monkeypatch, "chess_best_move", refuse)
    content, is_error = execute_client_tool("chess_best_move", {"fen": MATE_FEN})
    assert (_text(content), is_error) == ("no legal moves in this position", True)


class _RecordingAdapter(requests.adapters.BaseAdapter):
    """Answers every request with an empty 200 and keeps the timeout it was given."""

    def __init__(self) -> None:
        super().__init__()
        self.timeouts: list[object] = []

    def send(self, request: requests.PreparedRequest, **kwargs: Any) -> requests.Response:  # noqa: ANN401
        self.timeouts.append(kwargs.get("timeout"))
        response = requests.Response()
        response.status_code = 200
        response.request = request
        return response

    def close(self) -> None:
        return None


def test_transcript_session_puts_a_timeout_on_every_request() -> None:
    session = youtube_module.transcript_session()
    adapter = _RecordingAdapter()
    session.mount("https://", adapter)
    session.get("https://video.invalid/watch")
    session.post("https://video.invalid/player", json={"videoId": "abcdefghijk"})
    assert adapter.timeouts == [youtube_module.HTTP_TIMEOUT_S] * 2
    session.get("https://video.invalid/watch", timeout=3)
    assert adapter.timeouts[-1] == 3


def test_transcript_api_gets_the_session_and_still_sets_its_own_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[requests.Session] = []
    real_api = youtube_module.YouTubeTranscriptApi

    class Api(real_api):  # type: ignore[misc, valid-type]
        def __init__(self, **kwargs: Any) -> None:  # noqa: ANN401
            built.append(kwargs["http_client"])
            super().__init__(**kwargs)

        def list(self, video_id: str) -> list:  # type: ignore[override]
            raise LookupError("no network in tests")

    monkeypatch.setattr(youtube_module, "YouTubeTranscriptApi", Api)
    with pytest.raises(LookupError):
        youtube_module.fetch_transcript("abcdefghijk")
    (session,) = built
    assert type(session) is type(youtube_module.transcript_session())
    # The library adds its header to the session it is handed; requests' own stay too.
    assert session.headers["Accept-Language"] == "en-US"
    assert "User-Agent" in session.headers
