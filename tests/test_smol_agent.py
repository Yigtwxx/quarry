import base64
import io
import json
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import docx
import pandas as pd
import pptx
import pytest
from PIL import Image
from smolagents import WebSearchTool
from smolagents.models import ChatMessage, MessageRole, Model
from smolagents.monitoring import TokenUsage

from quarry.agent import AgentEvent
from quarry.attachments import MAX_TEXT_CHARS
from quarry.config import BLOCKED_DOMAINS, EFFORT, MAX_TOKENS
from quarry.models import Task, Usage
from quarry.prompts import ANSWER_RULES, SYSTEM_PROMPT
from quarry.tools import CLIENT_TOOLS
from quarry.tools.errors import ToolError
from quarry_smol import agent as smol_agent
from quarry_smol import tools as smol_tools
from quarry_smol.agent import INSTRUCTIONS, ClaudeModel, SmolAgent
from quarry_smol.files import load_attachment

TASK = Task("t1", "How many sides has a hexagon?")


class Script(Model):
    """Plays back code the model would have written, one string per step."""

    def __init__(self, *steps: str | Exception) -> None:
        super().__init__(model_id="script")
        self.steps: Iterator[str | Exception] = iter(steps)
        self.seen: list[list[ChatMessage]] = []

    def generate(self, messages: list[ChatMessage], **_: object) -> ChatMessage:
        self.seen.append(list(messages))
        step = next(self.steps)
        if isinstance(step, Exception):
            raise step
        content = f"Thought: go\n<code>\n{step}\n</code>"
        return ChatMessage(MessageRole.ASSISTANT, content, token_usage=TokenUsage(1, 1))


def solve(script: Script, task: Task = TASK, **kwargs: Any) -> Any:  # noqa: ANN401
    attachment = kwargs.pop("attachment", None)
    on_event = kwargs.pop("on_event", None)
    return SmolAgent(lambda usage: script, **kwargs).solve(task, attachment, on_event)


def shown(message: ChatMessage) -> str:
    return "".join(p.get("text", "") for p in message.content if isinstance(p, dict))


def images(messages: list[ChatMessage]) -> list[Image.Image]:
    return [
        part["image"]
        for message in messages
        for part in message.content
        if isinstance(part, dict) and part["type"] == "image"
    ]


# The answer


def test_final_answer_becomes_a_normalised_record() -> None:
    events: list[AgentEvent] = []
    record = solve(Script('final_answer(" Six. ")'), on_event=events.append)
    assert (record.task_id, record.answer, record.status) == ("t1", "Six", "ok")
    assert [e.kind for e in events] == ["start", "answer"]


@pytest.mark.parametrize(("code", "answer"), [("6", "6"), ("['a', 'b']", "a, b")])
def test_answers_that_are_not_strings(code: str, answer: str) -> None:
    assert solve(Script(f"final_answer({code})")).answer == answer


def test_an_empty_answer_is_no_answer() -> None:
    assert solve(Script('final_answer("")')).status == "no_answer"


def test_running_out_of_steps_is_no_answer() -> None:
    # The framework then asks once more for an answer; that text is not one we asked for.
    record = solve(Script("x = 1", "x = 2", 'final_answer("6")'), max_steps=2)
    assert (record.status, record.answer, record.error) == ("no_answer", "", "max_steps")


def test_a_failed_model_call_keeps_only_the_class_name() -> None:
    record = solve(Script(ConnectionError("https://api.example/?key=sk-secret")))
    assert (record.status, record.error) == ("error", "ConnectionError")


def test_the_deadline_stops_the_run() -> None:
    record = solve(Script(*["x = 1"] * 5), deadline_s=0.0)
    assert record.status == "timeout"
    assert record.error is None


# The prompt


def test_both_agents_get_the_same_answer_rules() -> None:
    assert ANSWER_RULES in SYSTEM_PROMPT
    assert ANSWER_RULES in INSTRUCTIONS
    assert "never look up GAIA answer keys" in INSTRUCTIONS


def test_instructions_name_only_tools_this_agent_has() -> None:
    for absent in ("web_fetch", "code_execution", "FINAL ANSWER", "await"):
        assert absent not in INSTRUCTIONS
    script = Script('final_answer("6")')
    solve(script)
    system = shown(script.seen[0][0])
    assert INSTRUCTIONS in system
    for name in (*CLIENT_TOOLS, "web_search", "visit_webpage"):
        assert f"def {name}(" in system


# The tools


def test_client_tools_run_through_the_shared_code(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict[str, Any], bool]] = []

    def execute(
        name: str, raw: dict[str, Any], *, from_code: bool = False
    ) -> tuple[list[dict[str, Any]], bool]:
        calls.append((name, raw, from_code))
        return [{"type": "text", "text": "Best move: Qh7#"}], False

    monkeypatch.setattr(smol_tools, "execute_client_tool", execute)
    script = Script(
        'print(chess_best_move("FEN 1"))', 'final_answer(chess_best_move(fen="FEN 2")[11:])'
    )
    record = solve(script)
    assert calls == [
        ("chess_best_move", {"fen": "FEN 1"}, True),
        ("chess_best_move", {"fen": "FEN 2"}, True),
    ]
    assert record.answer == "Qh7#"
    assert [(c.name, c.kind, c.ok) for c in record.tool_calls] == [
        ("chess_best_move", "client", True)
    ] * 2


def test_a_tool_error_reaches_the_model_and_the_trace() -> None:
    script = Script('chess_best_move(fen="nonsense")', 'final_answer("6")')
    record = solve(script)
    assert [c.ok for c in record.tool_calls] == [False]
    assert "invalid FEN" in shown(script.seen[1][-1])
    assert record.status == "ok"


def test_open_url_gives_the_script_a_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    page = {"status": 200, "text": '{"n": 6}'}
    monkeypatch.setattr(
        smol_tools,
        "execute_client_tool",
        lambda *a, **k: ([{"type": "text", "text": json.dumps(page)}], False),
    )
    code = "import json\nfinal_answer(json.loads(open_url('https://x.org')['text'])['n'])"
    assert solve(Script(code)).answer == "6"


def _jpeg(colour: str) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), colour).save(buffer, "JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_video_frames_reach_the_model_as_images(monkeypatch: pytest.MonkeyPatch) -> None:
    def execute(*_: object, **__: object) -> tuple[list[dict[str, Any]], bool]:
        blocks: list[dict[str, Any]] = []
        for at, colour in ((0, "red"), (2, "blue")):
            source = {"type": "base64", "media_type": "image/jpeg", "data": _jpeg(colour)}
            blocks += [{"type": "text", "text": f"[t={at}s]"}, {"type": "image", "source": source}]
        return blocks, False

    monkeypatch.setattr(smol_tools, "execute_client_tool", execute)
    script = Script(
        'print(youtube_frames(url="https://youtu.be/x", max_frames=2))',
        "x = 1",
        'final_answer("6")',
    )
    solve(script)
    assert images(script.seen[0]) == []
    assert [i.size for i in images(script.seen[1])] == [(8, 8), (8, 8)]
    assert "[t=0s]" in "".join(shown(m) for m in script.seen[1])
    assert len(images(script.seen[2])) == 2  # attached to one step, not to every later one


def test_visit_webpage_uses_the_guarded_fetcher(monkeypatch: pytest.MonkeyPatch) -> None:
    def fetch(url: str, max_chars: int) -> dict[str, Any]:
        if "missing" in url:
            return {"status": 404, "text": "<p>gone</p>"}
        return {"status": 200, "text": "<h1>Hexagon</h1><p>Six <b>sides</b></p>"}

    monkeypatch.setattr(smol_tools, "fetch_url", fetch)
    tool = smol_tools.VisitWebpage()
    assert "Six **sides**" in tool(url="https://x.org")
    assert "404" in tool(url="https://x.org/missing")


@pytest.mark.parametrize("domain", BLOCKED_DOMAINS)
def test_visit_webpage_refuses_blocked_domains(domain: str) -> None:
    assert "blocked domain" in smol_tools.VisitWebpage()(url=f"https://{domain}/datasets/x")


def test_a_page_that_did_not_open_is_a_failed_call_in_the_trace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(smol_tools, "fetch_url", lambda *_: {"status": 404, "text": ""})
    record = solve(Script('print(visit_webpage("https://x.org"))', 'final_answer("6")'))
    assert [(c.name, c.ok) for c in record.tool_calls] == [("visit_webpage", False)]


def test_visit_webpage_does_not_point_to_a_tool_that_is_not_there(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fetch(url: str, max_chars: int) -> dict[str, Any]:
        raise ToolError("open_url reads text only" + smol_tools.WEB_FETCH_HINT)

    monkeypatch.setattr(smol_tools, "fetch_url", fetch)
    assert "web_fetch" not in smol_tools.VisitWebpage()(url="https://x.org/a.pdf")


def test_web_search_drops_blocked_results(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [
        {"title": "a", "link": "https://huggingface.co/datasets/x", "description": ""},
        {"title": "b", "link": "https://sub.hf.space/", "description": ""},
        {"title": "c", "link": "https://example.org/", "description": ""},
    ]
    monkeypatch.setattr(WebSearchTool, "search", lambda self, query: found)
    monkeypatch.setattr(smol_tools, "SEARCH_INTERVAL_S", 0.0)
    text = smol_tools.WebSearch()(query="q")
    assert "example.org" in text
    assert "huggingface" not in text and "hf.space" not in text


def test_searches_are_spaced_out(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [{"title": "c", "link": "https://example.org/", "description": ""}]
    monkeypatch.setattr(WebSearchTool, "search", lambda self, query: found)
    monkeypatch.setattr(smol_tools, "SEARCH_INTERVAL_S", 0.05)
    start = time.monotonic()
    for _ in range(3):
        smol_tools.WebSearch()(query="q")  # a tool per task: the gap is shared between them
    assert time.monotonic() - start >= 0.1


# Attachments


def test_text_attachment_goes_into_the_question(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("print(6)")
    script = Script('final_answer("6")')
    solve(script, attachment=load_attachment(tmp_path / "a.py"))
    question = shown(script.seen[0][1])
    assert "print(6)" in question
    assert TASK.question in question
    assert "container" not in question


def test_image_attachment_goes_along_as_an_image(tmp_path: Path) -> None:
    Image.new("RGB", (5, 4)).save(tmp_path / "board.png")
    script = Script('final_answer("6")')
    solve(script, attachment=load_attachment(tmp_path / "board.png"))
    assert [i.size for i in images(script.seen[0])] == [(5, 4)]


def test_audio_attachment_is_transcribed(tmp_path: Path) -> None:
    (tmp_path / "a.mp3").write_bytes(b"x")
    attachment = load_attachment(tmp_path / "a.mp3", transcribe=lambda path: "six sides")
    assert "six sides" in attachment.text


def _xlsx(path: Path) -> None:
    with pd.ExcelWriter(path) as writer:
        pd.DataFrame({"n": [1, 5]}).to_excel(writer, sheet_name="One", index=False)
        pd.DataFrame({"city": ["Rome, Italy"]}).to_excel(writer, sheet_name="Two", index=False)


def _docx(path: Path) -> None:
    document = docx.Document()
    document.add_paragraph("before")
    document.add_table(1, 2).rows[0].cells[1].text = "in a table"
    document.add_paragraph("after")
    document.save(str(path))


def _pptx(path: Path) -> None:
    slides = pptx.Presentation()
    for title in ("first", "second"):
        slides.slides.add_slide(slides.slide_layouts[5]).shapes.title.text = title
    slides.save(str(path))


def _pdf(path: Path) -> None:
    page = Image.new("RGB", (20, 20))
    page.save(path, "PDF")


@pytest.mark.parametrize(
    ("name", "write", "expected"),
    [
        ("t.xlsx", _xlsx, ["Sheet One", "n\n1\n5", "Sheet Two", '"Rome, Italy"']),
        ("t.docx", _docx, ["before", "in a table", "after"]),
        ("t.pptx", _pptx, ["Slide 1\nfirst", "Slide 2\nsecond"]),
        ("t.pdf", _pdf, ["Page 1"]),
        ("t.jsonld", lambda path: path.write_text('{"a": 6}'), ['{"a": 6}']),
    ],
)
def test_other_files_are_read_for_the_agent(
    tmp_path: Path, name: str, write: Callable[[Path], object], expected: list[str]
) -> None:
    write(tmp_path / name)
    attachment = load_attachment(tmp_path / name)
    places = [attachment.text.index(part) for part in expected]
    assert places == sorted(places)  # in the order of the document
    assert name in attachment.text
    assert str(tmp_path) not in attachment.text  # a full path would carry the user's name


def test_a_file_nobody_can_read_is_an_error(tmp_path: Path) -> None:
    (tmp_path / "a.bin").write_bytes(b"\xff\xfe\x00\x81")
    with pytest.raises(UnicodeDecodeError):
        load_attachment(tmp_path / "a.bin")


def test_code_gets_the_whole_text_of_a_long_file(tmp_path: Path) -> None:
    (tmp_path / "a.csv").write_text("n\n" + "1\n" * MAX_TEXT_CHARS)
    attachment = load_attachment(tmp_path / "a.csv")
    assert len(attachment.text) < MAX_TEXT_CHARS + 500
    assert "[truncated]" in attachment.text
    code = (
        "import csv\nrows = list(csv.reader(attached_file.splitlines()))\nfinal_answer(len(rows))"
    )
    assert solve(Script(code), attachment=attachment).answer == str(MAX_TEXT_CHARS + 1)


@pytest.mark.parametrize("module", ["pandas", "openpyxl", "requests", "os", "codecs"])
def test_code_cannot_import_what_opens_files_or_urls(tmp_path: Path, module: str) -> None:
    # pandas reads local paths and URLs, which would go around the blocked domains.
    _xlsx(tmp_path / "t.xlsx")
    script = Script(f"import {module}", 'final_answer("blocked")')
    attachment = load_attachment(tmp_path / "t.xlsx")
    assert solve(script, attachment=attachment).answer == "blocked"
    assert "not allowed" in shown(script.seen[1][-1])


# The model


def _response(finish: str = "stop", **usage: int) -> Any:  # noqa: ANN401
    message = SimpleNamespace(role="assistant", content="<code>x</code>", tool_calls=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish)],
        usage=SimpleNamespace(**usage),
    )


def _claude(monkeypatch: pytest.MonkeyPatch, response: Any) -> tuple[Any, Usage, dict[str, Any]]:  # noqa: ANN401
    sent: dict[str, Any] = {}

    def completion(**kwargs: Any) -> Any:  # noqa: ANN401
        sent.update(kwargs)
        return response

    usage = Usage()
    model = ClaudeModel(usage)
    monkeypatch.setattr(model, "client", SimpleNamespace(completion=completion))
    return model, usage, sent


def test_claude_is_called_with_the_settings_of_the_other_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    response = _response(prompt_tokens=1, completion_tokens=1)
    model, _, sent = _claude(monkeypatch, response)
    model.generate([ChatMessage(MessageRole.USER, [{"type": "text", "text": "hi"}])])
    assert sent["model"] == "anthropic/claude-opus-5-5"
    assert sent["reasoning_effort"] == EFFORT
    assert sent["max_tokens"] == MAX_TOKENS
    assert "temperature" not in sent


def test_cached_tokens_are_counted_apart(monkeypatch: pytest.MonkeyPatch) -> None:
    # LiteLLM's prompt_tokens include the cached ones, which have prices of their own.
    response = _response(
        prompt_tokens=1000,
        completion_tokens=50,
        cache_read_input_tokens=700,
        cache_creation_input_tokens=200,
    )
    model, usage, _ = _claude(monkeypatch, response)
    for _ in range(2):
        model.generate([ChatMessage(MessageRole.USER, [{"type": "text", "text": "hi"}])])
    assert usage == Usage(200, 100, 1400, 400)


def test_a_refusal_ends_the_run(monkeypatch: pytest.MonkeyPatch) -> None:
    response = _response("content_filter", prompt_tokens=10, completion_tokens=0)

    def make_model(usage: Usage) -> ClaudeModel:
        model = ClaudeModel(usage)
        client = SimpleNamespace(completion=lambda **_: response)
        monkeypatch.setattr(model, "client", client)
        return model

    record = SmolAgent(make_model).solve(TASK)
    assert record.status == "refusal"
    assert record.usage.input_tokens == 10
    assert record.cost_usd > 0


def test_litellm_does_not_read_dotenv_or_fetch_its_price_list() -> None:
    assert os.environ["LITELLM_MODE"] == "PRODUCTION"
    assert os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] == "True"


def test_solve_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise OSError("/Users/someone/private")

    monkeypatch.setattr(smol_agent, "CodeAgent", broken)
    record = solve(Script())
    assert (record.status, record.error) == ("error", "OSError")
