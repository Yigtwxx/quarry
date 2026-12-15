import logging
from pathlib import Path

import pytest
import requests

from quarry import course_api
from quarry.course_api import (
    SubmitReplyError,
    agent_code_url,
    download_task_file,
    fetch_questions,
    submit_answers,
)
from quarry.models import AnswerRecord, SubmitResult, Task, ToolCall, Usage


class FakeResponse:
    def __init__(self, status: int = 200, json_data: object = None, content: bytes = b"") -> None:
        self.status_code = status
        self._json = json_data
        self.content = content

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")

    def json(self) -> object:
        return self._json


class FakeSession:
    def __init__(self, response: FakeResponse | Exception) -> None:
        self.response = response
        self.gets: list[tuple[str, float]] = []
        self.posts: list[tuple[str, object, float]] = []

    def get(self, url: str, timeout: float) -> FakeResponse:
        self.gets.append((url, timeout))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    def post(self, url: str, json: object, timeout: float) -> FakeResponse:
        self.posts.append((url, json, timeout))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def test_fetch_questions_parses_tasks() -> None:
    data = [{"task_id": "t1", "question": "Q?", "file_name": "", "Level": "1"}]
    session = FakeSession(FakeResponse(200, data))
    assert fetch_questions(session) == [Task("t1", "Q?", "")]  # type: ignore[arg-type]
    assert session.gets[0][0].endswith("/questions")


def test_download_task_file_writes_basename(tmp_path: Path) -> None:
    session = FakeSession(FakeResponse(200, content=b"print(1)"))
    task = Task("t1", "Q?", "../evil.py")
    path = download_task_file(task, tmp_path / "dest", session)  # type: ignore[arg-type]
    assert path == tmp_path / "dest" / "evil.py"
    assert path.read_bytes() == b"print(1)"
    assert session.gets[0][0].endswith("/files/t1")


def test_download_task_file_missing_returns_none(tmp_path: Path) -> None:
    task = Task("t1", "Q?", "a.txt")
    not_found = FakeSession(FakeResponse(404))
    assert download_task_file(task, tmp_path, not_found) is None  # type: ignore[arg-type]
    empty = FakeSession(FakeResponse(200, content=b""))
    assert download_task_file(task, tmp_path, empty) is None  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []


def test_download_task_file_network_error_returns_none(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    session = FakeSession(requests.ConnectionError("https://x/?token=secret"))
    task = Task("t1", "Q?", "a.txt")
    with caplog.at_level(logging.WARNING):
        assert download_task_file(task, tmp_path, session) is None  # type: ignore[arg-type]
    assert "t1" in caplog.text
    assert "ConnectionError" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_download_skips_when_no_usable_file_name(tmp_path: Path, name: str) -> None:
    session = FakeSession(FakeResponse(200, content=b"x"))
    assert download_task_file(Task("t1", "Q?", name), tmp_path, session) is None  # type: ignore[arg-type]
    assert session.gets == []


def test_submit_answers_payload() -> None:
    result = {"score": 5.0, "correct_count": 1, "total_attempted": 1, "message": "ok"}
    session = FakeSession(FakeResponse(200, result))
    record = _record()
    url = agent_code_url("Yigtwx/quarry")
    out = submit_answers("Yigtwx", url, [record], session)  # type: ignore[arg-type]
    assert out == SubmitResult(5.0, 1, 1, "ok")
    assert session.posts[0][1] == {
        "username": "Yigtwx",
        "agent_code": "https://huggingface.co/spaces/Yigtwx/quarry/tree/main",
        "answers": [{"task_id": "t1", "submitted_answer": "4"}],
    }
    assert session.posts[0][0].endswith("/submit")


def test_submit_answers_http_error_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(course_api.time, "sleep", lambda s: None)
    session = FakeSession(FakeResponse(500))
    with pytest.raises(requests.HTTPError):
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert len(session.posts) == course_api.SUBMIT_ATTEMPTS


class FlakySession(FakeSession):
    """Fails with each given response or exception in turn, then answers normally."""

    def __init__(self, failures: list[FakeResponse | Exception], last: FakeResponse) -> None:
        super().__init__(last)
        self.failures = failures

    def post(self, url: str, json: object, timeout: float) -> FakeResponse:
        if self.failures:
            self.posts.append((url, json, timeout))
            failure = self.failures.pop(0)
            if isinstance(failure, Exception):
                raise failure
            return failure
        return super().post(url, json, timeout)


def test_submit_answers_repeats_the_same_body_after_a_server_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(course_api.time, "sleep", lambda s: None)
    result = {"score": 5.0, "correct_count": 1, "total_attempted": 1, "message": "ok"}
    session = FlakySession(
        [requests.ConnectionError(), FakeResponse(503)], FakeResponse(200, result)
    )
    out = submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert out.score == 5.0
    assert len(session.posts) == 3
    assert session.posts[0][1] == session.posts[1][1] == session.posts[2][1]


def test_submit_answers_waits_longer_before_each_new_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[float] = []
    monkeypatch.setattr(course_api.time, "sleep", waits.append)
    session = FakeSession(FakeResponse(503))
    with pytest.raises(requests.HTTPError):
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert waits == [5, 15, 30, 60]
    assert len(session.posts) == 5


def test_submit_answers_does_not_repeat_a_rejected_request() -> None:
    session = FakeSession(FakeResponse(422))
    with pytest.raises(requests.HTTPError):
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert len(session.posts) == 1


def test_submit_answers_repeats_a_rate_limited_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(course_api.time, "sleep", lambda s: None)
    result = {"score": 5.0, "correct_count": 1, "total_attempted": 1, "message": "ok"}
    session = FlakySession([FakeResponse(429)], FakeResponse(200, result))
    out = submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert out.correct_count == 1
    assert len(session.posts) == 2
    assert session.posts[0][1] == session.posts[1][1]


def test_submit_answers_gives_up_on_a_lasting_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(course_api.time, "sleep", lambda s: None)
    session = FakeSession(FakeResponse(429))
    with pytest.raises(requests.HTTPError):
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert len(session.posts) == course_api.SUBMIT_ATTEMPTS


@pytest.mark.parametrize(
    "body",
    [
        None,
        [],
        "accepted",
        7,
        {"score": 5.0},
        {"score": "high", "correct_count": 1, "total_attempted": 1, "message": "ok"},
        {"score": 5.0, "correct_count": None, "total_attempted": 1, "message": "ok"},
    ],
)
def test_submit_answers_reply_of_the_wrong_shape_is_one_error_type(body: object) -> None:
    session = FakeSession(FakeResponse(200, body))
    with pytest.raises(SubmitReplyError) as caught:
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]
    assert isinstance(caught.value, ValueError)
    assert len(session.posts) == 1  # the answers were taken; sending them again helps nobody


def test_submit_answers_reply_that_is_not_json_is_the_same_error() -> None:
    class NotJson(FakeResponse):
        def json(self) -> object:
            raise requests.JSONDecodeError("Expecting value", "<html>", 0)

    session = FakeSession(NotJson(200))
    with pytest.raises(SubmitReplyError):
        submit_answers("u", "url", [_record()], session)  # type: ignore[arg-type]


def _record() -> AnswerRecord:
    return AnswerRecord(
        task_id="t1",
        question="2+2?",
        answer="4",
        status="ok",
        tool_calls=[
            ToolCall("web_search", "server", "query", True, 1.5),
            ToolCall("chess", "client", "fen", False),
        ],
        usage=Usage(10, 20, 30, 40, 2),
        cost_usd=0.12,
        duration_s=33.3,
        error=None,
        started_at=1_700_000_000.5,
    )


def test_answer_record_json_roundtrip() -> None:
    r = _record()
    assert AnswerRecord.from_json(r.to_json()) == r


def test_answer_record_from_json_without_timing_keys() -> None:
    data = _record().to_json()
    del data["started_at"]
    for call in data["tool_calls"]:
        del call["at_s"]
    r = AnswerRecord.from_json(data)
    assert r.started_at == 0.0
    assert all(c.at_s == 0.0 for c in r.tool_calls)


def test_usage_add_sums_every_field() -> None:
    u = Usage(1, 2, 3, 4, 5)
    u.add(Usage(10, 20, 30, 40, 50))
    assert u == Usage(11, 22, 33, 44, 55)
