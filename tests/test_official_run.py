import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import official_run  # noqa: E402

from quarry.agent import AgentEvent  # noqa: E402
from quarry.course_api import SubmitReplyError  # noqa: E402
from quarry.models import AnswerRecord, SubmitResult, Task  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402

TASKS = [Task("q1", "one", ""), Task("q2", "two", "two.csv"), Task("q3", "three", "")]
ARGV = ["--username", "someone", "--space", "someone/agent"]
Sent = list[tuple[str, str, list[AnswerRecord]]]


@pytest.fixture
def sent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sent:
    calls: Sent = []

    def submit(username: str, code: str, records: Sequence[AnswerRecord]) -> SubmitResult:
        calls.append((username, code, list(records)))
        return SubmitResult(100.0, 3, 3, "Score saved.")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(official_run, "fetch_questions", lambda: list(TASKS))
    monkeypatch.setattr(official_run, "fetch_task_file", lambda task, folder: folder / "two.csv")
    monkeypatch.setattr(official_run, "submit_answers", submit)
    return calls


def _solver(solved: list[str], failing: Sequence[str] = ()) -> official_run.OfficialSolveFactory:
    def make(files: dict[str, Path]) -> Callable[[Callable[[AgentEvent], None]], SolveFn]:
        def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
            def solve(task: Task) -> AnswerRecord:
                solved.append(task.task_id)
                if task.task_id in failing:
                    raise RuntimeError("no")
                return AnswerRecord(task.task_id, task.question, f"a-{task.task_id}", "ok")

            return solve

        return factory

    return make


def test_every_answer_is_sent_once_in_question_order(
    sent: Sent, capsys: pytest.CaptureFixture[str]
) -> None:
    assert official_run.main(ARGV, _solver([])) == 0
    [(username, code, records)] = sent
    assert username == "someone"
    assert code == "https://huggingface.co/spaces/someone/agent/tree/main"
    assert [(r.task_id, r.answer) for r in records] == [
        ("q1", "a-q1"),
        ("q2", "a-q2"),
        ("q3", "a-q3"),
    ]
    assert "3 of 3 correct" in capsys.readouterr().out


def test_answers_of_an_earlier_run_are_not_reused(sent: Sent) -> None:
    solved: list[str] = []
    official_run.main(ARGV, _solver(solved))
    official_run.main(ARGV, _solver(solved))
    assert sorted(solved) == ["q1", "q1", "q2", "q2", "q3", "q3"]


def test_a_missing_attachment_stops_the_run_before_any_question(
    sent: Sent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(official_run, "fetch_task_file", lambda task, folder: None)
    solved: list[str] = []
    assert official_run.main(ARGV, _solver(solved)) == 1
    assert solved == []
    assert sent == []


def test_a_broken_run_is_not_sent(sent: Sent) -> None:
    assert official_run.main(ARGV, _solver([], failing=["q1"])) == 1
    assert sent == []


@pytest.mark.parametrize("error", [requests.ConnectionError("secret"), SubmitReplyError("x")])
def test_a_failed_submission_is_reported_without_details(
    sent: Sent,
    error: Exception,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def submit(*_: object) -> SubmitResult:
        raise error

    monkeypatch.setattr(official_run, "submit_answers", submit)
    assert official_run.main(ARGV, _solver([])) == 1
    out = capsys.readouterr().out
    assert type(error).__name__ in out
    assert "secret" not in out


def test_username_and_space_must_be_given(sent: Sent) -> None:
    with pytest.raises(SystemExit):
        official_run.main([], _solver([]))
    assert sent == []
