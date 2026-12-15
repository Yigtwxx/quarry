import json
import os
import sys
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402
from quarry import pipeline  # noqa: E402
from quarry.agent import SERVER_TOOLS, AgentEvent  # noqa: E402
from quarry.attachments import Attachment  # noqa: E402
from quarry.course_api import SubmitReplyError  # noqa: E402
from quarry.models import AnswerRecord, Task, ToolCall  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402
from quarry.tools import CLIENT_TOOLS  # noqa: E402
from quarry.tools.errors import ToolError  # noqa: E402
from quarry.ui import (  # noqa: E402
    OfficialRun,
    RunningTask,
    account_html,
    block_field_svg,
    can_run,
    official_html,
    official_timeline_html,
    ordered_answers,
    page_title,
    progress_html,
    records_table,
    should_submit,
    status_html,
    table_html,
    timeline_html,
    trace_html,
    trace_markdown,
)

TASKS = [Task("t1", "first question"), Task("t2", "second question"), Task("t3", "third question")]
OWNER = SimpleNamespace(username="Yigtwx")
HOSTILE = "<script>alert(1)</script>"


def _record(task_id: str, status: str = "ok", answer: str = "42") -> AnswerRecord:
    return AnswerRecord(task_id, f"question {task_id}", answer, status)  # type: ignore[arg-type]


def _running(started_at: float, step: str = "web_search · something") -> RunningTask:
    return RunningTask(started_at, [], [], step)


@pytest.fixture
def owner_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUARRY_OWNER", "Yigtwx")
    monkeypatch.delenv("QUARRY_LIMIT", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)


def _refuse_client() -> None:
    raise AssertionError("no API client may be created here")


def _refuse_submit(*args: object, **kwargs: object) -> None:
    raise AssertionError("nothing may be submitted here")


# --- pure helpers -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("username", "owner", "expected"),
    [
        (None, "Yigtwx", False),
        ("someone", "Yigtwx", False),
        ("yigtwx", "Yigtwx", True),
        ("Yigtwx", None, False),
        ("", "", False),
    ],
)
def test_can_run(username: str | None, owner: str | None, expected: bool) -> None:
    assert can_run(username, owner) is expected


def test_records_table_marks_running_and_waiting() -> None:
    frame = records_table(TASKS, {"t1": _record("t1")}, {"t2"})
    assert list(frame.columns) == [
        "Task",
        "Question",
        "Status",
        "Answer",
        "Tools",
        "Time (s)",
        "Cost ($)",
    ]
    assert list(frame["Status"]) == ["answered", "solving", "waiting"]
    assert list(frame["Task"]) == ["t-01", "t-02", "t-03"]
    assert list(frame["Answer"]) == ["42", "", ""]


def test_records_table_counts_tools_and_marks_failed_ones() -> None:
    record = _record("t1")
    record.tool_calls = [
        ToolCall("web_search", "server", "web_search a"),
        ToolCall("web_search", "server", "web_search b"),
        ToolCall("youtube_frames", "client", "youtube_frames c", ok=False),
    ]
    frame = records_table(TASKS[:1], {"t1": record}, set())
    assert frame["Tools"][0] == "search ×2, frames ✕"


def test_submission_includes_every_task() -> None:
    answers = ordered_answers(TASKS, {"t2": _record("t2", answer="Paris")})
    assert [a.task_id for a in answers] == ["t1", "t2", "t3"]
    assert [a.answer for a in answers] == ["", "Paris", ""]
    assert [a.status for a in answers] == ["error", "ok", "error"]


def _mixed(ok: int, error: int, other: int = 0) -> list[AnswerRecord]:
    statuses = ["ok"] * ok + ["error"] * error + ["no_answer"] * other
    return [_record(f"t{i}", status, "") for i, status in enumerate(statuses)]


def test_should_submit_needs_one_ok_record() -> None:
    assert should_submit([_record("a", "timeout", ""), _record("b", "no_answer", "")]) is False
    assert should_submit(_mixed(ok=1, error=0, other=3)) is True
    assert should_submit([]) is False


@pytest.mark.parametrize(
    ("ok", "error", "other", "expected"),
    [
        (15, 5, 0, True),  # exactly a quarter failed
        (14, 6, 0, False),
        (3, 1, 0, True),
        (1, 1, 0, False),
        (2, 0, 18, True),  # questions without an answer are not failures of the run
        (0, 20, 0, False),
    ],
)
def test_should_submit_refuses_a_run_where_over_a_quarter_failed(
    ok: int, error: int, other: int, expected: bool
) -> None:
    assert should_submit(_mixed(ok, error, other)) is expected


def test_timeline_positions() -> None:
    t0 = 1_000_000.0
    finished = AnswerRecord("a", "q", "x", "ok", duration_s=120.0, started_at=t0 + 60)
    page = timeline_html([finished], {"b": _running(t0 + 120)}, 3, t0, t0 + 240)
    assert "left: 12.5%; width: 25%; background: #d0d3d8" in page
    assert "left: 25%; width: 25%; background: #bcff2f" in page
    # An 8-minute axis: the last label is "8 min" and there is no ninth minute.
    assert "8 min" in page and "9 min" not in page
    assert page.count("waiting") == 1


def test_timeline_axis_grows_past_eight_minutes() -> None:
    t0 = 1_000_000.0
    page = timeline_html([], {"b": _running(t0)}, 1, t0, t0 + 8 * 60 + 1)
    assert "9 min" in page


def test_timeline_puts_tool_ticks_inside_the_bar() -> None:
    t0 = 1_000_000.0
    record = AnswerRecord("a", "q", "x", "ok", duration_s=100.0, started_at=t0)
    record.tool_calls = [
        ToolCall("web_search", "server", "s", at_s=25.0),
        ToolCall("youtube_frames", "client", "f", ok=False, at_s=50.0),
    ]
    page = timeline_html([record], {}, 1, t0, t0 + 100)
    assert "left: 25%; top: 0; height: 6px; width: 1.5px; background: #08090a" in page
    assert "left: 50%; top: -4px; height: 14px; width: 3px; background: #ff6b5e" in page


def test_block_field_draws_each_state() -> None:
    svg = block_field_svg(["done", "done", "run", "wait"], {1})
    assert svg.count('stroke="#bcff2f"') == 3  # the three faces of the block in progress
    assert svg.count('stroke-dasharray="3 3"') == 1  # the waiting footprint
    assert svg.count("<circle") == 1  # the task that recovered from a failed tool call
    assert ">t-03<" in svg


def test_block_field_geometry() -> None:
    svg = block_field_svg(["done"] * 20, set())
    # The top face of the first block, at column 0, row 0.
    assert 'points="300.0,29.0 326.0,44.0 300.0,59.0 274.0,44.0"' in svg
    assert svg.count("<polygon") == 60


def test_headline_uses_number_words() -> None:
    order = [f"t{i}" for i in range(20)]
    records = [_record(f"t{i}") for i in range(12)]
    running = {f"t{i}": _running(100.0, "web_search · x") for i in range(12, 16)}
    page = progress_html(records, running, 20, 100.0, 472.0, order=order)
    assert "Twelve of twenty answered." in page
    assert "Four more are in progress, using web search." in page
    assert "06:12" in page
    assert ">t-13<" in page and ">t-16<" in page


def test_progress_before_a_run_shows_twenty_waiting_blocks() -> None:
    page = progress_html([], {}, 0, 0.0, 0.0)
    assert page.count('stroke-dasharray="3 3"') == 20
    assert "#bcff2f" not in page.split("<figcaption")[0]  # lime is for tasks in progress only


def test_untrusted_text_is_escaped() -> None:
    record = AnswerRecord("t1", HOSTILE, HOSTILE, "ok", error=HOSTILE)
    record.tool_calls = [ToolCall(HOSTILE, "client", f"{HOSTILE} {HOSTILE}", ok=False)]
    tasks = [Task("t1", HOSTILE)]
    pages = [
        progress_html([record], {"t2": _running(1.0, f"{HOSTILE} · {HOSTILE}")}, 2, 0.0, 5.0),
        timeline_html([record], {}, 1, 0.0, 5.0),
        table_html(records_table(tasks, {"t1": record}, set())),
        trace_html(record, "t-01"),
        trace_markdown(record),
        status_html(HOSTILE),
        account_html(HOSTILE, "Yigtwx"),
    ]
    for page in pages:
        assert "<script" not in page
    assert "&lt;script&gt;" in pages[0]


def test_trace_markdown_cannot_be_broken_out_of() -> None:
    record = _record("t1", answer="**bold** [link](http://x) `code`")
    record.tool_calls = [ToolCall("web_search", "server", "web_search ](http://evil) ![img](x)")]
    text = trace_markdown(record)
    assert "[link](" not in text and "![img](" not in text
    assert "**bold**" not in text


# --- the run ------------------------------------------------------------------------------


class _CountingLock:
    """Stands in for RUN_LOCK and counts, so a second release cannot pass unnoticed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.acquired = 0
        self.released = 0

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        taken = self._lock.acquire(blocking, timeout)
        self.acquired += taken
        return taken

    def release(self) -> None:
        self.released += 1
        self._lock.release()

    def locked(self) -> bool:
        return self._lock.locked()


def _count_lock(monkeypatch: pytest.MonkeyPatch) -> _CountingLock:
    lock = _CountingLock()
    monkeypatch.setattr(app, "RUN_LOCK", lock)
    return lock


def _wait_until_free(lock: _CountingLock) -> None:
    assert lock.acquire(timeout=10), "the run never gave the lock back"
    lock.acquired -= 1
    lock._lock.release()


def _patch_run(
    monkeypatch: pytest.MonkeyPatch, solve: SolveFn | None = None, tasks: Sequence[Task] = TASKS
) -> None:
    """Replace the network and the model: invented tasks, a fake client, a fake solve."""
    monkeypatch.setattr(app, "fetch_questions", lambda: list(tasks))
    monkeypatch.setattr(app, "make_client", lambda: object())
    monkeypatch.setattr(app, "submit_answers", _refuse_submit)
    monkeypatch.setattr(app, "TICK_S", 0.05)
    if solve is not None:
        monkeypatch.setattr(
            app,
            "solve_task",
            lambda task, agent, work_dir, upload, fetch_file=None, on_event=None: solve(task),
        )


def _accept_submit(
    monkeypatch: pytest.MonkeyPatch, correct: int, total: int
) -> list[dict[str, object]]:
    """Let the run submit to a fake course API on a pretend Space; returns what was sent."""
    sent: list[dict[str, object]] = []

    def submit(username: str, agent_code: str, records: Sequence[AnswerRecord]) -> SimpleNamespace:
        sent.append({"username": username, "agent_code": agent_code, "records": list(records)})
        return SimpleNamespace(
            score=100 * correct / total,
            correct_count=correct,
            total_attempted=total,
            message=HOSTILE,
        )

    monkeypatch.setattr(app, "submit_answers", submit)
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    return sent


def test_non_owner_run_spends_nothing(owner_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = _count_lock(monkeypatch)
    monkeypatch.setattr(app, "make_client", _refuse_client)
    view = next(app.run_and_submit(SimpleNamespace(username="someone")))
    assert "only the owner" in view.status
    assert next(app.run_and_submit(None)).status == view.status
    assert (lock.acquired, lock.released) == (0, 0)


def test_second_run_is_refused(owner_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = _count_lock(monkeypatch)
    monkeypatch.setattr(app, "make_client", _refuse_client)
    assert lock.acquire(blocking=False)
    views = list(app.run_and_submit(OWNER))
    assert len(views) == 1
    assert "in progress" in views[0].status
    assert "submits by itself" in views[0].status
    assert lock.locked() and lock.released == 0  # the first run's lock is not ours to free


def test_all_failed_run_does_not_submit(owner_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def only_errors(tasks: Sequence[Task], solve: SolveFn) -> Iterator[AnswerRecord]:
        for task in tasks:
            yield _record(task.task_id, "error", "")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch)
    monkeypatch.setattr(app, "iter_records", only_errors)
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    assert "No question was answered" in views[-1].status
    assert "nothing was submitted" in views[-1].status
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_run_where_too_many_questions_failed_is_not_submitted(
    owner_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def solve(task: Task) -> AnswerRecord:
        if task.task_id in ("q1", "q2"):
            raise RuntimeError("boom")
        return _record(task.task_id)

    _patch_run(monkeypatch, solve, [Task(f"q{i}", "q") for i in range(1, 5)])
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    final = views[-1].status
    assert "2 of 4 questions failed" in final
    assert "nothing was submitted" in final and "earlier score" in final
    assert "not submitted: 2 of 4 questions failed" in caplog.text


def test_local_run_shows_progress_and_does_not_submit(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def solve(task: Task) -> AnswerRecord:
        if task.task_id == "q2":
            raise RuntimeError("secret detail")
        return _record(task.task_id, answer=f"answer to {task.task_id}")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, solve, [Task(f"q{i}", f"question {i}") for i in range(1, 6)])
    views = list(app.run_and_submit(OWNER))
    assert "not submitted" in views[-1].status
    assert "secret" not in "".join(
        (v.status or "") + (v.table or "") + (v.trace or "") for v in views
    )
    finished = {index: record for view in views for index, record in view.finished}
    assert sorted(finished) == [0, 1, 2, 3, 4]
    assert finished[1].status == "error" and finished[1].error == "RuntimeError"
    last_table = [v.table for v in views if v.table][-1]
    assert "answer to q5" in last_table
    assert views[-1].button is None  # the button's own follow-up step re-enables it
    titles = [view.title for view in views if view.title]
    assert "4/5 · Quarry" in titles
    assert titles[-1] == "Quarry"
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_page_says_it_can_be_closed_while_the_run_is_on(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_run(monkeypatch, lambda task: _record(task.task_id))
    views = list(app.run_and_submit(OWNER))
    board = next(view for view in views if view.fresh)
    assert "close this page" in board.status
    assert "close this page" not in views[-1].status


def test_limited_run_is_not_submitted(owner_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    solved: list[str] = []

    def solve(task: Task) -> AnswerRecord:
        solved.append(task.task_id)
        return _record(task.task_id)

    _patch_run(monkeypatch, solve)
    monkeypatch.setenv("QUARRY_LIMIT", "2")
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    assert sorted(solved) == ["t1", "t2"]
    assert "not submitted" in views[-1].status


def test_limited_run_with_a_failure_says_both(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def solve(task: Task) -> AnswerRecord:
        if task.task_id == "t2":
            raise RuntimeError("boom")
        return _record(task.task_id)

    _patch_run(monkeypatch, solve)
    monkeypatch.setenv("QUARRY_LIMIT", "2")
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    status = list(app.run_and_submit(OWNER))[-1].status
    assert "1 of 2 questions failed" in status
    assert app.LIMITED_RUN in status
    assert "earlier score" not in status


def test_full_run_on_the_space_submits_every_task(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def solve(task: Task) -> AnswerRecord:
        if task.task_id == "q3":
            raise RuntimeError("boom")
        return _record(task.task_id)

    _patch_run(monkeypatch, solve, [Task(f"q{i}", "q") for i in range(1, 5)])
    sent = _accept_submit(monkeypatch, correct=2, total=4)
    views = list(app.run_and_submit(OWNER))
    assert len(sent) == 1
    assert sent[0]["username"] == "Yigtwx"
    assert sent[0]["agent_code"] == "https://huggingface.co/spaces/Yigtwx/quarry/tree/main"
    assert [(r.task_id, r.answer) for r in sent[0]["records"]] == [  # type: ignore[attr-defined]
        ("q1", "42"),
        ("q2", "42"),
        ("q3", ""),
        ("q4", "42"),
    ]
    assert "2 of 4 correct" in views[-1].status


def test_submission_result_is_logged_without_the_answers(
    owner_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _patch_run(monkeypatch, lambda task: _record(task.task_id, answer="invented answer text"))
    _accept_submit(monkeypatch, correct=3, total=3)
    with caplog.at_level("INFO"):
        list(app.run_and_submit(OWNER))
    assert "submitted: 3 of 3 correct, score 100%" in caplog.text
    assert "invented answer text" not in caplog.text
    assert "script" not in caplog.text  # the server's own message stays out of the log


def test_unreadable_submission_reply_is_reported_not_raised(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def submit(*args: object, **kwargs: object) -> None:
        raise SubmitReplyError("TypeError")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, lambda task: _record(task.task_id))
    monkeypatch.setattr(app, "submit_answers", submit)
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    assert "reply could not be read" in views[-1].status
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_errors_show_the_class_name_only(owner_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail() -> list[Task]:
        raise requests.ConnectionError("token=secret-value")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch)
    monkeypatch.setattr(app, "fetch_questions", fail)
    monkeypatch.setattr(app, "make_client", _refuse_client)
    views = list(app.run_and_submit(OWNER))
    assert "ConnectionError" in views[-1].status
    assert "secret" not in views[-1].status
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_client_that_cannot_be_set_up_ends_the_run(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_key() -> object:
        raise ValueError("key=secret-value")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch)
    monkeypatch.setattr(app, "make_client", no_key)
    views = list(app.run_and_submit(OWNER))
    assert "Could not set up the API client (ValueError)" in views[-1].status
    assert "secret" not in views[-1].status
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_closing_the_page_mid_run_does_not_stop_the_run(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    tasks = [Task(f"q{i:02d}", f"question {i}") for i in range(20)]
    solving = threading.Event()
    page_closed = threading.Event()
    solved: list[str] = []

    def solve(task: Task) -> AnswerRecord:
        solving.set()
        assert page_closed.wait(10), "the page was never closed"
        solved.append(task.task_id)
        return _record(task.task_id, answer=f"answer {task.task_id}")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, solve, tasks)
    sent = _accept_submit(monkeypatch, correct=20, total=20)
    run = app.run_and_submit(OWNER)
    for _ in run:
        if solving.is_set():
            break
    run.close()
    # Nothing has finished yet: the run goes on without its page and keeps the lock.
    assert solved == [] and lock.locked()
    assert "in progress" in next(app.run_and_submit(OWNER)).status
    page_closed.set()
    _wait_until_free(lock)
    assert sorted(solved) == [task.task_id for task in tasks]
    assert len(sent) == 1
    assert [(r.task_id, r.answer, r.status) for r in sent[0]["records"]] == [  # type: ignore[attr-defined]
        (task.task_id, f"answer {task.task_id}", "ok") for task in tasks
    ]
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_run_goes_on_when_the_page_is_never_read(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, lambda task: _record(task.task_id))
    sent = _accept_submit(monkeypatch, correct=3, total=3)
    run = app.run_and_submit(OWNER)
    next(run)  # the click; after this nobody asks the generator for anything
    _wait_until_free(lock)
    assert len(sent) == 1 and len(sent[0]["records"]) == 3  # type: ignore[arg-type]
    assert (lock.acquired, lock.released) == (1, 1)
    run.close()
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_lock_is_freed_when_the_run_thread_cannot_start(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    class NoThread:
        def __init__(self, *args: object, **kwargs: object) -> None:
            return None

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch)
    monkeypatch.setattr(app, "fetch_questions", _refuse_client)
    with monkeypatch.context() as patch:
        patch.setattr(app.threading, "Thread", NoThread)
        views = list(app.run_and_submit(OWNER))
    assert "Could not start the run (RuntimeError)" in views[-1].status
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


@pytest.mark.parametrize("stage", ["questions", "solving"])
def test_lock_is_freed_once_when_the_run_thread_raises(
    owner_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, stage: str
) -> None:
    def broken(*args: object, **kwargs: object) -> Iterator[AnswerRecord]:
        raise LookupError("secret detail")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, lambda task: _record(task.task_id))
    monkeypatch.setattr(app, "fetch_questions" if stage == "questions" else "iter_records", broken)
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    assert "The run failed (LookupError)" in views[-1].status
    assert "run failed: LookupError" in caplog.text
    assert "secret" not in views[-1].status + caplog.text
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_page_that_cannot_be_drawn_does_not_end_the_run(
    owner_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(*args: object, **kwargs: object) -> str:
        raise ZeroDivisionError("layout detail")

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, lambda task: _record(task.task_id))
    sent = _accept_submit(monkeypatch, correct=3, total=3)
    monkeypatch.setattr(app.ui, "progress_html", broken)
    views = list(app.run_and_submit(OWNER))
    assert len(sent) == 1 and len(sent[0]["records"]) == 3  # type: ignore[arg-type]
    assert "3 of 3 correct" in views[-1].status
    assert "page update failed: ZeroDivisionError" in caplog.text
    assert "layout detail" not in caplog.text
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


FILE_TASKS = [
    Task("f1", "first question", "f1.csv"),
    Task("f2", "second question"),
    Task("f3", "third question", "f3.txt"),
    Task("f4", "fourth question", "f4.txt"),
]


def _refuse_solve(task: Task) -> AnswerRecord:
    raise AssertionError("no question may be solved here")


def test_missing_attachment_stops_the_run_before_any_spend(
    owner_env: None, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fetch(task: Task, dest: Path) -> Path | None:
        return dest / task.file_name if task.task_id == "f4" else None

    lock = _count_lock(monkeypatch)
    _patch_run(monkeypatch, _refuse_solve, FILE_TASKS)
    monkeypatch.setattr(app, "fetch_task_file", fetch)
    monkeypatch.setattr(app, "make_client", _refuse_client)
    monkeypatch.setenv("SPACE_ID", "Yigtwx/quarry")
    views = list(app.run_and_submit(OWNER))
    assert "Fetching the attachments…" in [view.status for view in views]
    final = views[-1].status
    assert "2 of 3 attachments" in final and "HF_TOKEN" in final
    assert "nothing was spent" in final and "nothing was submitted" in final
    assert not any(view.fresh or view.finished for view in views)  # no board, no question
    assert "2 of 3 attachments missing" in caplog.text
    assert (lock.acquired, lock.released, lock.locked()) == (1, 1, False)


def test_attachments_are_fetched_once_before_the_client_and_used_for_solving(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    seen: dict[str, Attachment] = {}

    def fetch(task: Task, dest: Path) -> Path | None:
        order.append(f"fetch {task.task_id}")
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / task.file_name
        path.write_text(f"contents for {task.task_id}", encoding="utf-8")
        return path

    def client() -> object:
        order.append("client")
        return object()

    class Agent:
        def __init__(self, client: object) -> None:
            return None

        def solve(
            self, task: Task, attachment: Attachment, on_event: object = None
        ) -> AnswerRecord:
            seen[task.task_id] = attachment
            return _record(task.task_id)

    def no_second_download(task: Task, dest: Path) -> Path | None:
        raise AssertionError("the file was fetched before the run")

    _patch_run(monkeypatch, tasks=FILE_TASKS)
    monkeypatch.setattr(app, "fetch_task_file", fetch)
    monkeypatch.setattr(app, "make_client", client)
    monkeypatch.setattr(app, "QuarryAgent", Agent)
    monkeypatch.setattr(app, "make_uploader", lambda client: lambda path: "file_1")
    monkeypatch.setattr(pipeline, "download_task_file", no_second_download)
    monkeypatch.setattr(pipeline, "download_gaia_file", no_second_download)
    views = list(app.run_and_submit(OWNER))
    assert order == ["fetch f1", "fetch f3", "fetch f4", "client"]
    assert sorted(seen) == ["f1", "f2", "f3", "f4"]
    assert "contents for f3" in seen["f3"].blocks[0]["text"]
    assert seen["f2"].blocks == []
    assert "not submitted" in views[-1].status


def test_events_reach_the_page_between_records(
    owner_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = threading.Event()

    def solve_task(
        task: Task,
        agent: object,
        work_dir: Path,
        upload: object,
        fetch_file: object = None,
        on_event: object = None,
    ) -> AnswerRecord:
        assert callable(on_event)
        on_event(AgentEvent(task.task_id, "start", "q"))
        on_event(AgentEvent(task.task_id, "tool", "web_search {'query': 'invented'}"))
        assert shown.wait(10), "the tool call never reached the page"
        return _record(task.task_id)

    _patch_run(monkeypatch, tasks=TASKS[:1])
    monkeypatch.setattr(app, "solve_task", solve_task)
    live: list[str] = []
    for view in app.run_and_submit(OWNER):
        if view.progress and not view.finished:
            live.append(view.progress)
            if "web_search" in view.progress and "invented" in view.progress:
                shown.set()
    assert shown.is_set()


def test_showcase_is_empty_without_a_trace_file(tmp_path: Path) -> None:
    assert app.load_showcase(tmp_path / "missing.jsonl") == []
    assert not os.path.exists(tmp_path / "missing.jsonl")


def _official() -> OfficialRun:
    run = app.load_official(app.OFFICIAL_PATH)
    assert run is not None
    return run


def test_official_run_file_holds_no_question_answer_or_tool_input() -> None:
    data = json.loads(app.OFFICIAL_PATH.read_text(encoding="utf-8"))
    assert set(data) == {"date", "correct", "questions"}
    assert len(data["questions"]) == 20
    known = set(CLIENT_TOOLS) | {tool["name"] for tool in SERVER_TOOLS} | {"bash_code_execution"}
    for question in data["questions"]:
        assert set(question) == {"status", "started_s", "duration_s", "cost_usd", "tools"}
        assert question["status"] == "ok"
        for tool in question["tools"]:
            assert set(tool) == {"name", "ok", "at_s"}
            assert tool["name"] in known


def test_official_run_is_drawn_as_a_finished_run() -> None:
    page = official_html(_official())
    assert "Twenty of twenty correct." in page
    assert "The official run took 3m 59s and cost $1.30." in page
    assert ">03:59<" in page  # the headline and the counter round the same way
    assert "15 December 2026" in page
    assert page.split("<figcaption")[0].count("<polygon") == 60  # twenty whole blocks
    assert page.split("<figcaption")[0].count("<circle") == 2  # two recovered from a failed tool
    for live_only in ("In progress", "in progress", "waiting", "FIG 0.2", "so far"):
        assert live_only not in page


def test_official_timeline_fills_its_axis() -> None:
    page = official_timeline_html(_official())
    assert "4 min" in page and "8 min" not in page
    assert ">t-01<" in page and ">t-20<" in page
    for live_only in ("in progress", "waiting", "now ·"):
        assert live_only not in page


@pytest.mark.parametrize("text", [None, "not json", "[]", '{"date": "2026-12-15"}'])
def test_page_does_without_an_unreadable_official_run(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "official.json"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    assert app.load_official(path) is None


@pytest.mark.filterwarnings("ignore:Gradio does not support OAuth")
def test_official_run_fills_the_page_until_a_run_starts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("gradio.oauth._get_mocked_oauth_info", lambda: {})
    demo = app.build_demo(tmp_path / "missing.jsonl")
    blocks = list(demo.blocks.values())

    def holding(text: str) -> list[object]:
        return [b for b in blocks if text in str(getattr(b, "value", ""))]

    assert holding("Twenty of twenty correct.")
    assert not holding("Nothing has run yet.")
    (recorded,) = [b for b in blocks if "q-official" in (getattr(b, "elem_classes", None) or [])]
    (table,) = holding("listed here once a run starts")
    (trace,) = holding("steps of the last finished question")
    assert recorded.visible and not table.visible and not trace.visible

    (step,) = [fn for fn in demo.fns.values() if fn.name == "stream"]
    view = app.RunView("Running", table="<p>rows</p>", trace="<p>steps</p>", fresh=True)
    monkeypatch.setattr(app, "run_and_submit", lambda profile: iter([app.RunView("no"), view]))
    refused, started = list(step.fn(OWNER))
    assert recorded not in refused  # a visitor who presses Run keeps the page
    assert started[recorded].visible is False
    assert started[table].visible is True and started[table].value == "<p>rows</p>"
    assert started[trace].visible is True and started[trace].value == "<p>steps</p>"
    assert {recorded, table, trace} <= set(step.outputs)


@pytest.mark.filterwarnings("ignore:Gradio does not support OAuth")
def test_page_without_an_official_run_starts_empty(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("gradio.oauth._get_mocked_oauth_info", lambda: {})
    demo = app.build_demo(tmp_path / "missing.jsonl", tmp_path / "missing.json")
    values = [str(getattr(b, "value", "")) for b in demo.blocks.values() if b.visible]
    assert any("Nothing has run yet." in value for value in values)
    assert any("listed here once a run starts" in value for value in values)


def test_page_title_counts_only_during_a_run() -> None:
    assert page_title() == "Quarry"
    assert page_title(12, 20) == "12/20 · Quarry"


def test_record_without_a_start_event_still_shows() -> None:
    # A record can arrive with no event before it, when a task ends before the agent starts.
    board = app._Board(list(TASKS), started_at=1000.0)
    missing = AnswerRecord("t2", "second question", "", "error", error="attachment_missing")
    index, _ = board.finish(missing)
    view = board.view(1005.0, details=True)
    assert index == 1
    assert "failed (attachment_missing)" in view.trace
    assert "One ended without an answer" in view.progress
    assert view.timeline.count("waiting") == 2
    frame = records_table(TASKS, board.done, board.running.keys())
    assert list(frame["Status"]) == ["waiting", "failed", "waiting"]


@pytest.mark.filterwarnings("ignore:Gradio does not support OAuth")
def test_page_builds_and_the_run_step_is_not_queued_behind_another(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Off Spaces, Gradio's sign-in stand-in would ask the Hub who is logged in.
    monkeypatch.setattr("gradio.oauth._get_mocked_oauth_info", lambda: {})
    demo = app.build_demo(tmp_path / "missing.jsonl")
    assert demo.title == "Quarry"
    run_steps = [fn for fn in demo.fns.values() if fn.name == "stream"]
    assert len(run_steps) == 1
    assert run_steps[0].concurrency_limit is None  # a second click must reach RUN_LOCK


@pytest.mark.filterwarnings("ignore:Gradio does not support OAuth")
def test_page_step_skips_an_update_it_cannot_build(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def flaky(text: str) -> str:
        if text == "second":
            raise ZeroDivisionError("layout detail")
        return status_html(text)

    monkeypatch.setattr("gradio.oauth._get_mocked_oauth_info", lambda: {})
    demo = app.build_demo(tmp_path / "missing.jsonl")
    (step,) = [fn for fn in demo.fns.values() if fn.name == "stream"]
    views = [app.RunView("first"), app.RunView("second"), app.RunView("third")]
    monkeypatch.setattr(app, "run_and_submit", lambda profile: iter(views))
    monkeypatch.setattr(app.ui, "status_html", flaky)
    updates = list(step.fn(OWNER))
    assert ["first" in str(u) for u in updates] == [True, False]
    assert "third" in str(updates[1])
    assert "page update failed: ZeroDivisionError" in caplog.text
    assert "layout detail" not in caplog.text


def test_tab_icon_files_and_head_tags() -> None:
    for name in ("favicon.svg", "favicon.ico", "apple-touch-icon.png"):
        assert (app.ASSETS_DIR / name).is_file(), name
    assert app.LAUNCH_OPTIONS["favicon_path"] == app.ASSETS_DIR / "favicon.ico"
    icon = (app.ASSETS_DIR / "favicon.svg").read_text(encoding="utf-8").lower()
    assert "#08090a" in icon
    assert "#bcff2f" not in icon and "#ff6b5e" not in icon  # lime and coral mean something
    assert '<meta name="theme-color" content="#08090a">' in app.HEAD
    assert '<meta name="description"' in app.HEAD
    assert 'rel="apple-touch-icon"' in app.HEAD


class _FakeDemo:
    def queue(self, **kwargs: object) -> "_FakeDemo":
        return self

    def launch(self, **kwargs: object) -> None:
        return None


def test_startup_log_says_whether_the_token_is_set_not_what_it_is(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(app, "build_demo", _FakeDemo)
    monkeypatch.setenv("HF_TOKEN", "hf_invented_value")
    with caplog.at_level("INFO"):
        app.main()
    assert "HF_TOKEN set: yes" in caplog.text
    assert "hf_invented_value" not in caplog.text


def test_startup_log_names_the_stockfish_the_chess_tool_will_use(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # On the Space the binary sits in /usr/games, which is not on PATH.
    monkeypatch.setattr(app, "build_demo", _FakeDemo)
    monkeypatch.setattr(app.shutil, "which", lambda name: None)
    monkeypatch.setattr(app, "find_stockfish", lambda: "/usr/games/stockfish")
    with caplog.at_level("INFO"):
        app.main()
    assert "stockfish: /usr/games/stockfish" in caplog.text
    assert "ffmpeg: not found" in caplog.text


def test_startup_log_says_when_there_is_no_stockfish(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def missing() -> str:
        raise ToolError("stockfish binary not found (set STOCKFISH_PATH)")

    monkeypatch.setattr(app, "build_demo", _FakeDemo)
    monkeypatch.setattr(app, "find_stockfish", missing)
    with caplog.at_level("INFO"):
        app.main()
    assert "stockfish: not found" in caplog.text


def test_space_files_are_in_place() -> None:
    root = Path(app.__file__).resolve().parent
    pins = [
        line.split("==")[0].lower()
        for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    ]
    assert "gradio" not in pins  # the Space's sdk_version installs it
    assert {"anthropic", "av", "huggingface-hub"} <= set(pins)
    assert (root / "packages.txt").read_text(encoding="utf-8").split() == ["stockfish", "ffmpeg"]
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert readme.startswith("---\ntitle: Quarry\n")
    assert "\nhf_oauth: true\n" in readme.split("\n---\n", 1)[0] + "\n"


def test_every_kind_of_code_execution_is_called_code() -> None:
    names = ("code_execution", "bash_code_execution", "text_editor_code_execution")
    calls = [ToolCall(name, "server", f"{name} {{}}") for name in names]
    record = AnswerRecord("t1", "first question", "4", "ok", tool_calls=calls)
    assert records_table(TASKS[:1], {"t1": record}, set())["Tools"][0] == "code ×3"


def test_open_url_is_listed_as_open_in_the_table() -> None:
    calls = [
        ToolCall("web_fetch", "server", "web_fetch {}"),
        ToolCall("open_url", "client", "open_url {}"),
        ToolCall("open_url", "client", "open_url {}"),
        ToolCall("open_url", "client", "open_url {}", ok=False),
    ]
    record = AnswerRecord("t1", "first question", "4", "ok", tool_calls=calls)
    tools = records_table(TASKS[:1], {"t1": record}, set())["Tools"][0]
    assert tools == "fetch, open ×2, open ✕"


def test_headline_calls_open_url_web_pages() -> None:
    running = {"t1": RunningTask(0.0, [], [], "open_url · https://example.com/a")}
    assert "using web pages." in progress_html([], running, 1, 0.0, 10.0)
    running["t2"] = RunningTask(0.0, [], [], "web_fetch · https://example.com/b")
    assert "using web pages." in progress_html([], running, 2, 0.0, 10.0)


def test_headline_names_each_tool_once() -> None:
    running = {
        "t1": RunningTask(0.0, [], [], "code_execution · ls"),
        "t2": RunningTask(0.0, [], [], "bash_code_execution · ls"),
    }
    html = progress_html([], running, 2, 0.0, 10.0)
    assert "using code." in html


def test_running_block_label_stands_out_from_the_lines_behind_it() -> None:
    svg = block_field_svg(["run"], set())
    assert 'paint-order="stroke"' in svg


def test_last_axis_label_stays_on_one_line() -> None:
    html = timeline_html([], {}, 1, 0.0, 10.0)
    label = html[: html.index("8 min")].rsplit("<span", 1)[1]
    assert "white-space: nowrap" in label


def test_labels_and_dots_are_drawn_over_every_block() -> None:
    svg = block_field_svg(["run", "done", "done"], {0})
    assert svg.index("<text") > svg.rindex("<polygon")
    assert svg.index("<circle") > svg.rindex("<polygon")


def test_about_page_names_every_tool_that_runs_on_the_space() -> None:
    about = " ".join(app.ABOUT_HTML.split())
    assert "Three things run on this Space" in about
    for name in ("Stockfish", "YouTube", "<code>open_url</code>"):
        assert name in about


def test_page_is_not_rendered_on_the_server() -> None:
    # A Space turns that on by default, and Gradio's own styles then win over the page's.
    assert app.LAUNCH_OPTIONS["ssr_mode"] is False
