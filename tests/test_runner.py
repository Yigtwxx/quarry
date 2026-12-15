import time

from quarry.models import AnswerRecord, Task
from quarry.runner import error_record, iter_records


def _ok(task: Task) -> AnswerRecord:
    return AnswerRecord(task.task_id, task.question, "42", "ok")


def test_iter_records_survives_failure() -> None:
    tasks = [Task("a", "qa"), Task("b", "qb"), Task("c", "qc")]

    def solve(task: Task) -> AnswerRecord:
        if task.task_id == "b":
            raise RuntimeError("boom")
        return _ok(task)

    records = {r.task_id: r for r in iter_records(tasks, solve, concurrency=2)}
    assert set(records) == {"a", "b", "c"}
    assert records["b"].status == "error"
    assert records["b"].answer == ""
    assert records["b"].error == "RuntimeError"
    assert records["a"].status == "ok" and records["c"].status == "ok"


def test_error_record_has_started_at_and_duration() -> None:
    before = time.time()

    def solve(task: Task) -> AnswerRecord:
        time.sleep(0.05)
        raise ValueError("secret detail")

    (record,) = list(iter_records([Task("a", "q")], solve, concurrency=1))
    assert record.started_at >= before
    assert record.duration_s >= 0.04
    assert "secret" not in (record.error or "")


def test_iter_records_yields_as_each_finishes() -> None:
    def solve(task: Task) -> AnswerRecord:
        time.sleep(0.3 if task.task_id == "slow" else 0.0)
        return _ok(task)

    order = [r.task_id for r in iter_records([Task("slow", "q"), Task("fast", "q")], solve, 2)]
    assert order == ["fast", "slow"]


def test_error_record_direct() -> None:
    record = error_record(Task("x", "q"), KeyError("k"))
    assert (record.answer, record.status, record.error) == ("", "error", "KeyError")


def test_success_record_gets_worker_start_and_duration() -> None:
    def solve(task: Task) -> AnswerRecord:
        time.sleep(0.1)
        return _ok(task)  # started_at and duration_s left at 0

    before = time.time()
    (record,) = list(iter_records([Task("a", "q")], solve, concurrency=1))
    assert before <= record.started_at <= time.time()
    assert record.duration_s >= 0.09


def test_closing_early_drops_queued_tasks() -> None:
    calls: list[str] = []

    def solve(task: Task) -> AnswerRecord:
        calls.append(task.task_id)
        time.sleep(0.3)
        return _ok(task)

    tasks = [Task(str(i), "q") for i in range(8)]
    gen = iter_records(tasks, solve, concurrency=2)
    next(gen)
    began = time.monotonic()
    gen.close()
    assert time.monotonic() - began < 0.2
    time.sleep(0.5)  # let running workers finish; queued ones must not start
    assert len(calls) < 8
