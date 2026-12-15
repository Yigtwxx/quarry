import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace

from quarry.config import CONCURRENCY
from quarry.models import AnswerRecord, Task

SolveFn = Callable[[Task], AnswerRecord]


def error_record(
    task: Task, exc: BaseException, started_at: float = 0.0, duration_s: float = 0.0
) -> AnswerRecord:
    """A failed task still gets a record; only the exception class name is kept."""
    return AnswerRecord(
        task_id=task.task_id,
        question=task.question,
        answer="",
        status="error",
        duration_s=duration_s,
        error=type(exc).__name__,
        started_at=started_at,
    )


def iter_records(
    tasks: Sequence[Task], solve: SolveFn, concurrency: int = CONCURRENCY
) -> Iterator[AnswerRecord]:
    """Solve tasks in parallel and yield each record as soon as it is done."""

    def run(task: Task) -> AnswerRecord:
        # Taken when the worker really picks the task up, not when it was queued.
        started_at = time.time()
        start = time.monotonic()
        try:
            record = solve(task)
        except Exception as exc:
            return error_record(task, exc, started_at, time.monotonic() - start)
        return replace(record, started_at=started_at, duration_s=time.monotonic() - start)

    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
    try:
        futures = [pool.submit(run, task) for task in tasks]
        for future in as_completed(futures):
            yield future.result()
    finally:
        # If the consumer stops early, drop queued tasks and do not wait for running ones.
        pool.shutdown(wait=False, cancel_futures=True)
