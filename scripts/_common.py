"""Shared pieces of the local scripts: parallel run with a live table and a summary."""

import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.live import Live
from rich.table import Table

from quarry.agent import AgentEvent, QuarryAgent
from quarry.cache import AnswerCache, append_trace
from quarry.config import CONCURRENCY
from quarry.models import AnswerRecord, Task
from quarry.pipeline import FileFetcher, make_client, make_uploader, solve_task
from quarry.runner import SolveFn, iter_records

SolveFactory = Callable[[Callable[[AgentEvent], None]], SolveFn]


@dataclass
class _Row:
    state: str = "queued"
    tools: int = 0
    record: AnswerRecord | None = None


@dataclass
class _Board:
    tasks: Sequence[Task]
    rows: dict[str, _Row] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.rows = {t.task_id: _Row() for t in self.tasks}

    def on_event(self, event: AgentEvent) -> None:
        row = self.rows.get(event.task_id)
        if row is None:
            return
        if event.kind == "start":
            row.state = "running"
        elif event.kind == "tool":
            row.tools += 1

    def __rich__(self) -> Table:
        # Live re-renders this on every refresh, so state and tool counts update while running.
        return self.table()

    def table(self) -> Table:
        table = Table(show_lines=False)
        for column in ("task", "status", "tools", "answer", "$", "s"):
            table.add_column(column, overflow="ellipsis", no_wrap=True)
        for task in self.tasks:
            row = self.rows[task.task_id]
            rec = row.record
            if rec is None:
                table.add_row(task.task_id[:8], row.state, str(row.tools), "", "", "")
            else:
                table.add_row(
                    task.task_id[:8],
                    rec.status,
                    str(len(rec.tool_calls)),
                    rec.answer[:40],
                    f"{rec.cost_usd:.3f}",
                    f"{rec.duration_s:.0f}",
                )
        return table


def default_solve_factory(work_dir: Path, fetch_file: FileFetcher | None = None) -> SolveFactory:
    """Build the real client and agent. Called only when something must be solved."""

    def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
        client = make_client()
        agent = QuarryAgent(client)
        upload = make_uploader(client)
        extra = {"fetch_file": fetch_file} if fetch_file is not None else {}
        return lambda task: solve_task(task, agent, work_dir, upload, on_event=on_event, **extra)

    return factory


def run_tasks(
    tasks: Sequence[Task],
    *,
    cache: AnswerCache,
    trace_path: Path,
    force: bool,
    concurrency: int,
    solve_factory: SolveFactory,
    console: Console,
) -> list[AnswerRecord]:
    """Answer every task (cache first), show progress, return records in task order."""
    board = _Board(tasks)
    results: dict[str, AnswerRecord] = {}
    todo: list[Task] = []
    for task in tasks:
        cached = None if force else cache.get(task.task_id)
        if cached is not None and cached.status == "ok":
            results[task.task_id] = cached
            board.rows[task.task_id].record = cached
        else:
            todo.append(task)

    if todo:
        solve = solve_factory(board.on_event)
        with Live(board, console=console, refresh_per_second=4):
            for record in iter_records(todo, solve, concurrency):
                cache.put(record)
                append_trace(trace_path, record)
                results[record.task_id] = record
                board.rows[record.task_id].record = record
    else:
        console.print(board.table())
    return [results[t.task_id] for t in tasks]


def print_summary(records: Sequence[AnswerRecord], wall_s: float, console: Console) -> None:
    counts = Counter(r.status for r in records)
    total = sum(r.cost_usd for r in records)
    breakdown = ", ".join(f"{name}={n}" for name, n in sorted(counts.items())) or "none"
    console.print(f"Total ${total:.3f} | wall time {wall_s:.0f}s | {breakdown}")


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def default_concurrency() -> int:
    return CONCURRENCY
