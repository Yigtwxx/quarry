"""Run the agent on the course questions (or your own) locally. Never submits."""

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    SolveFactory,
    default_concurrency,
    default_solve_factory,
    print_summary,
    run_tasks,
    utc_stamp,
)

from quarry.cache import AnswerCache  # noqa: E402
from quarry.course_api import fetch_questions  # noqa: E402
from quarry.models import Task  # noqa: E402

CACHE_PATH = Path(".cache/answers.jsonl")
WORK_DIR = Path(".cache/files")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", action="append", default=[], help="repeatable")
    parser.add_argument("--limit", type=int, default=None, help="only the first N tasks")
    parser.add_argument("--force", action="store_true", help="ignore the answer cache")
    parser.add_argument("--concurrency", type=int, default=default_concurrency())
    parser.add_argument(
        "--questions-file",
        type=Path,
        default=None,
        help="JSON list of {task_id, question, file_name?}; replaces the course questions",
    )
    parser.add_argument("--trace-out", type=Path, default=None, help="trace JSONL path")
    return parser.parse_args(argv)


def load_tasks(questions_file: Path | None) -> list[Task]:
    if questions_file is None:
        return fetch_questions()
    items = json.loads(questions_file.read_text(encoding="utf-8"))
    return [Task(i["task_id"], i["question"], i.get("file_name") or "") for i in items]


def select_tasks(tasks: list[Task], task_ids: list[str], limit: int | None) -> list[Task]:
    if task_ids:
        wanted = set(task_ids)
        tasks = [t for t in tasks if t.task_id in wanted]
    return tasks[:limit] if limit is not None else tasks


def main(argv: Sequence[str] | None = None, solve_factory: SolveFactory | None = None) -> int:
    args = parse_args(argv)
    console = Console()
    tasks = select_tasks(load_tasks(args.questions_file), args.task_id, args.limit)
    if not tasks:
        console.print("No tasks selected.")
        return 1
    trace_path = args.trace_out or Path("traces") / f"run-{utc_stamp()}.jsonl"
    started = time.monotonic()
    records = run_tasks(
        tasks,
        cache=AnswerCache(CACHE_PATH),
        trace_path=trace_path,
        force=args.force,
        concurrency=args.concurrency,
        solve_factory=solve_factory or default_solve_factory(WORK_DIR),
        console=console,
    )
    print_summary(records, time.monotonic() - started, console)
    console.print(f"Trace: {trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
