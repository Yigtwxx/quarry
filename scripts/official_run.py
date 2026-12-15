"""Solve all the course questions once and submit the answers.

The other scripts never submit. This one exists because YouTube turns the Space away, so
the official run is made from a computer with the same code. Every question is solved from
scratch, and what comes out is sent as it is.
"""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import requests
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
from quarry.course_api import (  # noqa: E402
    SubmitReplyError,
    agent_code_url,
    fetch_questions,
    submit_answers,
)
from quarry.pipeline import fetch_task_file, fetch_task_files, fetched_files  # noqa: E402
from quarry.ui import failed_count, should_submit  # noqa: E402

CACHE_PATH = Path(".cache/answers.jsonl")
WORK_DIR = Path(".cache/files")

OfficialSolveFactory = Callable[[dict[str, Path]], SolveFactory]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--username", required=True, help="Hugging Face username to submit as")
    parser.add_argument("--space", required=True, help="Space with the code, as owner/name")
    return parser.parse_args(argv)


def _solve_with(files: dict[str, Path]) -> SolveFactory:
    return default_solve_factory(WORK_DIR, fetched_files(files))


def main(
    argv: Sequence[str] | None = None, make_factory: OfficialSolveFactory = _solve_with
) -> int:
    args = parse_args(argv)
    console = Console()
    tasks = fetch_questions()
    if not tasks:
        console.print("The course API returned no questions.")
        return 1
    # Every attachment first: stopping here costs nothing, no model call has been made yet.
    files, missing = fetch_task_files(tasks, WORK_DIR, fetch_task_file)
    if missing:
        console.print(f"{len(missing)} attachments could not be fetched. Nothing was submitted.")
        return 1

    trace_path = Path("traces") / f"official-{utc_stamp()}.jsonl"
    started = time.monotonic()
    records = run_tasks(
        tasks,
        cache=AnswerCache(CACHE_PATH),
        trace_path=trace_path,
        force=True,
        concurrency=default_concurrency(),
        solve_factory=make_factory(files),
        console=console,
    )
    print_summary(records, time.monotonic() - started, console)
    console.print(f"Trace: {trace_path}")
    if not should_submit(records):
        failed = failed_count(records)
        console.print(f"{failed} of {len(records)} questions failed. Nothing was submitted.")
        return 1
    try:
        result = submit_answers(args.username, agent_code_url(args.space), records)
    except SubmitReplyError as exc:
        console.print(
            f"The answers were sent, but the reply could not be read ({type(exc).__name__}). "
            "Check the leaderboard."
        )
        return 1
    except requests.RequestException as exc:
        console.print(f"The answers could not be submitted ({type(exc).__name__}).")
        return 1
    console.print(
        f"Submitted: {result.correct_count} of {result.total_attempted} correct, "
        f"score {result.score:g}%. {result.message}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
