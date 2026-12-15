"""Score the agent on GAIA validation Level 1 questions. Never submits."""

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from rich.console import Console
from rich.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (  # noqa: E402
    SolveFactory,
    default_solve_factory,
    print_summary,
    run_tasks,
    utc_stamp,
)

from quarry.cache import AnswerCache  # noqa: E402
from quarry.config import CONCURRENCY  # noqa: E402
from quarry.course_api import fetch_questions  # noqa: E402
from quarry.devset import DevItem, download_gaia_validation, load_dev_set  # noqa: E402
from quarry.models import AnswerRecord  # noqa: E402
from quarry.pipeline import FileFetcher  # noqa: E402
from quarry.scoring import question_scorer, strict_match  # noqa: E402

GAIA_DIR = Path(".cache/gaia")
CACHE_PATH = Path(".cache/dev_answers.jsonl")
WORK_DIR = Path(".cache/dev_files")
ALL_ITEMS = 10_000


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=15, help="number of dev questions")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--task-id", action="append", default=[], help="repeatable")
    parser.add_argument("--force", action="store_true", help="ignore the answer cache")
    return parser.parse_args(argv)


def pick_items(items: list[DevItem], task_ids: list[str]) -> list[DevItem]:
    if not task_ids:
        return items
    wanted = set(task_ids)
    return [i for i in items if i.task.task_id in wanted]


def select_items(n: int, seed: int, task_ids: list[str]) -> list[DevItem]:
    """Dev questions, never one of the course's."""
    metadata = download_gaia_validation(GAIA_DIR)
    course_ids = {t.task_id for t in fetch_questions()}
    return pick_items(
        load_dev_set(metadata, course_ids, ALL_ITEMS if task_ids else n, seed=seed), task_ids
    )


def file_fetcher(items: Sequence[DevItem]) -> FileFetcher:
    """The files are in the downloaded dataset already."""
    paths = {i.task.task_id: i.file_path for i in items}
    return lambda task, _dest: paths.get(task.task_id)


def print_scores(
    items: Sequence[DevItem], records: Sequence[AnswerRecord], console: Console
) -> None:
    table = Table(title="Dev scores (dev questions only)")
    for column in ("task", "scorer", "strict", "prediction", "truth"):
        table.add_column(column, overflow="fold")
    scorer_hits = strict_hits = 0
    for item, record in zip(items, records, strict=True):
        loose = question_scorer(record.answer, item.ground_truth)
        strict = strict_match(record.answer, item.ground_truth)
        scorer_hits += loose
        strict_hits += strict
        table.add_row(
            item.task.task_id[:8],
            "yes" if loose else "no",
            "yes" if strict else "no",
            record.answer,
            item.ground_truth,
        )
    console.print(table)
    console.print(f"question_scorer {scorer_hits}/{len(items)} | strict {strict_hits}/{len(items)}")


def main(argv: Sequence[str] | None = None, solve_factory: SolveFactory | None = None) -> int:
    args = parse_args(argv)
    console = Console()
    items = select_items(args.n, args.seed, args.task_id)
    if not items:
        console.print("No dev items selected.")
        return 1

    trace_path = Path("traces") / f"dev-{utc_stamp()}.jsonl"
    started = time.monotonic()
    records = run_tasks(
        [i.task for i in items],
        cache=AnswerCache(CACHE_PATH),
        trace_path=trace_path,
        force=args.force,
        concurrency=CONCURRENCY,
        solve_factory=solve_factory or default_solve_factory(WORK_DIR, file_fetcher(items)),
        console=console,
    )
    print_scores(items, records, console)
    print_summary(records, time.monotonic() - started, console)
    console.print(f"Trace: {trace_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
