"""Run quarry and its smolagents version on the same GAIA validation questions. Never submits."""

import argparse
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
from dev_eval import WORK_DIR, file_fetcher, print_scores, select_items  # noqa: E402

from quarry.agent import AgentEvent  # noqa: E402
from quarry.cache import AnswerCache  # noqa: E402
from quarry.config import CONCURRENCY  # noqa: E402
from quarry.devset import DevItem  # noqa: E402
from quarry.models import AnswerRecord, Task  # noqa: E402
from quarry.pipeline import FileFetcher  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402
from quarry.scoring import question_scorer  # noqa: E402
from quarry_smol.agent import SmolAgent  # noqa: E402
from quarry_smol.files import SmolAttachment, load_attachment  # noqa: E402

AGENTS = ("quarry", "smolagents")


@dataclass(frozen=True)
class Totals:
    correct: int
    questions: int
    cost_usd: float
    mean_s: float
    wall_s: float
    tokens_in: int  # cached ones included
    tokens_out: int


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=15, help="number of validation questions")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--task-id", action="append", default=[], help="repeatable")
    parser.add_argument("--only", choices=AGENTS, help="run one of the two")
    return parser.parse_args(argv)


def smol_solve_factory(fetch_file: FileFetcher) -> SolveFactory:
    def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
        agent = SmolAgent()

        def solve(task: Task) -> AnswerRecord:
            attachment = SmolAttachment()
            if task.file_name:
                path = fetch_file(task, WORK_DIR / task.task_id)
                if path is None:
                    return AnswerRecord(
                        task.task_id, task.question, "", "error", error="attachment_missing"
                    )
                attachment = load_attachment(path)
            return agent.solve(task, attachment, on_event)

        return solve

    return factory


def add_up(items: Sequence[DevItem], records: Sequence[AnswerRecord], wall_s: float) -> Totals:
    used = [r.usage for r in records]
    return Totals(
        correct=sum(
            question_scorer(r.answer, i.ground_truth) for i, r in zip(items, records, strict=True)
        ),
        questions=len(items),
        cost_usd=sum(r.cost_usd for r in records),
        mean_s=sum(r.duration_s for r in records) / len(records),
        wall_s=wall_s,
        tokens_in=sum(
            u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens for u in used
        ),
        tokens_out=sum(u.output_tokens for u in used),
    )


def totals_table(totals: Mapping[str, Totals]) -> Table:
    table = Table(title="Same questions, same model")
    for column in ("agent", "correct", "cost", "s per question", "wall s", "tokens in", "out"):
        table.add_column(column, no_wrap=True)
    for name, t in totals.items():
        table.add_row(
            name,
            f"{t.correct}/{t.questions}",
            f"${t.cost_usd:.2f}",
            f"{t.mean_s:.0f}",
            f"{t.wall_s:.0f}",
            f"{t.tokens_in:,}",
            f"{t.tokens_out:,}",
        )
    return table


def main(
    argv: Sequence[str] | None = None, factories: Mapping[str, SolveFactory] | None = None
) -> int:
    args = parse_args(argv)
    console = Console()
    items = select_items(args.n, args.seed, args.task_id)
    if not items:
        console.print("No dev items selected.")
        return 1
    fetch_file = file_fetcher(items)
    if factories is None:
        factories = {
            "quarry": default_solve_factory(WORK_DIR, fetch_file),
            "smolagents": smol_solve_factory(fetch_file),
        }
    stamp = utc_stamp()
    totals: dict[str, Totals] = {}
    for name in [args.only] if args.only else AGENTS:
        console.rule(name)
        trace_path = Path("traces") / f"compare-{name}-{stamp}.jsonl"
        started = time.monotonic()
        records = run_tasks(
            [i.task for i in items],
            cache=AnswerCache(Path(".cache") / f"compare_{name}.jsonl"),
            trace_path=trace_path,
            force=True,  # a cached answer has no cost or time of its own
            concurrency=CONCURRENCY,
            solve_factory=factories[name],
            console=console,
        )
        totals[name] = add_up(items, records, time.monotonic() - started)
        print_scores(items, records, console)
        print_summary(records, totals[name].wall_s, console)
        console.print(f"Trace: {trace_path}")
    console.print(totals_table(totals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
