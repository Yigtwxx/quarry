import sys
from collections.abc import Callable
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import compare  # noqa: E402
import dev_eval  # noqa: E402

from quarry.agent import AgentEvent  # noqa: E402
from quarry.devset import DevItem  # noqa: E402
from quarry.models import AnswerRecord, Task, Usage  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402
from quarry_smol.agent import SmolAgent  # noqa: E402

POOL = [DevItem(Task(f"dev-{i}", f"q{i}"), f"truth{i}", None) for i in range(4)]


@pytest.fixture(autouse=True)
def patched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dev_eval, "download_gaia_validation", lambda _d: tmp_path / "m.parquet")
    monkeypatch.setattr(dev_eval, "fetch_questions", lambda: [Task("course-1", "c1")])
    monkeypatch.setattr(
        dev_eval,
        "load_dev_set",
        lambda metadata, exclude, n, seed=7: [i for i in POOL if i.task.task_id not in exclude][:n],
    )


def _factory(calls: list[str], right: int) -> Callable[[Callable[[AgentEvent], None]], SolveFn]:
    def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
        def solve(task: Task) -> AnswerRecord:
            calls.append(task.task_id)
            number = int(task.task_id[-1])
            answer = f"truth{number}" if number < right else "wrong"
            return AnswerRecord(task.task_id, task.question, answer, "ok", cost_usd=0.5)

        return solve

    return factory


def test_both_agents_answer_the_same_questions(capsys: pytest.CaptureFixture[str]) -> None:
    ours: list[str] = []
    theirs: list[str] = []
    factories = {"quarry": _factory(ours, 3), "smolagents": _factory(theirs, 2)}
    for _ in range(2):  # nothing comes from a cache: the clock has to run for both
        assert compare.main(["--n", "3"], factories=factories) == 0
    assert sorted(ours) == sorted(theirs) == sorted([f"dev-{i}" for i in range(3)] * 2)
    out = capsys.readouterr().out
    assert "3/3" in out and "2/3" in out
    assert "$1.50" in out


def test_one_agent_can_run_alone() -> None:
    ours: list[str] = []
    theirs: list[str] = []
    factories = {"quarry": _factory(ours, 3), "smolagents": _factory(theirs, 2)}
    argv = ["--task-id", "dev-3", "--only", "smolagents"]
    assert compare.main(argv, factories=factories) == 0
    assert (ours, theirs) == ([], ["dev-3"])
    assert [p.name.split("-")[1] for p in Path("traces").glob("*.jsonl")] == ["smolagents"]


def test_course_questions_cannot_be_compared() -> None:
    assert compare.main(["--task-id", "course-1"], factories={}) == 1


def test_smol_factory_hands_over_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("six")
    seen: list[str] = []

    def solve(self: SmolAgent, task: Task, attachment: object, on_event: object) -> AnswerRecord:
        seen.append(getattr(attachment, "text", ""))
        return AnswerRecord(task.task_id, task.question, "6", "ok")

    monkeypatch.setattr(SmolAgent, "solve", solve)
    files = {"t1": tmp_path / "a.txt"}
    run = compare.smol_solve_factory(lambda task, _dest: files.get(task.task_id))(lambda _e: None)
    assert run(Task("t1", "q", "a.txt")).status == "ok"
    assert run(Task("t2", "q")).status == "ok"
    lost = run(Task("t3", "q", "b.txt"))
    assert (lost.status, lost.error) == ("error", "attachment_missing")
    assert "six" in seen[0]
    assert len(seen) == 2


def test_the_totals_add_up() -> None:
    records = [
        AnswerRecord("a", "q", "1", "ok", usage=Usage(10, 5, 100, 20), cost_usd=0.25, duration_s=4),
        AnswerRecord("b", "q", "2", "ok", usage=Usage(1, 2, 3, 4), cost_usd=0.5, duration_s=8),
    ]
    items = [DevItem(Task("a", "q"), "1", None), DevItem(Task("b", "q"), "3", None)]
    total = compare.add_up(items, records, wall_s=9.0)
    assert (total.correct, total.questions, total.cost_usd) == (1, 2, 0.75)
    assert (total.mean_s, total.wall_s) == (6.0, 9.0)
    assert (total.tokens_in, total.tokens_out) == (138, 7)
