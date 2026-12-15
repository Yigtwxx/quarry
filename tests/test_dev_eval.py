import sys
from collections.abc import Callable
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import dev_eval  # noqa: E402

from quarry.agent import AgentEvent  # noqa: E402
from quarry.devset import DevItem  # noqa: E402
from quarry.models import AnswerRecord, Task  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402

COURSE = [Task("course-1", "c1"), Task("course-2", "c2")]
POOL = [DevItem(Task(f"dev-{i}", f"q{i}"), f"truth{i}", None) for i in range(3)] + [
    DevItem(Task("course-1", "leak"), "x", None)  # a pool that would leak if not excluded
]


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[set[str]]:
    monkeypatch.chdir(tmp_path)
    excluded: list[set[str]] = []

    def load(metadata: Path, exclude_ids: set[str], n: int, seed: int = 7) -> list[DevItem]:
        excluded.append(set(exclude_ids))
        return [i for i in POOL if i.task.task_id not in exclude_ids][:n]

    monkeypatch.setattr(dev_eval, "download_gaia_validation", lambda _d: tmp_path / "m.parquet")
    monkeypatch.setattr(dev_eval, "fetch_questions", lambda: COURSE)
    monkeypatch.setattr(dev_eval, "load_dev_set", load)
    return excluded


def _factory(calls: list[str]) -> Callable[[Callable[[AgentEvent], None]], SolveFn]:
    def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
        def solve(task: Task) -> AnswerRecord:
            calls.append(task.task_id)
            return AnswerRecord(task.task_id, task.question, "truth0", "ok")

        return solve

    return factory


def test_course_ids_are_excluded_from_dev_items(patched: list[set[str]]) -> None:
    calls: list[str] = []
    assert dev_eval.main(["--n", "10"], solve_factory=_factory(calls)) == 0
    assert patched == [{"course-1", "course-2"}]
    assert sorted(calls) == ["dev-0", "dev-1", "dev-2"]


def test_task_id_of_a_course_question_selects_nothing(patched: list[set[str]]) -> None:
    calls: list[str] = []
    assert dev_eval.main(["--task-id", "course-1"], solve_factory=_factory(calls)) == 1
    assert calls == []
