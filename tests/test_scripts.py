import json
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_local  # noqa: E402

from quarry.agent import AgentEvent  # noqa: E402
from quarry.models import AnswerRecord, Task  # noqa: E402
from quarry.runner import SolveFn  # noqa: E402


def _factory(calls: list[str]) -> Callable[[Callable[[AgentEvent], None]], SolveFn]:
    def factory(on_event: Callable[[AgentEvent], None]) -> SolveFn:
        def solve(task: Task) -> AnswerRecord:
            calls.append(task.task_id)
            on_event(AgentEvent(task.task_id, "start", "q"))
            return AnswerRecord(task.task_id, task.question, "ans", "ok", cost_usd=0.5)

        return solve

    return factory


def test_run_local_caches_and_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    questions = tmp_path / "q.json"
    questions.write_text(
        json.dumps([{"task_id": "s1", "question": "one"}, {"task_id": "s2", "question": "two"}])
    )
    trace = tmp_path / "t.jsonl"
    calls: list[str] = []
    argv = ["--questions-file", str(questions), "--trace-out", str(trace)]

    assert run_local.main(argv, solve_factory=_factory(calls)) == 0
    assert sorted(calls) == ["s1", "s2"]
    assert len(trace.read_text().splitlines()) == 2

    calls.clear()  # second run is served from .cache/answers.jsonl
    assert run_local.main(argv, solve_factory=_factory(calls)) == 0
    assert calls == []
    assert run_local.main([*argv, "--force", "--task-id", "s1"], solve_factory=_factory(calls)) == 0
    assert calls == ["s1"]


def test_only_the_official_script_submits() -> None:
    for script in Path(run_local.__file__).parent.glob("*.py"):
        if script.name != "official_run.py":
            assert "submit" not in script.read_text().lower().replace("never submits", "")
