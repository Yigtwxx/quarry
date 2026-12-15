import json
from pathlib import Path

from quarry.cache import AnswerCache, append_trace
from quarry.models import AnswerRecord, ToolCall, Usage


def _record(answer: str) -> AnswerRecord:
    return AnswerRecord("t1", "q", answer, "ok")


def test_cache_roundtrip_last_write_wins(tmp_path: Path) -> None:
    cache = AnswerCache(tmp_path / "sub" / "answers.jsonl")
    cache.put(_record("first"))
    cache.put(_record("second"))
    got = cache.get("t1")
    assert got is not None and got.answer == "second"
    assert cache.get("missing") is None


def test_cache_roundtrips_through_json_text(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    record = AnswerRecord(
        "t1",
        "q",
        "a",
        "ok",
        tool_calls=[ToolCall("web_search", "server", "web_search x", at_s=1.5)],
        usage=Usage(input_tokens=3, output_tokens=4),
        cost_usd=0.25,
        duration_s=2.0,
        started_at=1700000000.5,
    )
    AnswerCache(path).put(record)
    assert AnswerCache(path).get("t1") == record  # a fresh instance reads real JSON text
    assert json.loads(path.read_text().splitlines()[0])["task_id"] == "t1"


def test_cache_missing_file_and_corrupt_line(tmp_path: Path) -> None:
    path = tmp_path / "answers.jsonl"
    assert AnswerCache(path).get("t1") is None
    cache = AnswerCache(path)
    cache.put(_record("good"))
    with path.open("a") as f:
        f.write("{not json\n")
        f.write('{"task_id": "t1"}\n')  # valid JSON, missing fields
    got = cache.get("t1")
    assert got is not None and got.answer == "good"


def test_append_trace_writes_one_line_per_record(tmp_path: Path) -> None:
    path = tmp_path / "traces" / "run.jsonl"
    append_trace(path, _record("a"))
    append_trace(path, _record("b"))
    lines = path.read_text().splitlines()
    assert [json.loads(line)["answer"] for line in lines] == ["a", "b"]
