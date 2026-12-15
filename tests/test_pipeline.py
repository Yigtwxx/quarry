from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quarry import pipeline
from quarry.attachments import Attachment
from quarry.config import FILE_TTL_S
from quarry.models import AnswerRecord, Task
from quarry.pipeline import fetch_task_files, fetched_files, make_client, make_uploader, solve_task


class _FakeAgent:
    def __init__(self) -> None:
        self.attachment: Attachment | None = None

    def solve(self, task: Task, attachment: Attachment, on_event: Any = None) -> AnswerRecord:  # noqa: ANN401
        self.attachment = attachment
        return AnswerRecord(task.task_id, task.question, "x", "ok")


def _never_upload(path: Path) -> str:
    raise AssertionError("no upload expected")


def _never_transcribe(path: Path) -> str:
    raise AssertionError("no transcription expected")


def test_solve_task_without_its_file_is_not_answered(tmp_path: Path) -> None:
    agent = _FakeAgent()
    task = Task("t1", "q", "data.xlsx")
    record = solve_task(
        task,
        agent,  # type: ignore[arg-type]
        tmp_path,
        _never_upload,
        _never_transcribe,
        fetch_file=lambda t, d: None,
    )
    assert agent.attachment is None  # the model was never asked
    assert (record.status, record.answer, record.error) == ("error", "", "attachment_missing")


def test_fetch_task_file_prefers_the_course_api(tmp_path: Path, monkeypatch: Any) -> None:  # noqa: ANN401
    course_file = tmp_path / "from_course.png"
    monkeypatch.setattr(pipeline, "download_task_file", lambda t, d: course_file)
    monkeypatch.setattr(pipeline, "download_gaia_file", lambda t, d: pytest.fail("not needed"))
    assert pipeline.fetch_task_file(Task("t1", "q", "a.png"), tmp_path) == course_file


def test_fetch_task_file_falls_back_to_the_dataset(tmp_path: Path, monkeypatch: Any) -> None:  # noqa: ANN401
    gaia_file = tmp_path / "from_gaia.png"
    monkeypatch.setattr(pipeline, "download_task_file", lambda t, d: None)
    monkeypatch.setattr(pipeline, "download_gaia_file", lambda t, d: gaia_file)
    assert pipeline.fetch_task_file(Task("t1", "q", "a.png"), tmp_path) == gaia_file


def test_solve_task_uses_per_task_dir_and_file_name(tmp_path: Path) -> None:
    agent = _FakeAgent()
    seen: list[Path] = []

    def fetch(task: Task, dest: Path) -> Path | None:
        seen.append(dest)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest / "notes.txt"
        path.write_text("hello")
        return path

    uploaded: list[Path] = []

    def upload(path: Path) -> str:
        uploaded.append(path)
        return "file_1"

    solve_task(
        Task("t1", "q", "notes.txt"),
        agent,  # type: ignore[arg-type]
        tmp_path,
        upload,
        _never_transcribe,
        fetch_file=fetch,
    )
    assert seen == [tmp_path / "t1"]
    assert uploaded == [tmp_path / "t1" / "notes.txt"]
    assert agent.attachment is not None and agent.attachment.blocks


def test_solve_task_without_file_does_not_fetch(tmp_path: Path) -> None:
    agent = _FakeAgent()

    def fetch(task: Task, dest: Path) -> Path | None:
        raise AssertionError("must not fetch")

    solve_task(
        Task("t1", "q"),
        agent,  # type: ignore[arg-type]
        tmp_path,
        _never_upload,
        _never_transcribe,
        fetch_file=fetch,
    )
    assert agent.attachment is not None and agent.attachment.note == ""


def test_fetch_task_files_fetches_each_attachment_into_its_task_dir(tmp_path: Path) -> None:
    seen: list[tuple[str, Path]] = []

    def fetch(task: Task, dest: Path) -> Path | None:
        seen.append((task.task_id, dest))
        return dest / task.file_name

    tasks = [Task("t1", "q", "notes.txt"), Task("t2", "q"), Task("t3", "q", "table.csv")]
    files, missing = fetch_task_files(tasks, tmp_path, fetch)
    assert seen == [("t1", tmp_path / "t1"), ("t3", tmp_path / "t3")]  # t2 has no file
    assert files == {"t1": tmp_path / "t1" / "notes.txt", "t3": tmp_path / "t3" / "table.csv"}
    assert missing == []


def test_fetch_task_files_reports_what_is_missing(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def fetch(task: Task, dest: Path) -> Path | None:
        if task.task_id == "t1":
            return None
        if task.task_id == "t2":
            raise OSError("disk detail that must stay out of the log")
        return dest / task.file_name

    tasks = [Task("t1", "q", "a.png"), Task("t2", "q", "b.png"), Task("t3", "q", "c.png")]
    files, missing = fetch_task_files(tasks, tmp_path, fetch)
    assert list(files) == ["t3"]
    assert [task.task_id for task in missing] == ["t1", "t2"]
    assert "OSError" in caplog.text
    assert "disk detail" not in caplog.text


def test_fetched_files_hand_out_the_earlier_download(tmp_path: Path) -> None:
    agent = _FakeAgent()
    path = tmp_path / "t1" / "notes.txt"
    path.parent.mkdir()
    path.write_text("hello")
    uploaded: list[Path] = []

    def upload(found: Path) -> str:
        uploaded.append(found)
        return "file_1"

    fetch = fetched_files({"t1": path})
    solve_task(
        Task("t1", "q", "notes.txt"),
        agent,  # type: ignore[arg-type]
        tmp_path,
        upload,
        _never_transcribe,
        fetch_file=fetch,
    )
    assert uploaded == [path]
    assert fetch(Task("t9", "q", "other.txt"), tmp_path / "t9") is None


def test_make_uploader_passes_ttl() -> None:
    calls: list[dict[str, Any]] = []

    def upload(**kwargs: Any) -> SimpleNamespace:  # noqa: ANN401
        calls.append(kwargs)
        return SimpleNamespace(id="file_9")

    client = SimpleNamespace(files=SimpleNamespace(upload=upload))
    assert make_uploader(client)(Path("/tmp/x.bin")) == "file_9"  # type: ignore[arg-type]
    assert calls == [{"file": Path("/tmp/x.bin"), "expires_in_seconds": FILE_TTL_S}]


def test_make_client_settings(monkeypatch: Any) -> None:  # noqa: ANN401
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")
    client = make_client()
    assert client.max_retries == 4
    assert client.timeout == 600.0
