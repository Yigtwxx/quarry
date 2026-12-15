import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import anthropic

from quarry.agent import EventSink, QuarryAgent
from quarry.attachments import Transcriber, Uploader, prepare_attachment
from quarry.audio import transcribe_audio
from quarry.config import FILE_TTL_S
from quarry.course_api import download_task_file
from quarry.gaia_files import download_gaia_file
from quarry.models import AnswerRecord, Task

logger = logging.getLogger(__name__)

FileFetcher = Callable[[Task, Path], Path | None]


def make_client() -> anthropic.Anthropic:
    # No key argument: the SDK reads ANTHROPIC_API_KEY or an `ant auth login` profile.
    return anthropic.Anthropic(max_retries=4, timeout=600.0)


def make_uploader(client: anthropic.Anthropic) -> Uploader:
    def upload(path: Path) -> str:
        return client.files.upload(file=path, expires_in_seconds=FILE_TTL_S).id

    return upload


def fetch_task_file(task: Task, dest_dir: Path) -> Path | None:
    """The course API first; it often has no file, so the GAIA dataset is the fallback."""
    return download_task_file(task, dest_dir) or download_gaia_file(task, dest_dir)


def fetch_task_files(
    tasks: Sequence[Task], work_dir: Path, fetch_file: FileFetcher = fetch_task_file
) -> tuple[dict[str, Path], list[Task]]:
    """Fetch every attachment before anything is solved.

    Returns the files by task id, and the tasks whose file could not be had. Each file
    goes where solve_task looks for it: a directory per task under work_dir.
    """
    files: dict[str, Path] = {}
    missing: list[Task] = []
    for task in tasks:
        if not task.file_name:
            continue
        try:
            path = fetch_file(task, work_dir / task.task_id)
        except Exception as exc:
            logger.warning("file fetch failed for %s: %s", task.task_id, type(exc).__name__)
            path = None
        if path is None:
            missing.append(task)
        else:
            files[task.task_id] = path
    return files, missing


def fetched_files(files: Mapping[str, Path]) -> FileFetcher:
    """A fetcher for solve_task that hands out earlier downloads instead of fetching again."""
    return lambda task, dest_dir: files.get(task.task_id)


def solve_task(
    task: Task,
    agent: QuarryAgent,
    work_dir: Path,
    upload: Uploader,
    transcribe: Transcriber = transcribe_audio,
    fetch_file: FileFetcher = fetch_task_file,
    on_event: EventSink | None = None,
) -> AnswerRecord:
    """Download the task file, prepare it, and let the agent answer."""
    path: Path | None = None
    if task.file_name:
        # One directory per task, so equal file names never overwrite each other.
        path = fetch_file(task, work_dir / task.task_id)
        if path is None:
            # Without its file the model would answer from memory or guess, so don't ask it.
            return AnswerRecord(
                task.task_id, task.question, "", "error", error="attachment_missing"
            )
    attachment = prepare_attachment(path, task.file_name, upload, transcribe)
    return agent.solve(task, attachment, on_event)
