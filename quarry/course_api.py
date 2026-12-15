import logging
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import requests

from quarry.config import API_URL
from quarry.models import AnswerRecord, SubmitResult, Task

logger = logging.getLogger(__name__)

FETCH_TIMEOUT_S = 30
DOWNLOAD_TIMEOUT_S = 60
SUBMIT_TIMEOUT_S = 120
SUBMIT_RETRY_WAITS_S = (5, 15, 30, 60)  # before the second attempt, the third, and so on
SUBMIT_ATTEMPTS = len(SUBMIT_RETRY_WAITS_S) + 1


def fetch_questions(session: requests.Session | None = None, api_url: str = API_URL) -> list[Task]:
    session = session or requests.Session()
    response = session.get(f"{api_url}/questions", timeout=FETCH_TIMEOUT_S)
    response.raise_for_status()
    return [
        Task(item["task_id"], item["question"], item.get("file_name") or "")
        for item in response.json()
    ]


def download_task_file(
    task: Task,
    dest_dir: Path,
    session: requests.Session | None = None,
    api_url: str = API_URL,
) -> Path | None:
    """Save the task file under its base name; None if there is none to save."""
    name = Path(task.file_name).name
    if name in ("", ".", ".."):
        return None
    session = session or requests.Session()
    try:
        response = session.get(f"{api_url}/files/{task.task_id}", timeout=DOWNLOAD_TIMEOUT_S)
    except requests.RequestException as exc:
        logger.warning("file download failed for %s: %s", task.task_id, type(exc).__name__)
        return None
    if response.status_code >= 400 or not response.content:
        logger.warning(
            "no file for %s (status %s, %d bytes)",
            task.task_id,
            response.status_code,
            len(response.content),
        )
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    path = dest_dir / name
    path.write_bytes(response.content)
    return path


class SubmitReplyError(ValueError):
    """The server took the answers, but its reply is not the result it should be."""


def _post_with_retry(
    session: requests.Session, url: str, body: dict[str, Any]
) -> requests.Response:
    """Repeat the same request when the server is unreachable or answers 429 or 5xx."""
    for attempt in range(1, SUBMIT_ATTEMPTS + 1):
        try:
            response = session.post(url, json=body, timeout=SUBMIT_TIMEOUT_S)
            again = response.status_code == 429 or response.status_code >= 500
            if not again or attempt == SUBMIT_ATTEMPTS:
                return response
            reason = f"status {response.status_code}"
        except requests.RequestException as exc:
            if attempt == SUBMIT_ATTEMPTS:
                raise
            reason = type(exc).__name__
        logger.warning("submission attempt %d failed (%s), trying again", attempt, reason)
        time.sleep(SUBMIT_RETRY_WAITS_S[attempt - 1])
    raise AssertionError("unreachable")


def submit_answers(
    username: str,
    agent_code: str,
    records: Sequence[AnswerRecord],
    session: requests.Session | None = None,
    api_url: str = API_URL,
) -> SubmitResult:
    session = session or requests.Session()
    body = {
        "username": username,
        "agent_code": agent_code,
        "answers": [{"task_id": r.task_id, "submitted_answer": r.answer} for r in records],
    }
    response = _post_with_retry(session, f"{api_url}/submit", body)
    response.raise_for_status()
    try:
        data = response.json()
        return SubmitResult(
            score=float(data["score"]),
            correct_count=int(data["correct_count"]),
            total_attempted=int(data["total_attempted"]),
            message=str(data["message"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        # Not JSON, not an object, a field missing or of the wrong kind.
        raise SubmitReplyError(type(exc).__name__) from exc


def agent_code_url(space_id: str) -> str:
    return f"https://huggingface.co/spaces/{space_id}/tree/main"
