import json
import logging
import threading
from pathlib import Path

from quarry.models import AnswerRecord

logger = logging.getLogger(__name__)


def _append_line(path: Path, record: AnswerRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record.to_json()) + "\n")


class AnswerCache:
    """Local JSONL answer cache. Appends only; the last line for a task wins."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def get(self, task_id: str) -> AnswerRecord | None:
        if not self.path.exists():
            return None
        found: AnswerRecord | None = None
        corrupt = 0
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    data = json.loads(line)
                    if data.get("task_id") != task_id:
                        continue
                    found = AnswerRecord.from_json(data)
                except (ValueError, TypeError, AttributeError):
                    corrupt += 1
        if corrupt:
            logger.warning("skipped %d corrupt line(s) in %s", corrupt, self.path.name)
        return found

    def put(self, record: AnswerRecord) -> None:
        with self._lock:
            _append_line(self.path, record)


_trace_lock = threading.Lock()


def append_trace(path: Path, record: AnswerRecord) -> None:
    with _trace_lock:
        _append_line(path, record)
