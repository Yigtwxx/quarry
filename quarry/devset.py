import random
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

from quarry.config import GAIA_REPO
from quarry.models import Task

LEVEL1_FILE = "2023/validation/metadata.level1.parquet"

# Real column names, mapped in one place.
COL_ID = "task_id"
COL_QUESTION = "Question"
COL_ANSWER = "Final answer"
COL_FILE = "file_name"
COL_LEVEL = "Level"


@dataclass(frozen=True)
class DevItem:
    task: Task
    ground_truth: str
    file_path: Path | None


def download_gaia_validation(cache_dir: Path) -> Path:
    """Fetch the GAIA validation files and return the Level 1 metadata path.

    The token comes from HF_TOKEN or the cached `hf auth login`.
    """
    root = snapshot_download(
        repo_id=GAIA_REPO,
        repo_type="dataset",
        allow_patterns=["2023/validation/*"],
        local_dir=cache_dir,
    )
    return Path(root) / LEVEL1_FILE


def _is_level1(value: object) -> bool:
    try:
        return float(str(value).strip()) == 1.0
    except ValueError:
        return False


def _has_answer(row: dict[str, object]) -> bool:
    value = row.get(COL_ANSWER)
    return value is not None and str(value).strip() != ""


def load_dev_set(metadata: Path, exclude_ids: set[str], n: int, seed: int = 7) -> list[DevItem]:
    table = pq.read_table(metadata)
    rows = [r for r in table.to_pylist() if r[COL_ID] not in exclude_ids and _has_answer(r)]
    if COL_LEVEL in table.column_names:
        rows = [r for r in rows if _is_level1(r[COL_LEVEL])]
    random.Random(seed).shuffle(rows)

    items: list[DevItem] = []
    for row in rows[:n]:
        file_name = row.get(COL_FILE) or ""
        items.append(
            DevItem(
                task=Task(
                    task_id=row[COL_ID],
                    question=row[COL_QUESTION],
                    file_name=file_name,
                ),
                ground_truth=str(row[COL_ANSWER]),
                file_path=metadata.parent / file_name if file_name else None,
            )
        )
    return items
