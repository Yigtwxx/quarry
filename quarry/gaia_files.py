import logging
from pathlib import Path

from huggingface_hub import hf_hub_download

from quarry.config import GAIA_REPO
from quarry.models import Task

logger = logging.getLogger(__name__)

VALIDATION_DIR = "2023/validation"


def download_gaia_file(task: Task, dest_dir: Path) -> Path | None:
    """Fetch the question's attachment from the gated GAIA dataset; None if that fails.

    The token comes from HF_TOKEN or the cached `hf auth login`.
    """
    name = Path(task.file_name).name
    # Attachments are named after their task. Nothing else is ever fetched from here,
    # above all not the metadata files, which hold the answers.
    if Path(name).stem != task.task_id:
        return None
    try:
        path = hf_hub_download(
            repo_id=GAIA_REPO,
            repo_type="dataset",
            filename=f"{VALIDATION_DIR}/{name}",
            local_dir=dest_dir,
        )
    except Exception as exc:  # no token, terms not accepted, no such file, network down
        logger.warning("dataset download failed for %s: %s", task.task_id, type(exc).__name__)
        return None
    return Path(path)
