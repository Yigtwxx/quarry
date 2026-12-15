import logging
from pathlib import Path
from typing import Any

import pytest

from quarry import gaia_files
from quarry.models import Task


def test_downloads_only_the_attachment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []

    def fake_download(**kwargs: Any) -> str:  # noqa: ANN401
        calls.append(kwargs)
        path = Path(kwargs["local_dir"]) / kwargs["filename"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"data")
        return str(path)

    monkeypatch.setattr(gaia_files, "hf_hub_download", fake_download)
    path = gaia_files.download_gaia_file(Task("t1", "q", "../t1.png"), tmp_path)

    assert path is not None
    assert path.name == "t1.png"
    assert path.read_bytes() == b"data"
    assert calls == [
        {
            "repo_id": "gaia-benchmark/GAIA",
            "repo_type": "dataset",
            "filename": "2023/validation/t1.png",
            "local_dir": tmp_path,
        }
    ]


def test_failed_download_returns_none_and_logs_only_the_class(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(**kwargs: Any) -> str:  # noqa: ANN401
        raise OSError("token hf_secret was refused")

    monkeypatch.setattr(gaia_files, "hf_hub_download", fail)
    with caplog.at_level(logging.WARNING):
        assert gaia_files.download_gaia_file(Task("t1", "q", "t1.png"), tmp_path) is None
    assert "OSError" in caplog.text
    assert "hf_secret" not in caplog.text


@pytest.mark.parametrize("name", ["", ".", "..", "metadata.level1.parquet", "metadata.jsonl"])
def test_never_fetches_metadata_or_empty_names(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(**kwargs: Any) -> str:  # noqa: ANN401
        pytest.fail("must not download")

    monkeypatch.setattr(gaia_files, "hf_hub_download", fail)
    assert gaia_files.download_gaia_file(Task("t1", "q", name), tmp_path) is None
