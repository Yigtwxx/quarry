from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from quarry.devset import load_dev_set

ROWS = [
    ("t1", "Question one?", "A1", ""),
    ("t2", "Question two?", "A2", "data2.xlsx"),
    ("t3", "Question three?", "A3", ""),
    ("t4", "Question four?", "A4", ""),
    ("t5", "Question five?", "A5", "pic5.png"),
]


def _write(tmp_path: Path) -> Path:
    table = pa.table(
        {
            "task_id": [r[0] for r in ROWS],
            "Question": [r[1] for r in ROWS],
            "Final answer": [r[2] for r in ROWS],
            "file_name": [r[3] for r in ROWS],
        }
    )
    path = tmp_path / "metadata.level1.parquet"
    pq.write_table(table, path)
    return path


def test_load_dev_set_excludes_ids(tmp_path: Path) -> None:
    items = load_dev_set(_write(tmp_path), {"t1", "t2"}, n=10)
    ids = {i.task.task_id for i in items}
    assert ids == {"t3", "t4", "t5"}


def test_load_dev_set_is_deterministic(tmp_path: Path) -> None:
    path = _write(tmp_path)
    a = load_dev_set(path, set(), n=3, seed=1)
    b = load_dev_set(path, set(), n=3, seed=1)
    assert [i.task.task_id for i in a] == [i.task.task_id for i in b]
    assert len(a) == 3


def test_file_path_resolved(tmp_path: Path) -> None:
    items = {i.task.task_id: i for i in load_dev_set(_write(tmp_path), set(), n=10)}
    assert items["t2"].file_path == tmp_path / "data2.xlsx"
    assert items["t1"].file_path is None
    assert items["t2"].ground_truth == "A2"
    assert items["t2"].task.file_name == "data2.xlsx"


def test_level_filter_when_column_present(tmp_path: Path) -> None:
    table = pa.table(
        {
            "task_id": ["a", "b"],
            "Question": ["q a", "q b"],
            "Final answer": ["x", "y"],
            "file_name": ["", ""],
            "Level": [1, 2],
        }
    )
    path = tmp_path / "metadata.parquet"
    pq.write_table(table, path)
    assert [i.task.task_id for i in load_dev_set(path, set(), n=5)] == ["a"]


def _write_levels(tmp_path: Path, levels: list[object], **extra: list[object]) -> Path:
    ids = [f"id{i}" for i in range(len(levels))]
    data: dict[str, list[object]] = {
        "task_id": ids,
        "Question": [f"q {i}" for i in ids],
        "Final answer": ["x"] * len(ids),
        "file_name": [""] * len(ids),
        "Level": levels,
    }
    data.update(extra)
    path = tmp_path / "metadata.parquet"
    pq.write_table(pa.table(data), path)
    return path


def test_exclusion_before_level_filter(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, [1, 1, 1, 2])
    items = load_dev_set(path, {"id0"}, n=2)
    assert {i.task.task_id for i in items} == {"id1", "id2"}


def test_string_and_float_level(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, ["1", "2", " 1 ", "3"])
    assert {i.task.task_id for i in load_dev_set(path, set(), n=10)} == {"id0", "id2"}
    path = _write_levels(tmp_path, [1.0, 2.0, 1.0, 3.0])
    assert {i.task.task_id for i in load_dev_set(path, set(), n=10)} == {"id0", "id2"}


def test_level_column_detected_when_first_row_excluded(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, [2, 1, 3])
    items = load_dev_set(path, {"id0", "id1", "id2"}, n=5)
    assert items == []
    assert [i.task.task_id for i in load_dev_set(path, {"id0"}, n=5)] == ["id1"]


def test_null_file_name_gives_no_path(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, [1, 1], file_name=[None, "f.txt"])
    items = {i.task.task_id: i for i in load_dev_set(path, set(), n=5)}
    assert items["id0"].file_path is None
    assert items["id1"].file_path == tmp_path / "f.txt"


def test_rows_without_answer_are_skipped(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, [1, 1, 1], **{"Final answer": [None, "", "ok"]})
    assert [i.task.task_id for i in load_dev_set(path, set(), n=5)] == ["id2"]


def test_different_seed_changes_order(tmp_path: Path) -> None:
    path = _write_levels(tmp_path, [1] * 12)
    orders = {
        tuple(i.task.task_id for i in load_dev_set(path, set(), n=12, seed=s)) for s in range(5)
    }
    assert len(orders) > 1
