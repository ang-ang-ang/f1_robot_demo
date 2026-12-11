from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_process.convert_lerobot_v21_to_v30 import (
    MigrationError,
    _absolute_without_resolving_symlinks,
    _official_command,
    build_episode_mapping,
    inspect_v21_dataset,
    inspect_v30_dataset,
    validate_migration,
)

VIDEO_KEY = "observation.images.head"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{json.dumps(row, ensure_ascii=False)}\n" for row in rows), encoding="utf-8")


def _features() -> dict:
    return {
        "observation.state": {"dtype": "float32", "shape": [2], "names": ["joint_1", "joint_2"]},
        "action": {"dtype": "float32", "shape": [2], "names": ["joint_1", "joint_2"]},
        VIDEO_KEY: {
            "dtype": "video",
            "shape": [3, 2, 2],
            "names": ["channels", "height", "width"],
            "info": {"video.fps": 20},
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }


def _episode_table(episode_index: int, length: int, global_start: int, *, fixed_size_lists: bool = True) -> pa.Table:
    list_type = pa.list_(pa.float32(), 2) if fixed_size_lists else pa.list_(pa.float32())
    return pa.table(
        {
            "observation.state": pa.array(
                [[float(global_start + index), 0.0] for index in range(length)], type=list_type
            ),
            "action": pa.array([[float(global_start + index), 1.0] for index in range(length)], type=list_type),
            "timestamp": [index / 20 for index in range(length)],
            "frame_index": list(range(length)),
            "episode_index": [episode_index] * length,
            "index": list(range(global_start, global_start + length)),
            "task_index": [0] * length,
        }
    )


def _make_v21(root: Path) -> None:
    lengths = [2, 3]
    info = {
        "codebase_version": "v2.1",
        "robot_type": "test",
        "total_episodes": 2,
        "total_frames": 5,
        "total_tasks": 1,
        "total_videos": 2,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": 20,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": _features(),
    }
    _write_json(root / "meta/info.json", info)
    _write_jsonl(
        root / "meta/episodes.jsonl",
        [
            {"episode_index": episode_index, "tasks": ["test task"], "length": length}
            for episode_index, length in enumerate(lengths)
        ],
    )
    _write_jsonl(
        root / "meta/episodes_stats.jsonl",
        [{"episode_index": episode_index, "stats": {}} for episode_index in range(2)],
    )
    _write_jsonl(root / "meta/tasks.jsonl", [{"task_index": 0, "task": "test task"}])
    global_start = 0
    for episode_index, length in enumerate(lengths):
        data_path = root / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        data_path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(_episode_table(episode_index, length, global_start), data_path)
        video_path = root / f"videos/chunk-000/{VIDEO_KEY}/episode_{episode_index:06d}.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        video_path.write_bytes(f"video-{episode_index}".encode())
        global_start += length


def _make_v30(root: Path) -> None:
    info = {
        "codebase_version": "v3.0",
        "robot_type": "test",
        "total_episodes": 2,
        "total_frames": 5,
        "total_tasks": 1,
        "fps": 20,
        "splits": {"train": "0:2"},
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 500,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": _features(),
    }
    _write_json(root / "meta/info.json", info)
    _write_json(root / "meta/stats.json", {})
    task_path = root / "meta/tasks.parquet"
    task_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"task_index": [0], "task": ["test task"]}), task_path)
    episode_rows = pa.table(
        {
            "episode_index": [0, 1],
            "tasks": [["test task"], ["test task"]],
            "length": [2, 3],
            "data/chunk_index": [0, 0],
            "data/file_index": [0, 0],
            "dataset_from_index": [0, 2],
            "dataset_to_index": [2, 5],
            f"videos/{VIDEO_KEY}/chunk_index": [0, 0],
            f"videos/{VIDEO_KEY}/file_index": [0, 0],
            f"videos/{VIDEO_KEY}/from_timestamp": [0.0, 0.1],
            f"videos/{VIDEO_KEY}/to_timestamp": [0.1, 0.25],
        }
    )
    episode_path = root / "meta/episodes/chunk-000/file-000.parquet"
    episode_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(episode_rows, episode_path)
    data_path = root / "data/chunk-000/file-000.parquet"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.concat_tables(
            [
                _episode_table(0, 2, 0, fixed_size_lists=False),
                _episode_table(1, 3, 2, fixed_size_lists=False),
            ]
        ),
        data_path,
    )
    video_path = root / f"videos/{VIDEO_KEY}/chunk-000/file-000.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    video_path.write_bytes(b"joined-video")


def test_inspect_validate_and_build_mapping(tmp_path: Path) -> None:
    source_root = tmp_path / "dataset_v21"
    target_root = tmp_path / "dataset_v30"
    _make_v21(source_root)
    _make_v30(target_root)

    source = inspect_v21_dataset(source_root)
    target = inspect_v30_dataset(target_root)
    validation = validate_migration(source_root, target_root, source, target, "full")
    mapping = build_episode_mapping(source_root, target_root, source, target)

    assert source["total_frames"] == target["total_frames"] == 5
    assert validation["status"] == "pass"
    assert validation["tabular_values"]["rows_compared"] == 5
    assert [item["column"] for item in validation["tabular_values"]["representation_changes"]] == [
        "observation.state",
        "action",
    ]
    assert mapping["episodes"][1]["dataset_from_index"] == 2
    assert mapping["episodes"][1]["dataset_to_index"] == 5
    assert mapping["episodes"][1]["videos"][VIDEO_KEY]["from_timestamp_s"] == pytest.approx(0.1)


def test_v21_inspection_rejects_wrong_version(tmp_path: Path) -> None:
    source_root = tmp_path / "dataset"
    _make_v21(source_root)
    info_path = source_root / "meta/info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    info["codebase_version"] = "v3.0"
    _write_json(info_path, info)

    with pytest.raises(MigrationError, match="仅支持 v2.1"):
        inspect_v21_dataset(source_root)


def test_official_command_is_local_and_disables_upload(tmp_path: Path) -> None:
    command = _official_command(
        Path("/opt/lerobot-v3/bin/python"),
        "local/test_dataset",
        tmp_path / "staging",
        100,
        500,
    )

    assert command[:3] == [
        "/opt/lerobot-v3/bin/python",
        "-m",
        "lerobot.scripts.convert_dataset_v21_to_v30",
    ]
    assert "--push-to-hub=false" in command
    assert f"--root={tmp_path / 'staging'}" in command


def test_python_executable_path_keeps_virtualenv_symlink(tmp_path: Path) -> None:
    real_python = tmp_path / "managed-python" / "python3.12"
    real_python.parent.mkdir()
    real_python.touch()
    virtualenv_python = tmp_path / "venv" / "bin" / "python"
    virtualenv_python.parent.mkdir(parents=True)
    virtualenv_python.symlink_to(real_python)

    normalized = _absolute_without_resolving_symlinks(virtualenv_python)

    assert normalized == virtualenv_python
    assert normalized != virtualenv_python.resolve()
