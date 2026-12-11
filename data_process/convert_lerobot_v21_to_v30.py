# ruff: noqa: RUF001
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

V21 = "v2.1"
V30 = "v3.0"
DEFAULT_DATA_FILE_SIZE_MB = 100
DEFAULT_VIDEO_FILE_SIZE_MB = 500
OFFICIAL_CONVERTER_MODULE = "lerobot.scripts.convert_dataset_v21_to_v30"
EPISODE_FILE_RE = re.compile(r"episode_(\d+)\.(?:parquet|mp4)$")


class MigrationError(RuntimeError):
    pass


@dataclass(frozen=True)
class MigrationPaths:
    staging_root: Path
    official_old_root: Path
    official_new_root: Path
    previous_output_backup: Path


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


def _relative_paths(paths: list[Path], root: Path) -> list[str]:
    return [path.relative_to(root).as_posix() for path in paths]


def _absolute_without_resolving_symlinks(path: Path) -> Path:
    return Path(os.path.abspath(path.expanduser()))


def _episode_index_from_path(path: Path) -> int:
    match = EPISODE_FILE_RE.fullmatch(path.name)
    if match is None:
        raise MigrationError(f"无法从文件名解析 Episode 编号：{path}")
    return int(match.group(1))


def _load_pyarrow_modules():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise MigrationError(
            "缺少 pyarrow；请在项目环境中执行 `uv sync`，或在迁移环境中安装 LeRobot dataset 依赖。"
        ) from exc
    return pa, pq


def _require_files(root: Path, relative_paths: list[str]) -> None:
    missing = [relative_path for relative_path in relative_paths if not (root / relative_path).is_file()]
    if missing:
        raise MigrationError(f"数据集缺少必要文件：{missing}")


def _video_keys(info: dict[str, Any]) -> list[str]:
    features = info.get("features", {})
    return sorted(key for key, value in features.items() if value.get("dtype") == "video")


def inspect_v21_dataset(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise MigrationError(f"v2.1 输入目录不存在：{root}")

    _require_files(
        root,
        [
            "meta/info.json",
            "meta/episodes.jsonl",
            "meta/episodes_stats.jsonl",
            "meta/tasks.jsonl",
        ],
    )
    info = _read_json(root / "meta/info.json")
    if info.get("codebase_version") != V21:
        raise MigrationError(f"输入数据集版本为 {info.get('codebase_version')!r}，官方迁移器仅支持 {V21} → {V30}。")

    episodes = sorted(_read_jsonl(root / "meta/episodes.jsonl"), key=lambda item: item["episode_index"])
    episode_stats = sorted(_read_jsonl(root / "meta/episodes_stats.jsonl"), key=lambda item: item["episode_index"])
    tasks = sorted(_read_jsonl(root / "meta/tasks.jsonl"), key=lambda item: item["task_index"])
    if not episodes:
        raise MigrationError("输入 v2.1 数据集没有 Episode。")
    expected_indices = list(range(len(episodes)))
    episode_indices = [int(item["episode_index"]) for item in episodes]
    stats_indices = [int(item["episode_index"]) for item in episode_stats]
    task_indices = [int(item["task_index"]) for item in tasks]
    if episode_indices != expected_indices:
        raise MigrationError(f"episodes.jsonl 的 Episode 编号必须从 0 连续递增，实际为 {episode_indices}。")
    if stats_indices != expected_indices:
        raise MigrationError(f"episodes_stats.jsonl 的 Episode 编号与 Episode 不一致：{stats_indices}。")
    if task_indices != list(range(len(tasks))):
        raise MigrationError(f"tasks.jsonl 的任务编号必须从 0 连续递增，实际为 {task_indices}。")

    data_files = sorted((root / "data").glob("*/*.parquet"))
    data_indices = [_episode_index_from_path(path) for path in data_files]
    if data_indices != expected_indices:
        raise MigrationError(f"v2.1 Parquet 文件必须与 Episode 一一对应，实际编号为 {data_indices}。")

    _, parquet = _load_pyarrow_modules()
    parquet_rows: list[int] = []
    for episode_index, (episode, path) in enumerate(zip(episodes, data_files, strict=True)):
        parquet_file = parquet.ParquetFile(path)
        metadata = parquet_file.metadata
        row_count = metadata.num_rows
        expected_length = int(episode["length"])
        if row_count != expected_length:
            raise MigrationError(
                f"{path.relative_to(root)} 有 {row_count} 行，但 episodes.jsonl 声明长度为 {expected_length}。"
            )
        schema_names = set(parquet_file.schema_arrow.names)
        index_columns = [name for name in ("episode_index", "frame_index") if name in schema_names]
        index_table = parquet.read_table(path, columns=index_columns)
        if "episode_index" in index_columns:
            embedded_episode_indices = set(index_table["episode_index"].to_pylist())
            if embedded_episode_indices != {episode_index}:
                raise MigrationError(
                    f"{path.relative_to(root)} 内部 episode_index={sorted(embedded_episode_indices)}，"
                    f"预期为 {episode_index}。"
                )
        if "frame_index" in index_columns:
            embedded_frame_indices = index_table["frame_index"].to_pylist()
            if embedded_frame_indices != list(range(row_count)):
                raise MigrationError(f"{path.relative_to(root)} 内部 frame_index 不是 0..{row_count - 1}。")
        parquet_rows.append(row_count)

    declared_episodes = int(info.get("total_episodes", len(episodes)))
    declared_frames = int(info.get("total_frames", sum(parquet_rows)))
    declared_tasks = int(info.get("total_tasks", len(tasks)))
    if declared_episodes != len(episodes):
        raise MigrationError(f"info.json total_episodes={declared_episodes}，实际为 {len(episodes)}。")
    if declared_frames != sum(parquet_rows):
        raise MigrationError(f"info.json total_frames={declared_frames}，实际 Parquet 行数为 {sum(parquet_rows)}。")
    if declared_tasks != len(tasks):
        raise MigrationError(f"info.json total_tasks={declared_tasks}，实际为 {len(tasks)}。")

    videos: dict[str, dict[str, Any]] = {}
    for video_key in _video_keys(info):
        files = sorted((root / "videos").glob(f"*/{video_key}/*.mp4"))
        indices = [_episode_index_from_path(path) for path in files]
        if indices != expected_indices:
            raise MigrationError(f"视频流 {video_key} 的 Episode 文件不完整，实际编号为 {indices}。")
        videos[video_key] = {
            "file_count": len(files),
            "total_bytes": sum(path.stat().st_size for path in files),
            "files": _relative_paths(files, root),
        }
    declared_videos = int(info.get("total_videos", sum(item["file_count"] for item in videos.values())))
    actual_videos = sum(item["file_count"] for item in videos.values())
    if declared_videos != actual_videos:
        raise MigrationError(f"info.json total_videos={declared_videos}，实际为 {actual_videos}。")

    return {
        "root": str(root),
        "codebase_version": info["codebase_version"],
        "fps": int(info["fps"]),
        "total_episodes": len(episodes),
        "total_frames": sum(parquet_rows),
        "total_tasks": len(tasks),
        "features": sorted(info.get("features", {})),
        "video_keys": sorted(videos),
        "data_file_count": len(data_files),
        "data_total_bytes": sum(path.stat().st_size for path in data_files),
        "data_files": _relative_paths(data_files, root),
        "episode_lengths": parquet_rows,
        "videos": videos,
        "episodes": episodes,
    }


def _read_v3_episode_rows(root: Path) -> list[dict[str, Any]]:
    _, parquet = _load_pyarrow_modules()
    episode_files = sorted((root / "meta/episodes").glob("*/*.parquet"))
    if not episode_files:
        raise MigrationError("v3 输出缺少 meta/episodes/chunk-*/file-*.parquet。")
    rows: list[dict[str, Any]] = []
    for path in episode_files:
        rows.extend(parquet.read_table(path).to_pylist())
    return sorted(rows, key=lambda item: int(item["episode_index"]))


def inspect_v30_dataset(root: Path) -> dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise MigrationError(f"v3 输出目录不存在：{root}")
    _require_files(root, ["meta/info.json", "meta/stats.json", "meta/tasks.parquet"])
    info = _read_json(root / "meta/info.json")
    if info.get("codebase_version") != V30:
        raise MigrationError(f"输出数据集版本不是 {V30}：{info.get('codebase_version')!r}")

    _, parquet = _load_pyarrow_modules()
    episode_rows = _read_v3_episode_rows(root)
    expected_indices = list(range(len(episode_rows)))
    episode_indices = [int(row["episode_index"]) for row in episode_rows]
    if episode_indices != expected_indices:
        raise MigrationError(f"v3 Episode 编号不连续：{episode_indices}")

    data_files = sorted((root / "data").glob("*/*.parquet"))
    if not data_files:
        raise MigrationError("v3 输出缺少 data/chunk-*/file-*.parquet。")
    data_rows = [parquet.ParquetFile(path).metadata.num_rows for path in data_files]
    task_count = parquet.ParquetFile(root / "meta/tasks.parquet").metadata.num_rows
    video_files: dict[str, list[Path]] = {}
    for video_key in _video_keys(info):
        files = sorted((root / "videos" / video_key).glob("*/*.mp4"))
        if not files:
            raise MigrationError(f"v3 输出缺少视频流 {video_key} 的 MP4 分片。")
        video_files[video_key] = files

    actual_values = {
        "total_episodes": len(episode_rows),
        "total_frames": sum(data_rows),
        "total_tasks": task_count,
    }
    for key, actual_value in actual_values.items():
        if int(info.get(key, actual_value)) != actual_value:
            raise MigrationError(f"v3 info.json {key}={info.get(key)}，实际为 {actual_value}。")

    return {
        "root": str(root),
        "codebase_version": info["codebase_version"],
        "fps": int(info["fps"]),
        "total_episodes": len(episode_rows),
        "total_frames": sum(data_rows),
        "total_tasks": task_count,
        "features": sorted(info.get("features", {})),
        "video_keys": sorted(video_files),
        "data_file_count": len(data_files),
        "data_total_bytes": sum(path.stat().st_size for path in data_files),
        "data_files": _relative_paths(data_files, root),
        "video_files": {
            key: {
                "file_count": len(paths),
                "total_bytes": sum(path.stat().st_size for path in paths),
                "files": _relative_paths(paths, root),
            }
            for key, paths in video_files.items()
        },
        "episode_rows": episode_rows,
    }


def _format_v3_path(template: str, *, chunk_index: int, file_index: int, video_key: str | None = None) -> str:
    values: dict[str, Any] = {"chunk_index": chunk_index, "file_index": file_index}
    if video_key is not None:
        values["video_key"] = video_key
    return template.format(**values)


def build_episode_mapping(source_root: Path, target_root: Path, source: dict[str, Any], target: dict[str, Any]) -> dict:
    source_info = _read_json(source_root / "meta/info.json")
    target_info = _read_json(target_root / "meta/info.json")
    video_keys = target["video_keys"]
    mappings = []
    for source_episode, target_episode in zip(source["episodes"], target["episode_rows"], strict=True):
        episode_index = int(source_episode["episode_index"])
        mapping: dict[str, Any] = {
            "episode_index": episode_index,
            "length": int(source_episode["length"]),
            "tasks": source_episode.get("tasks", []),
            "source_data": source_info["data_path"].format(
                episode_chunk=episode_index // int(source_info.get("chunks_size", 1000)),
                episode_index=episode_index,
            ),
            "target_data": _format_v3_path(
                target_info["data_path"],
                chunk_index=int(target_episode["data/chunk_index"]),
                file_index=int(target_episode["data/file_index"]),
            ),
            "dataset_from_index": int(target_episode["dataset_from_index"]),
            "dataset_to_index": int(target_episode["dataset_to_index"]),
            "videos": {},
        }
        for video_key in video_keys:
            source_video = source_info["video_path"].format(
                episode_chunk=episode_index // int(source_info.get("chunks_size", 1000)),
                video_key=video_key,
                episode_index=episode_index,
            )
            target_video = _format_v3_path(
                target_info["video_path"],
                video_key=video_key,
                chunk_index=int(target_episode[f"videos/{video_key}/chunk_index"]),
                file_index=int(target_episode[f"videos/{video_key}/file_index"]),
            )
            mapping["videos"][video_key] = {
                "source": source_video,
                "target": target_video,
                "from_timestamp_s": float(target_episode[f"videos/{video_key}/from_timestamp"]),
                "to_timestamp_s": float(target_episode[f"videos/{video_key}/to_timestamp"]),
            }
        mappings.append(mapping)
    return {
        "source_root": str(source_root),
        "target_root": str(target_root),
        "source_version": V21,
        "target_version": V30,
        "episodes": mappings,
    }


def _is_list_type(arrow, data_type) -> bool:
    return (
        arrow.types.is_list(data_type)
        or arrow.types.is_large_list(data_type)
        or arrow.types.is_fixed_size_list(data_type)
    )


def _arrow_arrays_semantically_equal(arrow, compute, source_array, target_array) -> bool:
    if len(source_array) != len(target_array):
        return False
    if source_array.equals(target_array):
        return True

    source_is_list = _is_list_type(arrow, source_array.type)
    target_is_list = _is_list_type(arrow, target_array.type)
    if source_is_list or target_is_list:
        if not source_is_list or not target_is_list:
            return False
        if not compute.is_null(source_array).equals(compute.is_null(target_array)):
            return False
        source_lengths = compute.list_value_length(source_array)
        target_lengths = compute.list_value_length(target_array)
        if not source_lengths.equals(target_lengths):
            return False
        return _arrow_arrays_semantically_equal(
            arrow,
            compute,
            compute.list_flatten(source_array),
            compute.list_flatten(target_array),
        )

    if source_array.type != target_array.type:
        return False
    if not compute.is_null(source_array).equals(compute.is_null(target_array)):
        return False
    if source_array.null_count:
        source_array = compute.drop_null(source_array)
        target_array = compute.drop_null(target_array)
    if arrow.types.is_floating(source_array.type):
        equal_values = compute.equal(source_array, target_array)
        both_nan = compute.and_kleene(compute.is_nan(source_array), compute.is_nan(target_array))
        matches = compute.or_kleene(equal_values, both_nan)
        return bool(compute.all(matches).as_py())
    return source_array.equals(target_array)


def _compare_arrow_data(source_root: Path, target_root: Path) -> dict[str, Any]:
    arrow, parquet = _load_pyarrow_modules()
    import pyarrow.compute as compute

    source_paths = sorted((source_root / "data").glob("*/*.parquet"))
    target_paths = sorted((target_root / "data").glob("*/*.parquet"))
    source_table = arrow.concat_tables([parquet.read_table(path) for path in source_paths], promote_options="default")
    target_table = arrow.concat_tables([parquet.read_table(path) for path in target_paths], promote_options="default")
    if source_table.column_names != target_table.column_names:
        raise MigrationError(
            f"迁移前后 Parquet 列不一致：source={source_table.column_names}, target={target_table.column_names}"
        )
    mismatched_columns = []
    representation_changes = []
    for name in source_table.column_names:
        source_array = source_table[name].combine_chunks()
        target_array = target_table[name].combine_chunks()
        if source_array.type != target_array.type:
            representation_changes.append(
                {
                    "column": name,
                    "source_type": str(source_array.type),
                    "target_type": str(target_array.type),
                }
            )
        if not _arrow_arrays_semantically_equal(arrow, compute, source_array, target_array):
            mismatched_columns.append(name)
    if mismatched_columns:
        raise MigrationError(f"迁移前后 Parquet 数值不一致，异常列：{mismatched_columns}")
    return {
        "status": "pass",
        "rows_compared": source_table.num_rows,
        "columns_compared": len(source_table.column_names),
        "column_names": source_table.column_names,
        "representation_changes": representation_changes,
    }


def validate_migration(
    source_root: Path,
    target_root: Path,
    source: dict[str, Any],
    target: dict[str, Any],
    validation_level: Literal["metadata", "full"],
) -> dict[str, Any]:
    checks = {
        "version": target["codebase_version"] == V30,
        "fps": source["fps"] == target["fps"],
        "total_episodes": source["total_episodes"] == target["total_episodes"],
        "total_frames": source["total_frames"] == target["total_frames"],
        "total_tasks": source["total_tasks"] == target["total_tasks"],
        "features": source["features"] == target["features"],
        "video_keys": source["video_keys"] == target["video_keys"],
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise MigrationError(f"迁移后元数据一致性检查失败：{failed}")

    target_info = _read_json(target_root / "meta/info.json")
    expected_dataset_from_index = 0
    for source_episode, target_episode in zip(source["episodes"], target["episode_rows"], strict=True):
        episode_index = int(source_episode["episode_index"])
        dataset_from_index = int(target_episode["dataset_from_index"])
        dataset_to_index = int(target_episode["dataset_to_index"])
        if dataset_from_index != expected_dataset_from_index:
            raise MigrationError(
                f"Episode {episode_index} 的 dataset_from_index={dataset_from_index}，"
                f"预期为 {expected_dataset_from_index}。"
            )
        target_length = dataset_to_index - dataset_from_index
        if target_length != int(source_episode["length"]):
            raise MigrationError(
                f"Episode {episode_index} 长度不一致：source={source_episode['length']}, target={target_length}"
            )
        expected_dataset_from_index = dataset_to_index
        if target_episode.get("tasks", []) != source_episode.get("tasks", []):
            raise MigrationError(f"Episode {episode_index} 的任务文本在迁移前后不一致。")
        target_data_path = target_root / _format_v3_path(
            target_info["data_path"],
            chunk_index=int(target_episode["data/chunk_index"]),
            file_index=int(target_episode["data/file_index"]),
        )
        if not target_data_path.is_file():
            raise MigrationError(f"Episode {episode_index} 引用的数据分片不存在：{target_data_path}")
        for video_key in target["video_keys"]:
            start = float(target_episode[f"videos/{video_key}/from_timestamp"])
            end = float(target_episode[f"videos/{video_key}/to_timestamp"])
            if end <= start:
                raise MigrationError(f"Episode {episode_index} 的 {video_key} 视频时间范围无效：{start}..{end}")
            target_video_path = target_root / _format_v3_path(
                target_info["video_path"],
                video_key=video_key,
                chunk_index=int(target_episode[f"videos/{video_key}/chunk_index"]),
                file_index=int(target_episode[f"videos/{video_key}/file_index"]),
            )
            if not target_video_path.is_file():
                raise MigrationError(f"Episode {episode_index} 引用的视频分片不存在：{target_video_path}")

    if expected_dataset_from_index != target["total_frames"]:
        raise MigrationError(
            f"最后一个 Episode 的 dataset_to_index={expected_dataset_from_index}，"
            f"但数据集共有 {target['total_frames']} 帧。"
        )

    tabular = {"status": "skipped", "reason": "validation_level=metadata"}
    if validation_level == "full":
        tabular = _compare_arrow_data(source_root, target_root)
    return {"status": "pass", "checks": checks, "tabular_values": tabular}


def _probe_converter_environment(python_executable: Path) -> dict[str, Any]:
    probe = """
import importlib.metadata
import importlib.util
import json
import sys
module = 'lerobot.scripts.convert_dataset_v21_to_v30'
spec = importlib.util.find_spec(module)
payload = {
    'python': sys.executable,
    'python_version': sys.version.split()[0],
    'lerobot_version': importlib.metadata.version('lerobot'),
    'converter_module': module,
    'converter_available': spec is not None,
}
print(json.dumps(payload))
raise SystemExit(0 if spec is not None else 2)
"""
    try:
        result = subprocess.run(
            [str(python_executable), "-c", probe],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError as exc:
        raise MigrationError(f"无法执行 v3 Python：{python_executable}: {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise MigrationError(
            f"{python_executable} 中没有官方迁移器 {OFFICIAL_CONVERTER_MODULE}。"
            "请按文档创建独立 LeRobot v3 环境。"
            f"\n环境探测输出：{detail}"
        )
    return json.loads(result.stdout.strip().splitlines()[-1])


def _official_command(
    python_executable: Path,
    repo_id: str,
    staging_root: Path,
    data_file_size_mb: int,
    video_file_size_mb: int,
) -> list[str]:
    return [
        str(python_executable),
        "-m",
        OFFICIAL_CONVERTER_MODULE,
        f"--repo-id={repo_id}",
        f"--root={staging_root}",
        "--push-to-hub=false",
        f"--data-file-size-in-mb={data_file_size_mb}",
        f"--video-file-size-in-mb={video_file_size_mb}",
    ]


def _run_streaming_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_handle.write(line)
        return_code = process.wait()
    if return_code != 0:
        raise MigrationError(f"官方 LeRobot 转换器退出码为 {return_code}；详情见 {log_path}")


def _run_loader_validation(python_executable: Path, repo_id: str, root: Path) -> dict[str, Any]:
    script = """
import json
import sys
from pathlib import Path
from lerobot.datasets import LeRobotDataset
repo_id, root = sys.argv[1], Path(sys.argv[2])
dataset = LeRobotDataset(repo_id=repo_id, root=root)
first = dataset[0]
last = dataset[len(dataset) - 1]
print(json.dumps({
    'status': 'pass',
    'length': len(dataset),
    'first_keys': sorted(first),
    'last_keys': sorted(last),
}))
"""
    result = subprocess.run(
        [str(python_executable), "-c", script, repo_id, str(root)],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise MigrationError(f"LeRobot v3 加载验证失败：\n{result.stderr.strip() or result.stdout.strip()}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def _copy_source(source_root: Path, staging_root: Path, copy_mode: Literal["copy", "hardlink"]) -> None:
    copy_function = shutil.copy2 if copy_mode == "copy" else os.link
    shutil.copytree(source_root, staging_root, copy_function=copy_function)


def _migration_paths(output_root: Path, run_token: str) -> MigrationPaths:
    staging_root = output_root.parent / f".{output_root.name}.v21-stage-{run_token}"
    return MigrationPaths(
        staging_root=staging_root,
        official_old_root=staging_root.parent / f"{staging_root.name}_old",
        official_new_root=staging_root.parent / f"{staging_root.name}_v30",
        previous_output_backup=output_root.parent / f".{output_root.name}.previous-{run_token}",
    )


def _cleanup_paths(paths: list[Path]) -> None:
    for path in paths:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def _publish_output(staging_root: Path, output_root: Path, backup_root: Path, overwrite: bool) -> None:
    if output_root.exists():
        if not overwrite:
            raise MigrationError(f"输出目录已存在：{output_root}；如需替换请传入 --overwrite。")
        output_root.rename(backup_root)
    try:
        staging_root.rename(output_root)
    except Exception:
        if backup_root.exists() and not output_root.exists():
            backup_root.rename(output_root)
        raise
    if backup_root.exists():
        shutil.rmtree(backup_root)


def _markdown_report(report: dict[str, Any]) -> str:
    run = report["run"]
    source = report.get("source") or {}
    target = report.get("target") or {}
    validation = report.get("validation") or {}
    lines = [
        "# LeRobot v2.1 → v3.0 迁移报告",
        "",
        f"- 状态：`{run['status']}`",
        f"- 开始时间：`{run['started_at_utc']}`",
        f"- 完成时间：`{run.get('completed_at_utc', '-')}`",
        f"- 输入：`{run['input_root']}`",
        f"- 输出：`{run['output_root']}`",
        f"- 官方转换模块：`{OFFICIAL_CONVERTER_MODULE}`",
        f"- v3 Python：`{run['python_executable']}`",
        "",
        "## 数据规模",
        "",
        "| 指标 | v2.1 | v3.0 |",
        "| --- | ---: | ---: |",
        f"| Episode | {source.get('total_episodes', '-')} | {target.get('total_episodes', '-')} |",
        f"| 帧数 | {source.get('total_frames', '-')} | {target.get('total_frames', '-')} |",
        f"| 任务数 | {source.get('total_tasks', '-')} | {target.get('total_tasks', '-')} |",
        f"| Data 文件数 | {source.get('data_file_count', '-')} | {target.get('data_file_count', '-')} |",
        "",
        "## 校验",
        "",
        f"- 总体：`{validation.get('status', 'not_run')}`",
        f"- Parquet 数值：`{validation.get('tabular_values', {}).get('status', 'not_run')}`",
        f"- v3 加载：`{report.get('loader_validation', {}).get('status', 'not_run')}`",
    ]
    if run.get("error"):
        lines.extend(["", "## 错误", "", f"```text\n{run['error']}\n```"])
    lines.extend(
        [
            "",
            "## 产物",
            "",
            "- `migration_report.json`：完整机器可读报告",
            "- `episode_mapping.json`：v2.1 Episode 文件到 v3 数据/视频分片的映射",
            "- `official_converter.log`：官方转换器标准输出",
            "",
        ]
    )
    return "\n".join(lines)


def _save_report(report_dir: Path, report: dict[str, Any], mapping: dict[str, Any] | None = None) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    _write_json(report_dir / "migration_report.json", report)
    (report_dir / "migration_report.md").write_text(_markdown_report(report), encoding="utf-8")
    if mapping is not None:
        _write_json(report_dir / "episode_mapping.json", mapping)


def _save_embedded_report(root: Path, report: dict[str, Any], mapping: dict[str, Any]) -> None:
    meta_dir = root / "meta"
    _write_json(meta_dir / "f1_v21_to_v30_migration.json", report)
    (meta_dir / "f1_v21_to_v30_migration.md").write_text(_markdown_report(report), encoding="utf-8")
    _write_json(meta_dir / "f1_v21_to_v30_episode_mapping.json", mapping)


def migrate(args: argparse.Namespace) -> tuple[Path | None, Path]:
    input_root = args.input_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    python_executable = _absolute_without_resolving_symlinks(args.python_executable)
    if input_root == output_root:
        raise MigrationError("输入和输出目录不能相同；本工具禁止原地迁移。")
    if input_root in output_root.parents or output_root in input_root.parents:
        raise MigrationError("输入和输出目录不能互相包含。")
    if args.data_file_size_mb <= 0 or args.video_file_size_mb <= 0:
        raise MigrationError("分片大小必须为正整数。")

    run_token = uuid4().hex[:10]
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    report_base = (
        args.report_dir.expanduser().resolve()
        if args.report_dir is not None
        else output_root.parent / "migration_reports"
    )
    if input_root == report_base or input_root in report_base.parents:
        raise MigrationError("报告目录不能位于输入 v2.1 数据集内部，否则会修改源数据。")
    if output_root == report_base or output_root in report_base.parents:
        raise MigrationError("报告目录不能位于尚未发布的 v3 输出目录内部。")
    report_dir = report_base / f"{timestamp}_{output_root.name}"
    paths = _migration_paths(output_root, run_token)
    report: dict[str, Any] = {
        "schema_version": 1,
        "run": {
            "status": "running",
            "started_at_utc": _utc_now(),
            "input_root": str(input_root),
            "output_root": str(output_root),
            "repo_id": args.repo_id,
            "python_executable": str(python_executable),
            "copy_mode": args.copy_mode,
            "validation_level": args.validation_level,
            "data_file_size_mb": args.data_file_size_mb,
            "video_file_size_mb": args.video_file_size_mb,
            "dry_run": args.dry_run,
        },
    }
    mapping = None
    try:
        source = inspect_v21_dataset(input_root)
        report["source"] = source
        environment = _probe_converter_environment(python_executable)
        report["converter_environment"] = environment
        command = _official_command(
            python_executable,
            args.repo_id,
            paths.staging_root,
            args.data_file_size_mb,
            args.video_file_size_mb,
        )
        report["run"]["official_command"] = command
        if args.dry_run:
            report["run"]["status"] = "dry_run_validated"
            report["run"]["completed_at_utc"] = _utc_now()
            _save_report(report_dir, report)
            return None, report_dir

        if output_root.exists() and not args.overwrite:
            raise MigrationError(f"输出目录已存在：{output_root}；如需替换请传入 --overwrite。")
        _cleanup_paths(
            [paths.staging_root, paths.official_old_root, paths.official_new_root, paths.previous_output_backup]
        )
        output_root.parent.mkdir(parents=True, exist_ok=True)
        print(f"复制 v2.1 数据到隔离工作区：{paths.staging_root}")
        _copy_source(input_root, paths.staging_root, args.copy_mode)
        print("调用官方 LeRobot v2.1 → v3.0 转换器 ...")
        _run_streaming_command(command, report_dir / "official_converter.log")

        target = inspect_v30_dataset(paths.staging_root)
        report["target"] = {key: value for key, value in target.items() if key != "episode_rows"}
        validation = validate_migration(
            input_root,
            paths.staging_root,
            source,
            target,
            args.validation_level,
        )
        report["validation"] = validation
        if args.skip_loader_validation:
            report["loader_validation"] = {"status": "skipped", "reason": "--skip-loader-validation"}
        else:
            print("使用 LeRobotDataset 加载首尾帧 ...")
            report["loader_validation"] = _run_loader_validation(python_executable, args.repo_id, paths.staging_root)

        mapping = build_episode_mapping(input_root, paths.staging_root, source, target)
        _publish_output(paths.staging_root, output_root, paths.previous_output_backup, args.overwrite)
        mapping["target_root"] = str(output_root)
        report["target"]["root"] = str(output_root)
        report["run"]["status"] = "completed"
        report["run"]["completed_at_utc"] = _utc_now()
        _cleanup_paths([paths.official_old_root, paths.official_new_root])
        _save_report(report_dir, report, mapping)
        _save_embedded_report(output_root, report, mapping)
        return output_root, report_dir
    except Exception as exc:
        report["run"]["status"] = "failed"
        report["run"]["completed_at_utc"] = _utc_now()
        report["run"]["error"] = f"{type(exc).__name__}: {exc}"
        report["run"]["traceback"] = traceback.format_exc()
        _save_report(report_dir, report, mapping)
        if not args.keep_staging_on_failure:
            _cleanup_paths([paths.staging_root, paths.official_old_root, paths.official_new_root])
        raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="安全包装 Hugging Face 官方工具，将本地 LeRobot v2.1 非破坏性迁移为 v3.0。"
    )
    parser.add_argument("--input-root", type=Path, required=True, help="v2.1 数据集根目录。")
    parser.add_argument("--output-root", type=Path, required=True, help="新建的 v3.0 数据集根目录。")
    parser.add_argument(
        "--python-executable",
        type=Path,
        default=Path(sys.executable),
        help="安装了官方 LeRobot v3 转换器的 Python，可指向独立 Conda/venv。",
    )
    parser.add_argument(
        "--repo-id",
        default="local/f1_dataset_v30",
        help="传给官方转换器和本地加载校验的合法 repo id；本地转换不会上传 Hub。",
    )
    parser.add_argument("--report-dir", type=Path, default=None, help="报告父目录。")
    parser.add_argument("--data-file-size-mb", type=int, default=DEFAULT_DATA_FILE_SIZE_MB)
    parser.add_argument("--video-file-size-mb", type=int, default=DEFAULT_VIDEO_FILE_SIZE_MB)
    parser.add_argument(
        "--copy-mode",
        choices=("copy", "hardlink"),
        default="copy",
        help="隔离工作区复制方式；copy 最安全，hardlink 更快但仅建议可信官方版本使用。",
    )
    parser.add_argument(
        "--validation-level",
        choices=("metadata", "full"),
        default="full",
        help="full 逐列比较迁移前后全部 Parquet 数据；metadata 只检查结构和数量。",
    )
    parser.add_argument("--skip-loader-validation", action="store_true", help="不使用 v3 LeRobotDataset 解码首尾帧。")
    parser.add_argument("--overwrite", action="store_true", help="校验成功后替换已有输出目录。")
    parser.add_argument("--dry-run", action="store_true", help="只检查 v2.1 数据和 v3 转换环境，不复制或转换。")
    parser.add_argument(
        "--keep-staging-on-failure",
        action="store_true",
        help="转换失败时保留隔离工作区，便于排查官方转换器。",
    )
    return parser


def main() -> None:
    args = _parser().parse_args()
    output_root, report_dir = migrate(args)
    if output_root is None:
        print("Dry-run 检查通过。")
    else:
        print(f"LeRobot v3.0 数据集：{output_root}")
    print(f"迁移报告：{report_dir}")


if __name__ == "__main__":
    main()
