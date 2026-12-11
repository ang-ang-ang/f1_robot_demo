# LeRobot v2.1 → v3.0 安全迁移指南

## 1. 工具目标

`convert_lerobot_v21_to_v30.py` 用于把本地 LeRobot v2.1 数据集迁移为 LeRobot v3.0。它实际调用
Hugging Face LeRobot 官方模块：

```text
lerobot.scripts.convert_dataset_v21_to_v30
```

本工具不重新实现官方的 Parquet、视频和元数据转换算法，只在官方工具外增加：

1. v2.1 输入结构和 Episode 完整性检查；
2. 独立工作区，避免官方工具原地改名生产数据；
3. 转换前后 Episode、帧数、任务、Feature 和相机流一致性检查；
4. 可选的全量 Parquet 逐列等值比较；
5. 使用 v3 `LeRobotDataset` 加载首尾帧；
6. v2.1 Episode 文件到 v3 数据/视频分片的映射；
7. JSON、Markdown 和官方转换日志。

> 官方转换器会把 `--root` 原目录移动成 `<root>_old`，再用 v3 输出替换原目录。因此不要直接对唯一的
> v2.1 数据执行官方命令。本工具先复制到隔离工作区，官方转换器只会改动这个临时副本。

## 2. 版本与环境隔离

当前 F1 项目和 OpenPI 使用旧版 LeRobot API，用于读取 v2.1；LeRobot 0.6.1 要求 Python 3.12，且依赖版本
与当前 OpenPI 环境不同。不要在现有项目 `.venv` 或 OpenPI 环境中直接升级 LeRobot。

推荐在仓库根目录创建独立环境：

```bash
cd /home/test/f1_robot_demo

python3.12 -m venv .venv-lerobot-v3
.venv-lerobot-v3/bin/python -m pip install --upgrade pip
.venv-lerobot-v3/bin/python -m pip install -r data_process/requirements-lerobot-v3.txt
```

运行包装器时不需要激活 `.venv-lerobot-v3`。`uv run` 继续使用项目的 `.venv` 执行包装器，包装器通过
`--python-executable .venv-lerobot-v3/bin/python` 单独调用官方转换器。若已经激活 v3 环境，`uv run` 可能提示
`VIRTUAL_ENV` 与项目 `.venv` 不一致；该提示不影响转换，也可以先执行 `deactivate` 后再运行下面的命令。

验证官方转换器：

```bash
.venv-lerobot-v3/bin/python -c \
  "import lerobot.scripts.convert_dataset_v21_to_v30 as m; print(m.V21, m.V30)"
```

系统还应提供 FFmpeg：

```bash
ffmpeg -version
ffprobe -version
```

## 3. 推荐目录

不要覆盖原有 v2.1 数据，建议保留两个目录：

```text
artifacts/data_1009/
├── lerobot/          # 现有 v2.1，继续用于 LabelVLA 和当前 OpenPI
├── lerobot_v30/      # 新生成的 v3.0
└── migration_reports/
```

## 4. 先运行 Dry-run

从项目环境运行包装器，并通过 `--python-executable` 指定独立 v3 环境：

```bash
cd /home/test/f1_robot_demo

uv run python -m data_process.convert_lerobot_v21_to_v30 \
  --input-root artifacts/data_1009/lerobot \
  --output-root artifacts/data_1009/lerobot_v30 \
  --python-executable .venv-lerobot-v3/bin/python \
  --repo-id local/data_1009_v30 \
  --report-dir artifacts/data_1009/migration_reports \
  --dry-run
```

Dry-run 会检查：

- 输入版本必须是 `v2.1`；
- `info.json`、`episodes.jsonl`、`episodes_stats.jsonl`、`tasks.jsonl` 存在；
- Episode 编号从 0 连续递增；
- 每个 Episode 都有一个 Parquet；
- Parquet 行数等于 `episodes.jsonl` 中的 length；
- 每个 video feature 都有相同数量的 Episode MP4；
- `info.json` 的 Episode、帧和任务总数与实际文件一致；
- 指定的 Python 中存在官方 v2.1→v3.0 转换模块。

Dry-run 不会复制数据，也不会生成 v3 输出。

## 5. 正式转换

```bash
uv run python -m data_process.convert_lerobot_v21_to_v30 \
  --input-root artifacts/data_1009/lerobot \
  --output-root artifacts/data_1009/lerobot_v30 \
  --python-executable .venv-lerobot-v3/bin/python \
  --repo-id local/data_1009_v30 \
  --report-dir artifacts/data_1009/migration_reports
```

默认参数：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data-file-size-mb` | 100 | v3 数据 Parquet 的目标分片大小 |
| `--video-file-size-mb` | 500 | 每路相机 v3 MP4 的目标分片大小 |
| `--copy-mode` | `copy` | 完整复制到隔离工作区，最安全 |
| `--validation-level` | `full` | 全量比较迁移前后 Parquet 每一列 |
| Loader 校验 | 开启 | 用 v3 LeRobotDataset 解码首尾帧 |

正式流程为：

```text
检查 v2.1
  → 复制到隐藏临时工作区
  → 调用官方转换模块，禁止上传 Hub
  → 检查 v3 目录结构和元数据
  → 全量比较 v2.1/v3 Parquet
  → 用 v3 LeRobotDataset 加载首尾帧
  → 生成 Episode 映射
  → 将临时 v3 原子移动到 output-root
  → 删除临时 v2.1 副本
```

转换期间需要额外磁盘空间。默认 `copy` 模式的峰值约为：

```text
原始 v2.1 + 临时 v2.1 副本 + 临时 v3 + 最终 v3
```

发布最终输出前，临时 v2.1 副本会被删除。若数据量很大且确认使用的官方转换器不会原地修改文件内容，可以使用：

```bash
--copy-mode hardlink
```

Hardlink 只复制目录项，速度更快且节省临时空间，但安全隔离能力低于完整复制，因此不作为默认值。

## 6. 覆盖已有输出

默认拒绝覆盖已有 `--output-root`。重新转换时使用：

```bash
--overwrite
```

工具会先完成临时转换和校验，再替换已有输出；不会在转换开始时删除旧输出。如果发布新输出失败，会尝试恢复旧目录。

## 7. 校验等级

### 7.1 full

默认值：

```bash
--validation-level full
```

会读取全部 v2.1 和 v3 Parquet，并逐列比较元素值、空值位置和向量长度。官方迁移器会把部分
`fixed_size_list<float>[N]` 重写为 `list<float>`；这种仅存储表示变化、元素值和每行向量长度完全一致的情况会记录到
`representation_changes`，但不会误判为数值损坏。适合当前数据和最终交付验收。

### 7.2 metadata

```bash
--validation-level metadata
```

只比较版本、FPS、Episode、帧数、任务、Feature、视频流和 Episode 边界，不读取所有 Parquet 值。仅建议超大数据集的
快速检查，不能替代最终全量验收。

### 7.3 跳过 Loader 解码

如果机器没有可用的视频解码后端，可以临时使用：

```bash
--skip-loader-validation
```

该参数只跳过 v3 `LeRobotDataset` 首尾帧解码，不跳过结构检查和 Parquet 校验。正式交付前应在训练环境重新完成
Loader 校验。

## 8. 报告产物

每次运行会生成独立报告目录：

```text
migration_reports/<UTC时间>_<输出目录名>/
├── migration_report.json
├── migration_report.md
├── episode_mapping.json
└── official_converter.log
```

成功后还会把报告复制到 v3 数据集的：

```text
meta/f1_v21_to_v30_migration.json
meta/f1_v21_to_v30_migration.md
meta/f1_v21_to_v30_episode_mapping.json
```

### 8.1 migration_report.json

包含：

- 命令参数和转换环境；
- LeRobot/Python 版本；
- v2.1 和 v3 文件数量与数据规模；
- 元数据一致性结果；
- Parquet 全量比较结果；
- v3 Loader 首尾帧加载结果；
- 失败异常和 traceback。

### 8.2 episode_mapping.json

记录每个 v2.1 Episode 在 v3 中的位置：

```json
{
  "episode_index": 0,
  "source_data": "data/chunk-000/episode_000000.parquet",
  "target_data": "data/chunk-000/file-000.parquet",
  "dataset_from_index": 0,
  "dataset_to_index": 1062,
  "videos": {
    "observation.images.head": {
      "source": "videos/chunk-000/observation.images.head/episode_000000.mp4",
      "target": "videos/observation.images.head/chunk-000/file-000.mp4",
      "from_timestamp_s": 0.0,
      "to_timestamp_s": 53.1
    }
  }
}
```

该文件用于从 v3 全局帧或视频时间位置追溯到原始 v2.1 Episode，之后还可结合已有重采样 JSON 继续追溯到 MCAP。

## 9. 失败处理

默认情况下，失败会：

1. 保存失败报告和 traceback；
2. 保留 `official_converter.log`；
3. 删除临时工作区；
4. 不修改输入 v2.1；
5. 不发布不完整的 v3 输出。

需要查看官方转换器的中间文件时使用：

```bash
--keep-staging-on-failure
```

隐藏临时目录位于输出目录的父目录，名称类似：

```text
.lerobot_v30.v21-stage-xxxxxxxxxx
.lerobot_v30.v21-stage-xxxxxxxxxx_old
.lerobot_v30.v21-stage-xxxxxxxxxx_v30
```

排查后再手动删除这些临时目录。

## 10. 与 LabelVLA 和 OpenPI 的关系

- LabelVLA 当前原生读取 v2.1，因此继续使用原有 v2.1 目录进行标注；
- 当前 OpenPI 固定到旧 LeRobot API，训练前不要假设它能直接读取 v3；
- `segments/` 标注文件不由官方迁移器处理，需要在确认 Episode/frame 编号不变后单独复制或转成训练字段；
- 在 OpenPI v3 Loader 完成适配前，建议同时保留 v2.1 和 v3.0。

## 11. 官方资料

- LeRobot Dataset v3：<https://github.com/huggingface/lerobot/blob/main/docs/source/lerobot-dataset-v3.mdx>
- v3 数据迁移说明：<https://github.com/huggingface/lerobot/blob/main/docs/source/porting_datasets_v3.mdx>
- 官方转换器：<https://github.com/huggingface/lerobot/blob/main/src/lerobot/scripts/convert_dataset_v21_to_v30.py>
