# F1 数据时间戳检测、清洗与重采样说明

本文档说明 `data_process` 中时间戳处理管线的设计目标、算法流程、核心统计指标、默认阈值、输出文件和排查方法。适用对象是 F1 机器人采集的 ROS 2 MCAP Episode，重点覆盖三路相机、机器人状态和动作流。

本文档对应的主要实现如下：

| 阶段 | 命令入口 | 核心实现 | 主要产物 |
| --- | --- | --- | --- |
| 原始质量检测 | `analyze_f1_data_quality.py` | 原始流时间间隔、覆盖范围、同步误差等检查 | `quality_report.json/md`、`risks.csv` |
| 头相机时间戳清洗 | `clean_f1_mcap.py` | `cleaning.py` | 清洗后 MCAP、逐帧修正记录、清洗报告 |
| 固定频率重采样 | `resample_f1_mcap.py` | `resampling.py` | `resampling_mapping.json`、派生 MCAP、诊断话题 |
| 重采样误差分析 | `analyze_f1_resampling.py` | `resampling_analysis.py` | JSON/Markdown/CSV 统计和 PNG 图表 |
| MCAP 读写基础 | 无独立命令 | `mcap.py`、`mcap_writer.py` | 三种时间源、记录顺序、CDR 偏移和派生 MCAP |

> **重要原则**：检测、清洗和重采样是三个不同阶段。检测用于发现风险；清洗只修复有明确规则且可追溯的问题；重采样建立固定频率训练时间轴。不要把“重采样后看起来等间隔”误认为“原始数据质量良好”。

---

## 1. 为什么要保留多种时间戳

一条 ROS 2 图像消息进入 MCAP 时，通常能观察到三种时间：

### 1.1 Header timestamp

消息负载内 `std_msgs/Header.stamp` 的时间，本文记为：

\[
t_h = t_{header}
\]

它通常由传感器驱动或消息发布节点填写，语义最接近“图像被采集或生成的时刻”。模型训练中的跨模态对齐应优先使用这一时间轴。

主要风险：

- 驱动重复填写同一个时间；
- 时间回退或时钟重置；
- 帧已产生但 Header 未更新；
- 中间件或应用错误地使用批处理时刻；
- 某些消息根本没有 Header。

### 1.2 publish time

MCAP ROS 2 消息索引中记录的 publish time，本文记为：

\[
t_p = t_{publish}
\]

它更接近消息进入发布链路的时刻。它可辅助验证 Header 的顺序和延迟，但不应在未验证的情况下直接替代传感器采集时刻。

### 1.3 log time

消息写入 MCAP 的记录时间，本文记为：

\[
t_l = t_{log}
\]

它反映录包端何时接收到或写入消息。发生网络抖动、DDS 排队、CPU 阻塞、磁盘阻塞或批量写入时，`log_time` 可能明显偏离真实采集时间。

### 1.4 当前代码的主时间选择

`data_process/mcap.py` 为每条消息保留：

- `header_time_ns`；
- `publish_time_ns`；
- `log_time_ns`；
- MCAP 全局 `record_index`；
- 话题内 `topic_index`；
- CDR 负载在文件中的偏移。

用于分析和重采样的 `primary_time_ns` 按以下优先级选择：

1. Header 有效时使用 `header_time_ns`；
2. 否则使用大于 0 的 `publish_time_ns`；
3. 最后回退到 `log_time_ns`。

因此，报告里的“时间轴”不一定全部来自 Header。解释结果时必须同时查看该流实际使用的时间源。

### 1.5 推荐语义

| 用途 | 推荐时间 |
| --- | --- |
| 传感器、状态和动作的训练对齐 | 经质量验证或清洗后的 Header |
| 判断发布延迟 | `publish_time - header_time` |
| 判断录包阻塞 | `log_time - publish_time` |
| 保留原始 MCAP 顺序 | MCAP record order / `record_index` |
| Foxglove 派生文件播放轴 | 派生消息的 envelope log/publish time |

---

## 2. 完整处理流程

推荐执行顺序如下：

```text
原始 MCAP
   │
   ├── 1. 原始质量检测
   │      ├── 流内周期、重复、回退、Gap
   │      ├── Header/publish/log 延迟
   │      └── 跨流覆盖与同步风险
   │
   ├── 2. 时间戳清洗
   │      ├── 估计头相机正常周期
   │      ├── 鲁棒帧序号回归
   │      ├── 短异常段局部插值
   │      ├── 长异常段回归修复
   │      └── 输出逐帧 lineage 和风险等级
   │
   ├── 3. 清洗后质量复检
   │      └── 使用与原始数据相同的质量入口
   │
   ├── 4. 统一时间轴重采样
   │      ├── 求所有流的公共覆盖区间
   │      ├── 建立固定频率目标时间轴
   │      ├── 各流最近邻映射
   │      └── 保存原始→清洗→目标映射
   │
   ├── 5. 重采样统计与可视化
   │      ├── 流内周期和 Gap
   │      ├── 每个流的目标残差
   │      ├── 流间 Pairwise Skew
   │      └── 修正量、复用率和遗漏率
   │
   └── 6. LeRobot 转换
          └── 使用清洗或经审核的重采样数据
```

建议始终保存每个阶段的结果，不要只保留最终 LeRobot 数据。原始 MCAP、清洗修正表和重采样映射共同构成可追溯链路。

---

## 3. 原始时间戳检测

### 3.1 保持 MCAP 记录顺序

检测首先按 MCAP 消息记录顺序读取数据，不先按照 Header 排序。这样可以区分两类问题：

- **消息记录顺序正常、Header 异常**：更可能是 Header 填写错误；
- **Header 正常、记录顺序或 log time 异常**：更可能是网络、DDS 或录包阻塞。

如果先按 Header 排序，时间回退和乱序证据会被隐藏。

### 3.2 相邻时间步长

对同一流的时间序列：

\[
t_0,t_1,\ldots,t_{N-1}
\]

定义相邻间隔：

\[
\Delta t_i=t_i-t_{i-1},\quad i=1,\ldots,N-1
\]

基本判定包括：

- `Δt < -ε`：负间隔，时间发生回退；
- `|Δt| <= ε`：重复或数值近似重复；
- `Δt <= ε`：非递增时间；
- `Δt` 显著大于正常周期：可能丢帧、停顿或录制中断。

重采样分析默认：

```toml
duplicate_epsilon_ms = 0.05
```

即 0.05 ms 内的差异按近似重复处理。该值主要用于吸收纳秒转换和编码误差，不应大到掩盖真实帧间隔。

### 3.3 正常周期估计

质量统计使用所有大于重复容差的正间隔：

\[
S=\{\Delta t_i\mid \Delta t_i>\epsilon\}
\]

以中位数估计正常周期：

\[
T_{nominal}=\operatorname{median}(S)
\]

估计频率为：

\[
f_{effective}=\frac{1000}{T_{nominal,ms}}
\]

使用中位数而不是均值，是为了降低少量大 Gap、重复帧和异常阻塞对周期估计的影响。

### 3.4 Gap 检测

当前重采样统计的默认 Gap 门限为：

\[
T_{warning}=2.2T_{nominal}
\]

\[
T_{fail}=5.0T_{nominal}
\]

解释如下：

- `Δt <= 1.5T`：通常属于周期抖动，不单独列入 Gap 事件；
- `1.5T < Δt <= 2.2T`：记录为 `info`，可能接近漏 1 帧；
- `2.2T < Δt <= 5T`：记录为 `warning`，大概率存在丢帧或短暂停顿；
- `Δt > 5T`：记录为 `fail`，通常需要人工排查或切分 Episode。

为何使用 `2.2T` 而不是严格 `2T`：真实设备有周期抖动，`2.2T` 可避免把约两周期但略有调度误差的正常边界全部误判。该阈值是工程初值，不是硬件物理上限。

综合原始质量入口 `analyze_f1_data_quality.py` 还提供一组按流类型设置的绝对最大 Gap 初值：

| 流类型 | 默认最大 Gap |
| --- | ---: |
| 图像 | 70 ms |
| 状态 | 30 ms |
| 动作 | 120 ms |

这组绝对门限适合快速准入筛查，而 `2.2T/5T` 相对门限更适合比较不同源频率。两组规则回答的问题不同：绝对门限判断是否满足当前训练要求，相对门限判断相对该流自身正常周期是否发生漏帧。建议在报告中同时保留两者。

### 3.5 周期倍数直方图

为帮助判断“漏了几帧”，报告会把间隔近似划分为：

- `nonpositive_or_duplicate`；
- `1T`；
- `2T`；
- `3T`；
- `4T`；
- `>=5T`。

如果异常间隔大量集中在 `2T`、`3T`、`4T`，通常说明源流仍有稳定时钟，但发生了整数帧丢失。如果间隔无规律散布，则更可能是时钟填写、阻塞或重启问题。

### 3.6 三种时间之间的延迟

建议重点统计：

\[
d_{hp}=t_h-t_p
\]

\[
d_{lp}=t_l-t_p
\]

其中：

- `header_minus_publish_ms` 用于识别 Header 与发布时刻的偏移；
- `log_minus_publish_ms` 用于识别发布到录包之间的延迟；
- 默认 `log_publish_latency_warning_ms = 100.0`，超过 100 ms 时应关注录包阻塞。

判断时不应只看最大值，还应比较：

- 中位数：是否存在固定系统偏移；
- P95/P99：尾部延迟是否明显；
- 标准差：延迟是否稳定；
- 时间序列：异常是孤立点、连续区间还是周期性出现。

### 3.7 流覆盖范围

对每个流记录：

- 首个有效时间；
- 最后有效时间；
- 持续时长；
- 消息数；
- 相对其他流的开始偏差和结束偏差。

默认跨流起止偏差风险门限为 500 ms。若某路相机比其他流晚开始或早结束，应在统一时间轴时裁掉没有完整多流覆盖的头尾区域。

### 3.8 原始检测入口

```bash
cd /home/test/f1_robot_demo

uv run python -m data_process.analyze_f1_data_quality \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/raw_quality
```

对清洗后数据执行相同检测：

```bash
uv run python -m data_process.analyze_f1_data_quality \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/cleaned_quality
```

### 3.9 检测入口与正式清洗的区别

`analyze_f1_data_quality.py` 是较早实现的综合筛查入口。为完成预览采样，它和转换器中仍保留了兼容性的全局等距修复逻辑：当图像时间非单调时，可在首尾时间之间使用 `linspace` 构造临时时间轴。

该行为只适合：

- 生成质量预览；
- 防止旧流程因为非单调时间直接中断；
- 提示用户存在问题。

它不适合作为正式清洗依据，因为全局 `linspace` 会把局部异常平均分散到全部帧。正式的时间戳修复、风险分级和逐帧 lineage 必须以：

```text
clean_f1_mcap.py -> cleaning.py
```

的输出为准。建议始终先清洗，再把清洗后 MCAP 交给转换器，使转换器的旧版回退逻辑不被触发。

---

## 4. 头相机时间戳清洗算法

当前正式清洗针对配置中的头相机话题：

```toml
[cleaning.head_timestamp]
topic = "/camera/head/color/image_raw/compressed"
```

算法只修改该消息 CDR 负载中的 Header 时间字段，保持：

- MCAP 消息记录顺序不变；
- 消息数量不变；
- 图像 JPEG 字节不变；
- 非目标话题不变；
- publish time 和 log time 不变；
- 原始数据目录不变。

### 4.1 第一步：估计相机标称周期

如果配置了：

```toml
nominal_period_ms = 0.0
```

其中 `0.0` 表示自动估计。算法先计算 Header 相邻间隔，再选取位于以下范围的候选：

```toml
period_search_min_ms = 25.0
period_search_max_ms = 50.0
```

这对应约 20–40 Hz，覆盖当前约 30 Hz 的头相机。

若范围内候选足够，使用候选中位数：

\[
T=\operatorname{median}(\Delta t_{candidate})
\]

若范围内候选不足，算法使用正间隔的第 35 百分位作为初步周期，再保留其 `0.7–1.3` 倍范围内的样本，最后取中位数。这样可以降低 `2T`、`3T` 大 Gap 对周期估计的影响。

若设备帧率是已知且稳定的，可显式设置 `nominal_period_ms`。例如严格 30 Hz 可设为约 `33.333333` ms；但如果实测稳定周期为 `33.373` ms，优先使用实测值通常更准确。

### 4.2 第二步：建立鲁棒帧序号模型

把消息记录顺序中的帧序号记为：

\[
k=0,1,\ldots,N-1
\]

理想时间模型为：

\[
\hat t_k=a+bk
\]

其中：

- `a` 是时间截距；
- `b` 是拟合周期；
- `k` 是保持不变的消息顺序帧号。

初始时使用估计周期 `T`，通过残差中位数估计截距。初始预测为：

\[
\hat t_k^{(0)}=a^{(0)}+Tk
\]

原始 Header 对预测线的残差：

\[
r_k=t_{h,k}-\hat t_k
\]

当：

\[
|r_k|\le 0.35T
\]

时，该帧先被视为正常锚点。对应默认配置：

```toml
anchor_residual_tolerance_periods = 0.35
minimum_anchor_count = 20
```

然后最多执行 4 轮迭代最小二乘拟合。每轮使用当前锚点估计 `a` 和 `b`，再根据鲁棒残差更新锚点。

鲁棒残差尺度使用 MAD：

\[
MAD=\operatorname{median}(|r_k-\operatorname{median}(r)|)
\]

\[
\sigma_{robust}=1.4826\times MAD
\]

最终锚点残差门限至少为初始 `0.35T`，同时允许：

\[
4.5\sigma_{robust}
\]

这样既不会因正常小抖动丢掉大量锚点，又能排除重复、回退和成倍 Gap 造成的异常点。

### 4.3 第三步：识别异常帧和异常边

满足下列任一条件的帧可能被标记为异常：

1. 相对鲁棒拟合时间的残差超过锚点容差；
2. 相邻 Header 间隔相对标称周期偏差过大；
3. 相邻间隔为 0 或负值；
4. 异常边两端中至少一端对拟合线偏差明显。

步长正常条件为：

\[
|\Delta t_i-T|\le \alpha T
\]

默认：

```toml
normal_step_tolerance_ratio = 0.20
```

即允许标称周期 ±20% 的抖动。

对于一个异常边，算法不会无条件把左右两帧都改掉，而是优先标记对鲁棒模型残差更大的端点。这样可避免一个坏点污染两个本来正常的相邻帧。

### 4.4 第四步：把异常帧合并为连续区间

相邻异常帧合并为 repair run。每个区间独立选择修复方法：

- 短异常段：优先局部插值；
- 长异常段、边界异常段或缺少可靠邻居：使用鲁棒帧序号回归预测。

这种局部策略比全局 `linspace` 更保守：正常 Header 不会仅因为局部坏帧而整体漂移。

### 4.5 第五步：短异常段局部插值

局部插值必须同时满足：

1. 异常段左右都有有效锚点；
2. 连续异常帧数不超过：

   ```toml
   short_run_max_frames = 6
   ```

3. 左右锚点的实际时间跨度与预期跨度足够接近。

跨度一致性要求：

\[
|S_{observed}-S_{expected}|\le 0.30S_{expected}
\]

对应：

```toml
local_anchor_tolerance_ratio = 0.30
```

通过后，在两侧真实有效 Header 之间进行线性插值。它能保留局部实际相位，不强制整段完全贴合全局回归线。

### 4.6 第六步：长异常段鲁棒回归

以下情况使用回归预测：

- 异常段长度超过 6 帧；
- 位于序列开头或末尾，缺少一侧锚点；
- 两侧锚点跨度与标称周期严重不一致；
- 局部插值会引入不可信的大幅伸缩。

修复值为：

\[
t_{clean,k}=\hat a+\hat b k
\]

回归仅使用正常锚点拟合，因此比直接使用异常段的 publish/log time 更稳定。publish/log time 仍保留在报告中，用于验证消息顺序和判断录包阻塞。

### 4.7 第七步：严格单调保护

所有局部修复完成后，算法再次检查：

\[
t_{clean,k}>t_{clean,k-1}
\]

如果不满足，则启用 monotonic guard。最小允许前进步长为：

\[
T_{min}=\max(1ns,T(1-\alpha))
\]

修正结果至少满足：

\[
t_{clean,k}\ge t_{clean,k-1}+T_{min}
\]

报告中的 `monotonic_guard_count` 应接近 0。若该值较大，说明异常结构超出了常规局部修复假设，需要检查驱动、时钟源或 Episode 边界。

### 4.8 第八步：修正量和风险分级

逐帧修正量：

\[
c_k=t_{clean,k}-t_{header,k}
\]

以周期为单位：

\[
q_k=\frac{|c_k|}{T}
\]

默认风险等级：

```toml
warning_correction_periods = 1.0
high_risk_correction_periods = 2.0
```

即：

- `q < 1`：一般修正；
- `1 <= q < 2`：`warning`；
- `q >= 2`：`high`。

该等级反映“时间戳需要移动多少帧周期”，不是图像内容质量等级。超过 1–2 个周期意味着原帧与其他流的语义对应关系存在较大不确定性，训练前应抽看视频或考虑切分。

### 4.9 写回 MCAP 的方式

清洗器不会重新编码图像。它复制原始 Episode，并在满足安全条件时原位修改目标消息 CDR Header 中的 8 字节：

- `sec`；
- `nanosec`。

当前写回要求 MCAP Chunk 未压缩，并对相关 CRC 条件进行验证。若输入格式不满足安全补丁条件，程序应失败而不是静默重写未知结构。

### 4.10 清洗输出

典型输出：

```text
artifacts/<dataset>/cleaned_mcap/
└── episode_000000/
    ├── *.mcap
    ├── metadata.yaml
    ├── f1_cleaning_manifest.json
    └── f1_timestamp_corrections.csv

artifacts/<dataset>/cleaning/
├── cleaning_report.json
├── cleaning_report.md
└── timestamp_corrections.csv
```

`timestamp_corrections.csv` 主要字段：

| 字段 | 含义 |
| --- | --- |
| `episode` | Episode 名称 |
| `topic` | 修复话题 |
| `source_file` | 原始 MCAP 文件 |
| `topic_frame_index` | 该话题内帧序号 |
| `mcap_record_index` | MCAP 全局记录序号 |
| `sequence` | 可用时的消息序列号 |
| `header_time_ns` | 原始 Header 时间 |
| `corrected_header_time_ns` | 修复后的 Header 时间 |
| `correction_ms` | 有符号修正量 |
| `correction_periods` | 修正绝对值除以标称周期 |
| `repair_method` | 未修改、局部插值、鲁棒回归或单调保护等方法 |
| `risk` | `none`、`warning` 或 `high` |
| `publish_time_ns` | 原始 publish time |
| `log_time_ns` | 原始 log time |
| `log_minus_publish_ms` | 录包延迟参考 |
| `header_minus_publish_ms` | 原始 Header 相对 publish 偏差 |
| `corrected_header_minus_publish_ms` | 修复后 Header 相对 publish 偏差 |

### 4.11 清洗命令

先 dry-run：

```bash
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning \
  --dry-run
```

确认报告后正式写出：

```bash
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning
```

覆盖已有输出：

```bash
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning \
  --overwrite
```

---

## 5. 固定频率重采样算法

### 5.1 为什么清洗之后仍需重采样

清洗的目标是让时间戳可信，而不是让所有流频率相同。清洗后仍可能出现：

- 相机约 30 Hz；
- 状态流是另一频率；
- 动作流约 20–30 Hz；
- 各流起止时间不同；
- 各流相位不同。

Pi0.5/LeRobot 训练通常需要每个训练帧同时具有图像、状态和动作，因此必须建立统一目标时间轴。

### 5.2 输入安全条件

重采样器默认要求每个 Episode 存在：

```text
f1_cleaning_manifest.json
```

若 manifest 声明发生过时间修正，但对应修正 CSV 缺失，程序会失败。此规则用于防止 lineage 丢失。

每个待处理流还必须满足：

- 至少 2 条消息；
- `primary_time_ns` 严格递增；
- 具有公共覆盖区间。

### 5.3 公共时间范围

对第 `j` 个流，其时间范围为：

\[
[t_{j,0},t_{j,last}]
\]

统一时间轴开始于所有流首时间的最大值：

\[
t_{start}=\max_j(t_{j,0})
\]

结束于所有流末时间的最小值：

\[
t_{end}=\min_j(t_{j,last})
\]

这样每个目标时刻都在全部流的有效覆盖范围内，不需要对缺失的头尾区域进行外推。

### 5.4 目标时间轴

目标频率为 `f`，周期：

\[
T_{target}=\operatorname{round}\left(\frac{10^9}{f}\right)ns
\]

目标帧数：

\[
N_{target}=\left\lfloor\frac{t_{end}-t_{start}}{T_{target}}\right\rfloor+1
\]

目标时间：

\[
\tau_k=t_{start}+kT_{target}
\]

默认 `f=20 Hz`，即目标周期约 50 ms。

### 5.5 最近邻选择

对每个流和每个目标时间 `τk`，选择距离最近的源样本：

\[
i^*=\arg\min_i |t_i-\tau_k|
\]

使用二分查找定位目标两侧的样本。如果前后样本距离相等，当前实现选择左侧较早样本，保证结果确定。

有符号残差：

\[
e_k=t_{i^*}-\tau_k
\]

解释：

- `e < 0`：选中的源消息早于目标时刻；
- `e = 0`：精确命中；
- `e > 0`：选中的源消息晚于目标时刻；
- `|e|`：该流在目标时刻上的对齐误差。

### 5.6 原始、清洗和目标的完整映射

映射 JSON 同时保留：

```text
original source time
        │ cleaning correction
        ▼
cleaned source time
        │ nearest-neighbor selection
        ▼
target time
```

因此可分别计算：

清洗修正：

\[
c=t_{clean}-t_{raw}
\]

清洗后重采样残差：

\[
e=t_{clean}-t_{target}
\]

原始时间相对目标的总偏差：

\[
e_{raw}=t_{raw}-t_{target}
\]

三者满足：

\[
e_{raw}=e-c
\]

这使我们能够区分“原始 Header 本身错误”和“固定频率采样不可避免的相位误差”。

### 5.7 源消息复用与遗漏

当源流频率低于目标频率，或局部存在 Gap，同一源消息可能被多个目标帧选中：

- `reused_previous_source = true`：当前目标帧复用了上一目标帧的源消息；
- `reused_count`：总复用次数；
- `selected_unique_count`：至少被选中过一次的不同源消息数。

当源流频率高于目标频率，例如 30 Hz 降到 20 Hz，会有源消息未被选中：

\[
N_{omitted}=N_{source}-N_{selected\_unique}
\]

遗漏是降采样的正常结果，但若遗漏率突然升高，应检查源流 Gap、时间修复或公共区间是否异常。

### 5.8 两种 MCAP 输出模式

#### aligned 模式

每个目标时间、每个流写一条选中消息：

- 派生消息 envelope 的 log/publish time 设置为目标时间；
- 消息 CDR 内 Header 保留选中源消息的清洗后时间；
- 可加入 `/f1/resampling/...` JSON 诊断话题；
- 适合在 Foxglove 中按统一 20 Hz 播放和查看残差。

aligned 模式可能重复写入同一源负载，这是固定目标帧视图的预期行为。

#### unique 模式

只保留至少被选中一次的唯一源消息，并保留原 envelope 时间。它适合减少重复消息，但文件本身不再是严格固定频率视图。

#### mapping-only 模式

只生成 JSON 映射，不写派生 MCAP。适合先审核误差、节省磁盘空间，或由下游程序直接消费映射。

### 5.9 重采样命令

默认 20 Hz、aligned MCAP、包含 Foxglove 诊断：

```bash
uv run python -m data_process.resample_f1_mcap \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/resampled_20hz \
  --fps 20
```

只生成映射：

```bash
uv run python -m data_process.resample_f1_mcap \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/resampled_20hz \
  --fps 20 \
  --mapping-only
```

生成 unique MCAP：

```bash
uv run python -m data_process.resample_f1_mcap \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/resampled_20hz_unique \
  --fps 20 \
  --mcap-mode unique
```

---

## 6. 核心统计指标

### 6.1 流内周期统计

对原始和清洗后时间轴分别统计：

| 指标 | 含义 | 关注点 |
| --- | --- | --- |
| `count` | 样本数或间隔数 | 是否与预期帧数一致 |
| `duration_s` | 首尾时间跨度 | 是否覆盖完整任务 |
| `effective_hz` | `(样本数 - 1) / 首尾持续时长` | 是否接近设备配置 |
| `min_ms` | 最小间隔 | 过小可能为重复或突发写入 |
| `mean_ms` | 平均间隔 | 容易受大 Gap 影响 |
| `median_ms` | 中位间隔 | 标称周期的稳健估计 |
| `p95_ms` | 第 95 百分位 | 一般尾部抖动 |
| `p99_ms` | 第 99 百分位 | 少量严重抖动 |
| `max_ms` | 最大间隔 | 最严重 Gap |
| `std_ms` | 间隔标准差 | 周期稳定程度 |
| `negative_count` | 负间隔数量 | 时间回退 |
| `duplicate_count` | 近零间隔数量 | 重复时间戳 |
| `nonpositive_count` | 非递增间隔数量 | 无法直接重采样的风险 |

单独看均值可能掩盖问题。例如大量 0 ms 与 66 ms 交替时，均值仍可能接近 33 ms，但时间戳显然异常。因此至少要联合查看：

```text
median + p95 + p99 + max + duplicate_count + negative_count
```

### 6.2 清洗质量指标

| 指标 | 含义 | 推荐解释 |
| --- | --- | --- |
| `nominal_period_ms` | 从原始 Header 估计的周期 | 应与设备帧率相符 |
| `fitted_period_ms` | 鲁棒帧序号模型拟合周期 | 与 nominal 差距过大时检查时钟漂移 |
| `estimated_hz` | 鲁棒拟合周期对应频率 | 用于设备配置核对 |
| `anchor_count` | 被视为正常锚点的帧数 | 越多越可靠 |
| `anchor_ratio` | 锚点占总帧比例 | 低比例说明原始 Header 普遍异常 |
| `invalid_frame_count` | 算法判定异常的帧数 | 反映异常规模 |
| `changed_frame_count` | 实际被修改的帧数 | 应与风险表共同分析 |
| `method_counts` | 各修复方法数量 | 大量回归修复比局部插值风险更高 |
| `max_abs_correction_ms` | 最大绝对修正量 | 定位最严重帧 |
| `p95_abs_correction_ms` | 95% 帧的修正上界 | 衡量整体修复强度 |
| `warning_frame_count` | 修正量位于 1T–2T 的帧数 | 建议抽检 |
| `high_risk_frame_count` | 超过 2 周期修正的帧数 | 建议重点检查或切分 |
| `monotonic_guard_count` | 最终单调保护触发次数 | 较多时不应直接自动放行 |

### 6.3 重采样残差统计

每个流都统计有符号残差 `e` 和绝对残差 `|e|` 的分布：

| 指标 | 含义 |
| --- | --- |
| `signed.mean/median` | 源流相对目标轴是否存在系统性提前或滞后 |
| `signed.min/max` | 最早和最晚的选中偏差 |
| `absolute.mean` | 平均对齐误差 |
| `absolute.p95` | 95% 目标帧以内的误差上界 |
| `absolute.p99` | 尾部对齐误差 |
| `absolute.max` | 最坏对齐误差 |
| `past_source_count` | 选中时间早于目标的次数 |
| `exact_source_count` | 精确命中次数 |
| `future_source_count` | 选中时间晚于目标的次数 |
| `threshold_exceedance` | 超过指定毫秒门限的数量和比例 |

默认分析的绝对残差门限为：

```text
10 ms、20 ms、33.333 ms、40 ms、60 ms
```

其用途是生成分层统计，不代表所有流共享同一个验收标准。当前转换建议门限为：

| 流类型 | 建议最大残差 |
| --- | ---: |
| 图像 | 40 ms |
| 状态 | 20 ms |
| 动作 | 60 ms |

状态通常变化快且直接参与策略输入，因此门限更严格；动作命令可能发布频率较低，因此默认稍宽。

### 6.4 流间 Pairwise Skew

同一目标帧 `k` 上，流 A 和流 B 实际选中的源时间分别为 `tA,k`、`tB,k`。定义：

\[
s_{A,B,k}=t_{A,k}-t_{B,k}
\]

解释：

- `s > 0`：A 的源样本比 B 晚；
- `s < 0`：A 的源样本比 B 早；
- `|s|`：两路实际观测时刻的不同步程度。

Pairwise skew 与单流 residual 的关系为：

\[
s_{A,B,k}=e_{A,k}-e_{B,k}
\]

因此，即使两路各自都满足目标残差门限，它们之间仍可能相差接近两个门限之和。训练多视角策略时，必须同时检查单流 residual 和相机间 pairwise skew。

### 6.5 复用率和遗漏率

复用率可定义为：

\[
R_{reuse}=\frac{N_{reused}}{N_{target}}
\]

唯一选择率：

\[
R_{unique}=\frac{N_{selected\_unique}}{N_{source}}
\]

遗漏率：

\[
R_{omit}=1-R_{unique}
\]

解释：

- 30 Hz → 20 Hz 时存在一定遗漏率是正常现象；
- 低频动作 → 20 Hz 时存在一定复用率也可能正常；
- 某个短时间窗口复用率突然升高，通常意味着该流出现 Gap；
- 复用与高 residual 同时出现时，应重点排查。

### 6.6 原始到目标总误差

报告同时保留：

- 清洗后 residual；
- `raw_to_target_residual_ms`；
- `cleaning_correction_ms`。

建议比较两者：

- 若 raw residual 很大、cleaned residual 明显下降，说明清洗确实恢复了合理时序；
- 若两者都很大，说明目标频率、源 Gap 或跨流时钟仍有问题；
- 若清洗 correction 很大但 residual 很小，不能仅凭最终对齐好看就忽略原始时间的不确定性。

---

## 7. 重采样统计命令和输出

运行：

```bash
uv run python -m data_process.analyze_f1_resampling \
  --input-path artifacts/episode_all/resampled_20hz \
  --output-dir artifacts/episode_all/resampling_analysis
```

自定义 Gap 和残差门限：

```bash
uv run python -m data_process.analyze_f1_resampling \
  --input-path artifacts/episode_all/resampled_20hz \
  --output-dir artifacts/episode_all/resampling_analysis \
  --duplicate-epsilon-ms 0.05 \
  --gap-warning-factor 2.2 \
  --gap-fail-factor 5.0 \
  --residual-thresholds-ms 10 20 30 40 60
```

主要输出：

| 文件 | 内容 |
| --- | --- |
| `resampling_statistics.json` | 机器可读的完整统计 |
| `resampling_statistics.md` | 人工审核摘要 |
| `stream_statistics.csv` | 每个 Episode、每个流的周期和残差统计 |
| `pairwise_statistics.csv` | 流之间的偏差统计 |
| `gap_events.csv` | 超过事件门限的 Gap 列表 |
| `residual_timeline.png` | 各流残差随时间变化 |
| `gap_timeline.png` | 流内间隔随时间变化 |
| `residual_histogram.png` | 残差分布 |
| `camera_pairwise_skew.png` | 相机之间的实际选中时刻差 |

`resampling_mapping.json` 是最权威的逐帧结果；CSV、Markdown 和 PNG 都是从它汇总得到的派生产物。

---

## 8. Foxglove 可视化

### 8.1 诊断话题

aligned MCAP 默认写入每个流的诊断 JSON 话题：

```text
/f1/resampling/<topic_slug>
```

其中可查看：

- `target_index`；
- `target_time_ns`；
- `source_index`；
- `source_time_ns`；
- `original_source_time_ns`；
- `residual_ms`；
- `abs_residual_ms`；
- `raw_to_target_residual_ms`；
- `cleaning_correction_ms`；
- `reused_previous_source`；
- `repair_method`；
- `risk`。

还会生成跨流诊断：

```text
/f1/resampling/cross_stream
```

用于查看各流在同一目标帧选中的源时间，以及成对 skew。

### 8.2 推荐面板

建议在 Foxglove 中建立：

1. 三路 Image 面板，确认同一目标帧的画面语义；
2. Plot 面板显示每路 `residual_ms`；
3. Plot 面板显示 `abs_residual_ms`；
4. Plot 面板显示 `cleaning_correction_ms`；
5. State/Raw Message 面板显示 `source_index`、`reused_previous_source` 和 `risk`；
6. Plot 面板显示三路相机的 pairwise skew；
7. JointState/动作曲线和图像并排，定位同步误差是否影响任务阶段。

### 8.3 residual 锯齿为什么通常是正常的

假设源相机周期：

\[
T_s\approx33.373ms
\]

目标 20 Hz 周期：

\[
T_t=50ms
\]

由于两个周期不是整数倍，目标时间会不断穿过相邻源帧的中点。最近邻选择的源帧索引有时增加 1，有时增加 2：

- 源索引增加 1 时，残差变化约为 `Ts - Tt ≈ -16.627 ms`；
- 源索引增加 2 时，残差变化约为 `2Ts - Tt ≈ +16.745 ms`。

因此 residual 会在大约 `±Ts/2` 范围内线性漂移并周期性回绕，形成锯齿。这是两个规则时钟相位拍频与最近邻量化的结果，不等于丢帧。

判断锯齿是否正常，应联合检查：

- `abs_residual_ms` 是否大致限制在半个源周期内；
- `source_index` 是否按合理的 1/2 步长前进；
- 是否出现长时间 `reused_previous_source=true`；
- 是否同时出现源流 Gap；
- 回绕点附近是否有高风险 cleaning correction；
- pairwise skew 是否同步出现异常尖峰。

异常信号包括：

- residual 突然超出正常包络；
- 锯齿斜率或周期突然变化；
- 出现长平台，表示持续复用同一源帧；
- 三路相机中只有一路发生相位突变；
- residual 正常但 raw residual 很大，说明修复掩盖了原始异常，仍需审核。

### 8.4 不要为了消除锯齿随意改频率

将目标频率改为与相机完全相同，只能减少该相机的量化锯齿，不能自动解决：

- 状态和动作频率不同；
- 三路相机相位不同；
- 原始 Gap；
- Header 错误；
- Pi0.5 训练频率和部署控制周期约束。

对于当前约 30 Hz 图像和约 20–30 Hz 状态/动作数据，20 Hz 是合理基线：

- 比图像源频率低，不需要合成不存在的新图像；
- 50 ms 的策略周期通常能保留开箱、抓取和上下料的主要运动信息；
- 数据量和训练吞吐更可控；
- 可与后续部署控制频率保持一致。

是否改频率应基于任务动态，而不是基于 residual 图是否“好看”。建议用 10/15/20/25 Hz 做对比实验，比较：

- 动作变化在目标周期内是否被过度平滑；
- 状态/动作复用率；
- 各流 P95/P99 residual；
- 相机 pairwise skew；
- 任务关键事件是否被跳过；
- 训练和真机推理周期是否一致。

---

## 9. 离线训练与在线部署的差别

当前最近邻重采样是离线处理。它可能为目标时间 `τ` 选择稍晚于目标的源样本，即 `residual > 0`。离线构建训练帧时这是常见做法，但实时部署无法使用未来消息。

在线部署应根据模态选择因果策略：

| 模态 | 离线可选方法 | 在线建议 |
| --- | --- | --- |
| 图像 | 最近邻 | 最近一帧已到达图像，不使用未来帧 |
| 关节状态 | 最近邻或插值 | 用历史两帧插值/外推需谨慎，优先最近已到达状态 |
| 动作标签 | 最近邻、零阶保持或任务定义的动作窗口 | 明确动作是命令时刻还是执行时刻 |
| 离散事件 | 最近邻可能不合适 | 保持事件时间或按窗口聚合 |

如果训练使用非因果未来样本，而部署只使用历史样本，可能引入 train–deployment skew。建议额外统计 `future_source_count`，并在需要时增加 previous-only 映射模式。

---

## 10. 参数来源和生效范围

当前各入口的参数来源并不完全相同，调参时必须确认修改的是实际生效位置：

| 入口 | 参数来源 | 说明 |
| --- | --- | --- |
| `analyze_f1_data_quality.py` | 该脚本 `Args` 的 CLI 默认值 | 综合原始筛查；当前不读取 `default_config.toml` |
| `clean_f1_mcap.py` | `default_config.toml` 加可选 `--config` 深度覆盖 | 正式头相机时间戳修复 |
| `resample_f1_mcap.py` | CLI 参数 | `--fps`、话题、MCAP 模式等 |
| `analyze_f1_resampling.py` | CLI 参数 | 重复容差、Gap 倍数和残差统计门限 |
| `convert_f1_mcap_to_lerobot.py` | 该脚本 CLI 参数 | 最终转换的采样和最大误差门限 |

因此，仅修改 `default_config.toml` 不会自动改变所有旧入口。若要统一全管线配置，后续可把综合检测、重采样和转换入口都迁移到同一个配置对象；迁移前应在报告中保存每次实际使用的参数。

---

## 11. 参数配置与调整建议

默认参数位于：

```text
data_process/default_config.toml
```

可创建局部覆盖文件，例如：

```toml
[cleaning.head_timestamp]
nominal_period_ms = 33.373
normal_step_tolerance_ratio = 0.15
short_run_max_frames = 4
warning_correction_periods = 1.0
high_risk_correction_periods = 2.0
```

然后运行：

```bash
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning \
  --config my_timestamp_config.toml
```

调整原则：

### 11.1 `normal_step_tolerance_ratio`

- 太小：正常系统调度抖动会被误判；
- 太大：66/100 ms 等异常步长可能不够敏感；
- 当前 ±20% 适合先做宽松筛查；
- 应用正常数据的 P99 周期偏差来校准，而不是凭单条 Episode 调参。

### 11.2 `anchor_residual_tolerance_periods`

- 太小：锚点不足，鲁棒拟合不稳定；
- 太大：错误 Header 可能进入锚点集；
- 当前 0.35T 对约 30 Hz 相机相当于约 11.7 ms。

### 11.3 `short_run_max_frames`

- 较大：更多异常使用局部插值，但跨度误差可能被平均；
- 较小：更多异常使用全局鲁棒回归，局部真实相位保留更少；
- 当前 6 帧对 30 Hz 约为 200 ms。

### 11.4 修正风险周期数

- 1T 表示帧可能已经跨到相邻语义时刻；
- 2T 表示对应关系高度不确定；
- 快速抓取或接触阶段可采用更严格门限；
- 缓慢准备阶段可适度放宽，但仍要保留风险标记。

### 11.5 重采样频率

选择目标频率时应满足：

1. 不高于关键视觉流可稳定提供的有效频率，除非接受大量复用；
2. 足以覆盖任务中最快的有意义动作变化；
3. 与模型动作 chunk、推理延迟和真机控制周期兼容；
4. 多数流的 P95 residual 和复用率可接受；
5. 训练、离线评估和部署使用相同时间语义。

---

## 12. 建议的数据准入规则

以下是工程建议，不是当前程序自动强制的统一验收标准。应结合机器人硬件、任务速度和失败成本校准。

### 12.1 Episode 级拒绝或切分

出现以下情况之一时，建议拒绝整条数据或在异常区间切分：

- 清洗后仍存在负间隔或重复时间；
- 公共时间范围为空或过短；
- 大量帧需要超过 2T 的修正；
- `monotonic_guard_count` 明显大于 0；
- 关键相机存在连续大 Gap；
- 关键抓取/接触阶段 pairwise skew 明显超标；
- 状态或动作流长时间复用同一源样本；
- 原始时间与 publish/log time 的关系无法解释。

### 12.2 Episode 级警告

以下情况可保留但需要人工抽检：

- 少量 1–2T 修正；
- 单个孤立 Gap，但不在关键任务阶段；
- 相机 residual P95 正常但 max 有少量尖峰；
- 某流开始或结束晚于其他流，且公共区间已正确裁剪；
- 30 Hz → 20 Hz 产生规律的 residual 锯齿，但绝对值受控。

### 12.3 数据集级检查

除了逐 Episode，还应比较整个数据集：

- 各 Episode 的标称周期分布；
- 修正帧比例分布；
- P95/P99 residual 分布；
- 三路相机 pairwise skew 分布；
- Gap 在机器人运行时长中的发生率；
- 高风险帧是否集中于某台设备、某次启动或某个采集日期。

若同一设备突然出现周期或延迟分布漂移，应优先排查采集系统，而不是继续放宽阈值。

---

## 13. 常见问题排查

### 13.1 0、66、100、133 ms 间隔大量出现

对于约 33.3 ms 周期相机：

- `0 ms` 常表示重复 Header；
- `66 ms` 约为 2T；
- `100 ms` 约为 3T；
- `133 ms` 约为 4T。

如果 MCAP 记录顺序、publish time 和 log time 仍规则，而 Header 呈这些模式，优先怀疑 Header 更新时间异常。若三种时间都出现大 Gap，则更可能是真实丢帧或录包阻塞。

### 13.2 清洗后周期很规则，是否代表数据完全可信

不代表。清洗只恢复时间轴的可用性，不会恢复丢失的图像，也不会证明帧内容和 Header 的真实采集时刻完全一致。必须查看：

- 修正量和方法；
- 高风险帧；
- 图像内容连续性；
- publish/log 辅助时间；
- 重采样后的跨流语义一致性。

### 13.3 residual 最大值为什么接近 16–17 ms

规则 30 Hz 源流用最近邻降采样到 20 Hz 时，理论最近邻误差通常限制在半个源周期附近：

\[
\frac{33.3}{2}\approx16.7ms
\]

因此该范围通常是正常量化误差。超过半个正常源周期时，应检查 Gap、复用、非规则源周期或边界效应。

### 13.4 为什么 residual 有正有负

最近邻允许选择目标之前或之后的源样本。符号表示方向，不表示错误等级。质量门限通常看绝对值，但 signed mean 能揭示系统性相位偏移。

### 13.5 为什么目标是严格 20 Hz，但图像 Header 仍不是 20 Hz

aligned MCAP 的 envelope log/publish time 是目标 20 Hz；负载中的 Header 保留选中源消息的清洗后采集时间。这种设计故意保留来源真实性。两者之差就是 residual。

### 13.6 为什么同一图像会重复出现

若相邻目标时刻选择了同一个最近源样本，aligned MCAP 会重复写入该负载，并设置 `reused_previous_source=true`。这是固定频率视图的正常行为；映射 JSON 会保留这种复用关系。

### 13.7 修改参数后如何比较

不要覆盖上一轮结果。为每组参数使用独立目录，例如：

```text
artifacts/episode_all/cleaning_config_a/
artifacts/episode_all/cleaning_config_b/
artifacts/episode_all/resampled_15hz/
artifacts/episode_all/resampled_20hz/
```

比较同一批 Episode 的：

- changed/high-risk frame count；
- correction P95/max；
- residual P95/P99/max；
- pairwise skew P95/P99；
- reuse/omit ratio；
- 关键任务时间点的可视化结果。

---

## 14. 推荐的一键执行顺序

```bash
cd /home/test/f1_robot_demo

# 1. 原始质量检测
uv run python -m data_process.analyze_f1_data_quality \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/raw_quality

# 2. 先计算清洗方案，不写 MCAP
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning_dry_run \
  --dry-run

# 3. 审核后正式清洗
uv run python -m data_process.clean_f1_mcap \
  --raw-dir test_data/episode_all \
  --output-dir artifacts/episode_all/cleaned_mcap \
  --report-dir artifacts/episode_all/cleaning

# 4. 清洗后复检
uv run python -m data_process.analyze_f1_data_quality \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/cleaned_quality

# 5. 建立 20 Hz 映射和 Foxglove MCAP
uv run python -m data_process.resample_f1_mcap \
  --raw-dir artifacts/episode_all/cleaned_mcap \
  --output-dir artifacts/episode_all/resampled_20hz \
  --fps 20

# 6. 生成重采样统计和图表
uv run python -m data_process.analyze_f1_resampling \
  --input-path artifacts/episode_all/resampled_20hz \
  --output-dir artifacts/episode_all/resampling_analysis
```

最终审核建议至少同时打开：

1. 原始 `quality_report.md`；
2. `cleaning_report.md`；
3. `timestamp_corrections.csv`；
4. 清洗后 `quality_report.md`；
5. `resampling_statistics.md`；
6. `stream_statistics.csv`；
7. `pairwise_statistics.csv`；
8. Foxglove 中的 aligned MCAP 和诊断话题。

---

## 15. 当前限制与后续扩展建议

当前实现已经提供完整可追溯链路，但仍有以下边界：

1. 正式 Header 清洗目前主要面向头相机话题；若其他流也出现类似故障，应把修复器扩展为可配置多话题，而不是直接复制代码。
2. 最近邻是通用基线，不一定是所有模态的最佳方法。关节状态可考虑限速约束下的线性插值，动作可考虑零阶保持，但必须保留原始 lineage。
3. 当前离线最近邻允许未来样本。若用于部署一致性评估，应增加 previous-only 因果映射并比较性能。
4. 固定阈值应使用大量正常数据标定，建议按设备、固件版本和话题维护基线分布。
5. 时间同步质量不能只靠时间数字判断。关键任务阶段仍应结合三路画面、关节曲线和动作语义抽检。
6. 若相机支持硬件触发或统一 PTP/IEEE 1588 时钟，应从采集端解决同步问题；离线清洗只能修复可推断的时间标记，不能创造真实同步。
7. 若检测到真实帧丢失，修复时间戳不会补回内容。训练前应根据任务阶段决定保留、切分或丢弃。

扩展新算子时建议遵守：

- 输入保留 `header/publish/log/record_index/topic_index`；
- 输出同时给出逐帧结果和汇总统计；
- 每次修复记录原值、新值、方法、原因和风险；
- 不覆盖原始数据；
- 所有派生统计都可回溯到 mapping 或 correction 文件；
- 阈值集中配置，并在文档中说明单位、默认值和物理含义。
