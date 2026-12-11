#!/usr/bin/env python3
"""Generate a Markdown report from an F1 offline-test JSON result.

This command never runs the test and never opens a communication socket.  It
only validates and renders a previously generated result JSON, keeping test
execution and report presentation independent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


SUPPORTED_SCHEMA = "f1-offline-contract-test-result/v2"


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", "<br>")


def validate_result(result: Mapping[str, Any]) -> None:
    if result.get("schema") != SUPPORTED_SCHEMA:
        raise ValueError(
            f"unsupported result schema: {result.get('schema')!r}; expected {SUPPORTED_SCHEMA!r}"
        )
    for key in ("metadata", "test_plan", "summary", "results", "connection"):
        if key not in result:
            raise ValueError(f"result JSON is missing required field: {key}")
    planned = {item["id"] for item in result["test_plan"]}
    executed = {item["id"] for item in result["results"]}
    if not executed.issubset(planned):
        raise ValueError(f"results contain unknown test IDs: {sorted(executed - planned)}")


def _json_block(value: Any) -> list[str]:
    return ["```json", json.dumps(value, ensure_ascii=False, indent=2), "```"]


def render_markdown(result: Mapping[str, Any], source_path: Path) -> str:
    validate_result(result)
    metadata, summary = result["metadata"], result["summary"]
    by_id = {item["id"]: item for item in result["results"]}
    lines = [
        "# F1Robot 双端虚拟通信测试报告",
        "",
        f"- 总体结果：**{summary['status']}**",
        f"- 计划测试点：{summary['planned']}",
        f"- 已执行：{summary['executed']}",
        f"- 通过：{summary['passed']}",
        f"- 失败/未执行：{summary['failed']}",
        f"- 测试开始：{metadata['started_at']}",
        f"- 结果生成：{metadata['generated_at']}",
        f"- 执行耗时：{metadata['duration_s']} 秒",
        f"- SDK 测试端：`{metadata.get('client_endpoint')}`",
        f"- 虚拟驱动：`{metadata['driver_endpoint']}`",
        f"- 通信协议：`{metadata['protocol']} v{metadata['protocol_version']}`",
        f"- 原始结果：`{source_path}`",
        "",
        "## 一、需要测试的点",
        "",
        "以下清单来自 JSON 的 `test_plan`，在测试开始前定义，与报告渲染逻辑独立。",
        "",
        "| ID | 分类 | 测试点 | 预期 | 执行状态 |",
        "|---|---|---|---|---|",
    ]
    for item in result["test_plan"]:
        executed = by_id.get(item["id"])
        status = "NOT_RUN" if executed is None else executed["status"]
        lines.append(
            f"| {_escape(item['id'])} | {_escape(item['category'])} | "
            f"{_escape(item['name'])} | {_escape(item['expected'])} | {status} |"
        )

    lines.extend(
        [
            "",
            "## 二、测试结果明细",
            "",
            "| ID | 状态 | 测试点 | 预期 | 实际结果 |",
            "|---|---|---|---|---|",
        ]
    )
    for item in result["results"]:
        lines.append(
            f"| {_escape(item['id'])} | {item['status']} | {_escape(item['name'])} | "
            f"{_escape(item['expected'])} | {_escape(item['actual'])} |"
        )
    for check_id in summary.get("unexecuted", []):
        plan = next(item for item in result["test_plan"] if item["id"] == check_id)
        lines.append(
            f"| {_escape(check_id)} | NOT_RUN | {_escape(plan['name'])} | "
            f"{_escape(plan['expected'])} | 测试流程在此项前终止 |"
        )

    connection = result["connection"]
    lines.extend(
        [
            "",
            "## 三、通信连接与端点",
            "",
            f"- TCP 已连接：`{connection['tcp_connected']}`",
            f"- SDK 发送的消息数：`{connection['sent_message_count']}`",
            f"- SDK 接收的消息数：`{connection['received_message_count']}`",
            "",
            "### SDK publishers",
            "",
            "| Topic | 消息类型 |",
            "|---|---|",
        ]
    )
    for endpoint in connection["sdk_publishers"]:
        lines.append(f"| `{endpoint['topic']}` | `{endpoint['message_type']}` |")
    lines.extend(["", "### SDK subscriptions", "", "| Topic | 消息类型 |", "|---|---|"])
    for endpoint in connection["sdk_subscriptions"]:
        lines.append(f"| `{endpoint['topic']}` | `{endpoint['message_type']}` |")

    lines.extend(["", "### 握手结果", ""])
    lines.extend(_json_block(connection.get("handshake")))
    lines.extend(["", "### 驱动端结束确认", ""])
    lines.extend(_json_block(connection.get("completion_ack")))

    lines.extend(["", "## 四、Observation 摘要", ""])
    lines.extend(_json_block(result.get("observations", {})))
    lines.extend(["", "## 五、实际消息样例", ""])
    samples = result.get("message_samples", {})
    for name, sample in samples.items():
        lines.extend([f"### {name}", ""])
        lines.extend(_json_block(sample))
        lines.append("")

    lines.extend(["## 六、异常与测试边界", ""])
    if result.get("exception"):
        lines.extend(["### 未处理异常", "", "```text", str(result["exception"]), "```", ""])
    else:
        lines.extend(["- 测试过程无未处理异常。", ""])
    lines.extend(f"- {item}" for item in result.get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render an F1 offline JSON result as Markdown")
    parser.add_argument("result_json", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    source = args.result_json.resolve()
    result = json.loads(source.read_text(encoding="utf-8"))
    output = args.output.resolve() if args.output else source.with_suffix(".md")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_markdown(result, source), encoding="utf-8")
    print(f"Report status: {result['summary']['status']}")
    print(f"Markdown report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
