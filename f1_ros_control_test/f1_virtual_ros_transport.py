#!/usr/bin/env python3
"""Shared TCP transport and message helpers for the F1 virtual ROS test.

The wire protocol is newline-delimited JSON.  Each ``message`` packet carries
the ROS topic, canonical ROS message type, and all message fields used by the
F1 interface.  It is intentionally human-readable so both endpoints can print
exactly what was sent and received during an offline test.
"""

from __future__ import annotations

import base64
import json
import socket
import threading
from datetime import datetime
from typing import Any, Mapping


PROTOCOL_NAME = "f1-virtual-ros-jsonl"
PROTOCOL_VERSION = 2

JOINT_STATE_TYPE = "sensor_msgs/msg/JointState"
COMPRESSED_IMAGE_TYPE = "sensor_msgs/msg/CompressedImage"
IMAGE_TYPE = "sensor_msgs/msg/Image"
GRIPPER_COMMAND_TYPE = "control_msgs/msg/GripperCommand"
BOOL_TYPE = "std_msgs/msg/Bool"
INT32_TYPE = "std_msgs/msg/Int32"


_PRINT_LOCK = threading.Lock()


def timestamp_text() -> str:
    return datetime.now().astimezone().strftime("%H:%M:%S.%f")[:-3]


def pretty_packet(packet: Mapping[str, Any]) -> str:
    """Return a readable representation without dumping binary payloads."""

    display = json.loads(json.dumps(packet, ensure_ascii=False))
    data = display.get("data")
    if isinstance(data, dict) and "data_b64" in data:
        encoded = data.pop("data_b64")
        data["data_b64"] = f"<{len(encoded)} base64 chars>"
        try:
            data["decoded_bytes"] = len(base64.b64decode(encoded))
        except Exception:
            data["decoded_bytes"] = "invalid base64"
    return json.dumps(display, ensure_ascii=False, indent=2)


class LiveLogger:
    """Thread-safe live logger used independently by each endpoint."""

    def __init__(self, endpoint: str, *, verbose: bool = True) -> None:
        self.endpoint = endpoint
        self.verbose = verbose

    def event(self, label: str, text: str) -> None:
        if not self.verbose:
            return
        with _PRINT_LOCK:
            print(f"[{timestamp_text()}] [{self.endpoint}] [{label}] {text}", flush=True)

    def packet(self, direction: str, packet: Mapping[str, Any]) -> None:
        if not self.verbose:
            return
        topic = packet.get("topic", "-")
        message_type = packet.get("message_type", packet.get("kind", "-"))
        message_id = packet.get("message_id", "-")
        with _PRINT_LOCK:
            print(
                f"[{timestamp_text()}] [{self.endpoint}] [{direction}] "
                f"id={message_id} topic={topic} type={message_type}",
                flush=True,
            )
            print(pretty_packet(packet), flush=True)


class JsonLineConnection:
    """A synchronized newline-delimited JSON connection."""

    def __init__(self, sock: socket.socket, logger: LiveLogger) -> None:
        self.sock = sock
        self.logger = logger
        self._send_lock = threading.Lock()
        self._reader = sock.makefile("r", encoding="utf-8", newline="\n")
        self.closed = False

    def send(self, packet: Mapping[str, Any], *, log: bool = True) -> None:
        if self.closed:
            raise ConnectionError("connection is closed")
        encoded = (json.dumps(packet, ensure_ascii=False, separators=(",", ":")) + "\n").encode(
            "utf-8"
        )
        with self._send_lock:
            self.sock.sendall(encoded)
        if log:
            self.logger.packet("TX", packet)

    def receive(self, *, log: bool = True) -> dict[str, Any] | None:
        line = self._reader.readline()
        if not line:
            return None
        packet = json.loads(line)
        if not isinstance(packet, dict):
            raise ValueError("wire packet must be a JSON object")
        if log:
            self.logger.packet("RX", packet)
        return packet

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self._reader.close()
        finally:
            self.sock.close()


def header_dict(sec: int, nanosec: int, frame_id: str) -> dict[str, Any]:
    return {
        "stamp": {"sec": int(sec), "nanosec": int(nanosec)},
        "frame_id": str(frame_id),
    }


def joint_state_data(
    *,
    names: list[str] | tuple[str, ...],
    positions: list[float] | tuple[float, ...],
    sec: int,
    nanosec: int,
    frame_id: str = "base_link",
    velocity: list[float] | None = None,
    effort: list[float] | None = None,
) -> dict[str, Any]:
    return {
        "header": header_dict(sec, nanosec, frame_id),
        "name": list(names),
        "position": [float(value) for value in positions],
        "velocity": [] if velocity is None else [float(value) for value in velocity],
        "effort": [] if effort is None else [float(value) for value in effort],
    }


def compressed_image_data(
    *, data: bytes, sec: int, nanosec: int, frame_id: str, image_format: str = "jpeg"
) -> dict[str, Any]:
    return {
        "header": header_dict(sec, nanosec, frame_id),
        "format": image_format,
        "data_b64": base64.b64encode(data).decode("ascii"),
    }


def message_packet(
    *,
    topic: str,
    message_type: str,
    data: Mapping[str, Any],
    message_id: str,
    source: str,
) -> dict[str, Any]:
    return {
        "kind": "message",
        "protocol": PROTOCOL_NAME,
        "protocol_version": PROTOCOL_VERSION,
        "message_id": message_id,
        "source": source,
        "topic": topic,
        "message_type": message_type,
        "data": dict(data),
    }


def ros_type_from_python(message_type: type) -> str:
    key = (message_type.__module__, message_type.__name__)
    mapping = {
        ("sensor_msgs.msg", "JointState"): JOINT_STATE_TYPE,
        ("sensor_msgs.msg", "CompressedImage"): COMPRESSED_IMAGE_TYPE,
        ("sensor_msgs.msg", "Image"): IMAGE_TYPE,
        ("control_msgs.msg", "GripperCommand"): GRIPPER_COMMAND_TYPE,
        ("std_msgs.msg", "Bool"): BOOL_TYPE,
        ("std_msgs.msg", "Int32"): INT32_TYPE,
    }
    try:
        return mapping[key]
    except KeyError as exc:
        raise TypeError(f"unsupported virtual ROS message type: {key}") from exc


def time_to_dict(stamp: Any) -> dict[str, int]:
    return {
        "sec": int(getattr(stamp, "sec", 0)),
        "nanosec": int(getattr(stamp, "nanosec", 0)),
    }


def python_message_to_data(message: Any, ros_type: str) -> dict[str, Any]:
    if ros_type == JOINT_STATE_TYPE:
        return {
            "header": {
                "stamp": time_to_dict(message.header.stamp),
                "frame_id": str(message.header.frame_id),
            },
            "name": list(message.name),
            "position": [float(value) for value in message.position],
            "velocity": [float(value) for value in message.velocity],
            "effort": [float(value) for value in message.effort],
        }
    if ros_type == GRIPPER_COMMAND_TYPE:
        return {
            "position": float(message.position),
            "max_effort": float(message.max_effort),
        }
    if ros_type in (BOOL_TYPE, INT32_TYPE):
        return {"data": message.data}
    raise TypeError(f"serialization not implemented for {ros_type}")


def validate_protocol_packet(packet: Mapping[str, Any]) -> None:
    if packet.get("protocol") != PROTOCOL_NAME:
        raise ValueError(f"unexpected protocol: {packet.get('protocol')!r}")
    if int(packet.get("protocol_version", -1)) != PROTOCOL_VERSION:
        raise ValueError(
            f"protocol version mismatch: {packet.get('protocol_version')} != {PROTOCOL_VERSION}"
        )
