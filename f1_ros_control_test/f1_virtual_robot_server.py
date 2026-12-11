#!/usr/bin/env python3
"""TCP virtual F1 driver endpoint for the offline F1Robot contract test.

Run this script in terminal A, then run ``f1_robot_offline_ros_test.py`` in
terminal B.  Every received command and transmitted feedback message is shown
as formatted JSON with topic, ROS type, timestamp, names, and numeric values.
"""

from __future__ import annotations

import argparse
import math
import socket
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from f1_robot import BODY_JOINTS, HEAD_JOINTS, LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS
from f1_virtual_ros_transport import (
    COMPRESSED_IMAGE_TYPE,
    GRIPPER_COMMAND_TYPE,
    JOINT_STATE_TYPE,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    JsonLineConnection,
    LiveLogger,
    compressed_image_data,
    joint_state_data,
    message_packet,
    validate_protocol_packet,
)


@dataclass
class DriverResult:
    accepted: bool
    errors: list[str]
    feedback_topic: str | None = None


class VirtualF1DriverServer:
    def __init__(
        self,
        *,
        host: str,
        port: int,
        publish_interval_s: float,
        verbose: bool,
    ) -> None:
        self.host = host
        self.port = port
        self.publish_interval_s = publish_interval_s
        self.logger = LiveLogger("VIRTUAL-DRIVER", verbose=verbose)
        self.sequence = 0
        self.stamp_ns = 1_800_000_000_000_000_000
        self.left_arm_names = LEFT_ARM_JOINTS
        self.right_arm_names = RIGHT_ARM_JOINTS
        self.arm_names = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
        self.head_body_names = HEAD_JOINTS + BODY_JOINTS
        self.positions_deg = dict(
            zip(
                self.arm_names + self.head_body_names,
                [
                    10.0,
                    -20.0,
                    20.0,
                    -30.0,
                    0.0,
                    0.0,
                    0.0,
                    -10.0,
                    -20.0,
                    -20.0,
                    -30.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -5.0,
                    -10.0,
                    -5.0,
                ],
                strict=True,
            )
        )
        self.gripper_pct = {"left": 20.0, "right": 80.0}
        self.protocol_errors: list[str] = []

    def _next_id(self, prefix: str) -> str:
        self.sequence += 1
        return f"driver-{prefix}-{self.sequence:04d}"

    def _next_stamp(self) -> tuple[int, int]:
        self.stamp_ns += 1_000_000
        return self.stamp_ns // 1_000_000_000, self.stamp_ns % 1_000_000_000

    def _send_message(
        self,
        connection: JsonLineConnection,
        topic: str,
        message_type: str,
        data: Mapping[str, Any],
    ) -> str:
        message_id = self._next_id("msg")
        connection.send(
            message_packet(
                topic=topic,
                message_type=message_type,
                data=data,
                message_id=message_id,
                source="virtual_f1_driver",
            )
        )
        if self.publish_interval_s > 0:
            time.sleep(self.publish_interval_s)
        return message_id

    def _joint_feedback(
        self, connection: JsonLineConnection, names: Sequence[str]
    ) -> None:
        sec, nanosec = self._next_stamp()
        self._send_message(
            connection,
            "/hal/joint_states",
            JOINT_STATE_TYPE,
            joint_state_data(
                names=tuple(names),
                positions=[self.positions_deg[name] for name in names],
                sec=sec,
                nanosec=nanosec,
                frame_id="base_link",
                velocity=[0.0] * len(names),
                effort=[0.0] * len(names),
            ),
        )

    def _gripper_feedback(
        self, connection: JsonLineConnection, side: str
    ) -> None:
        sec, nanosec = self._next_stamp()
        self._send_message(
            connection,
            f"/motion_ctl/gripper/{side}/state",
            JOINT_STATE_TYPE,
            joint_state_data(
                names=[f"{side}_gripper_position"],
                positions=[self.gripper_pct[side]],
                sec=sec,
                nanosec=nanosec,
                frame_id=f"{side}_gripper_state",
            ),
        )

    def publish_initial_observation(self, connection: JsonLineConnection) -> None:
        self.logger.event("PHASE", "发布初始双臂、头/躯干、双夹爪及三路相机状态")
        self._joint_feedback(connection, self.arm_names)
        self._joint_feedback(connection, self.head_body_names)
        self._gripper_feedback(connection, "left")
        self._gripper_feedback(connection, "right")
        camera_topics = {
            "head": "/camera/head/color/image_raw/compressed",
            "hand_left": "/camera/left_wrist/color/image_raw/compressed",
            "hand_right": "/camera/right_wrist/color/image_raw/compressed",
        }
        for name, topic in camera_topics.items():
            sec, nanosec = self._next_stamp()
            self._send_message(
                connection,
                topic,
                COMPRESSED_IMAGE_TYPE,
                compressed_image_data(
                    data=f"FAKE_JPEG:{name}".encode("ascii"),
                    sec=sec,
                    nanosec=nanosec,
                    frame_id=f"{name}_color_optical_frame",
                ),
            )

    @staticmethod
    def _endpoint_pairs(endpoints: Any) -> set[tuple[str, str]]:
        if not isinstance(endpoints, list):
            return set()
        return {
            (str(item.get("topic")), str(item.get("message_type")))
            for item in endpoints
            if isinstance(item, dict)
        }

    def _handshake(self, connection: JsonLineConnection) -> dict[str, Any]:
        hello = connection.receive()
        if hello is None:
            raise ConnectionError("client disconnected before hello")
        validate_protocol_packet(hello)
        if hello.get("kind") != "hello" or hello.get("role") != "f1_robot_test_client":
            raise ValueError("first packet must be a test-client hello")
        publishers = self._endpoint_pairs(hello.get("publishers"))
        subscriptions = self._endpoint_pairs(hello.get("subscriptions"))
        expected_publishers = {
            ("/motion_ctl/joint_ctl", JOINT_STATE_TYPE),
            ("/motion_ctl/gripper/left", GRIPPER_COMMAND_TYPE),
            ("/motion_ctl/gripper/right", GRIPPER_COMMAND_TYPE),
        }
        expected_subscriptions = {
            ("/hal/joint_states", JOINT_STATE_TYPE),
            ("/motion_ctl/gripper/left/state", JOINT_STATE_TYPE),
            ("/motion_ctl/gripper/right/state", JOINT_STATE_TYPE),
            ("/camera/head/color/image_raw/compressed", COMPRESSED_IMAGE_TYPE),
            ("/camera/left_wrist/color/image_raw/compressed", COMPRESSED_IMAGE_TYPE),
            ("/camera/right_wrist/color/image_raw/compressed", COMPRESSED_IMAGE_TYPE),
        }
        missing_publishers = sorted(expected_publishers - publishers)
        missing_subscriptions = sorted(expected_subscriptions - subscriptions)
        ack = {
            "kind": "hello_ack",
            "protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION,
            "role": "virtual_f1_driver",
            "connection_ok": not missing_publishers and not missing_subscriptions,
            "peer": f"{self.host}:{self.port}",
            "expected_publishers": [
                {"topic": topic, "message_type": message_type}
                for topic, message_type in sorted(expected_publishers)
            ],
            "expected_subscriptions": [
                {"topic": topic, "message_type": message_type}
                for topic, message_type in sorted(expected_subscriptions)
            ],
            "missing_publishers": [list(value) for value in missing_publishers],
            "missing_subscriptions": [list(value) for value in missing_subscriptions],
        }
        connection.send(ack)
        if not ack["connection_ok"]:
            raise RuntimeError(f"endpoint contract mismatch: {ack}")
        self.logger.event("CONNECTED", "SDK topic/type 握手检查通过")
        return ack

    def _validate_joint_command(self, data: Mapping[str, Any]) -> DriverResult:
        errors: list[str] = []
        header = data.get("header", {})
        stamp = header.get("stamp", {}) if isinstance(header, dict) else {}
        names = data.get("name", [])
        positions = data.get("position", [])
        velocity = data.get("velocity", [])
        effort = data.get("effort", [])
        if header.get("frame_id") != "base_link":
            errors.append(f"frame_id={header.get('frame_id')!r}, expected 'base_link'")
        if int(stamp.get("sec", 0)) == 0 and int(stamp.get("nanosec", 0)) == 0:
            errors.append("command timestamp is zero")
        if not isinstance(names, list) or not isinstance(positions, list):
            errors.append("name and position must be arrays")
            return DriverResult(False, errors)
        if len(names) != len(positions):
            errors.append(f"name count {len(names)} != position count {len(positions)}")
        if velocity != [] or effort != []:
            errors.append("velocity and effort must be empty arrays")
        unknown = [name for name in names if name not in self.positions_deg]
        if unknown:
            errors.append(f"unknown joints: {unknown}")
        left_count = sum(name in self.left_arm_names for name in names)
        right_count = sum(name in self.right_arm_names for name in names)
        if left_count not in (0, 7):
            errors.append(f"left arm contains {left_count} joints, expected 0 or 7")
        if right_count not in (0, 7):
            errors.append(f"right arm contains {right_count} joints, expected 0 or 7")
        if any(not math.isfinite(float(value)) for value in positions):
            errors.append("positions contain NaN or infinity")
        return DriverResult(not errors, errors, "/hal/joint_states")

    @staticmethod
    def _validate_gripper_command(data: Mapping[str, Any], side: str) -> DriverResult:
        errors: list[str] = []
        try:
            position = float(data["position"])
            effort = float(data["max_effort"])
        except (KeyError, TypeError, ValueError):
            return DriverResult(False, ["position/max_effort missing or not numeric"])
        if not math.isfinite(position) or not 0.0 <= position <= 100.0:
            errors.append(f"position {position} outside [0, 100]")
        if not math.isfinite(effort) or effort < 0.0:
            errors.append(f"max_effort {effort} must be finite and >= 0")
        return DriverResult(
            not errors, errors, f"/motion_ctl/gripper/{side}/state"
        )

    def _handle_command(
        self, connection: JsonLineConnection, packet: Mapping[str, Any]
    ) -> None:
        validate_protocol_packet(packet)
        message_id = str(packet.get("message_id"))
        topic = str(packet.get("topic"))
        message_type = str(packet.get("message_type"))
        data = packet.get("data", {})
        if not isinstance(data, dict):
            data = {}
        if topic == "/motion_ctl/joint_ctl" and message_type == JOINT_STATE_TYPE:
            result = self._validate_joint_command(data)
            if result.accepted:
                for name, position in zip(data["name"], data["position"]):
                    self.positions_deg[str(name)] = float(position)
        elif topic in (
            "/motion_ctl/gripper/left",
            "/motion_ctl/gripper/right",
        ) and message_type == GRIPPER_COMMAND_TYPE:
            side = topic.rsplit("/", 1)[-1]
            result = self._validate_gripper_command(data, side)
            if result.accepted:
                self.gripper_pct[side] = float(data["position"])
        else:
            result = DriverResult(
                False, [f"unsupported command topic/type: {topic} {message_type}"]
            )
        if result.errors:
            self.protocol_errors.extend(result.errors)
        connection.send(
            {
                "kind": "command_ack",
                "protocol": PROTOCOL_NAME,
                "protocol_version": PROTOCOL_VERSION,
                "message_id": message_id,
                "topic": topic,
                "message_type": message_type,
                "accepted": result.accepted,
                "errors": result.errors,
                "feedback_topic": result.feedback_topic,
            }
        )
        if not result.accepted:
            return
        if topic == "/motion_ctl/joint_ctl":
            self._joint_feedback(connection, tuple(data["name"]))
        else:
            self._gripper_feedback(connection, topic.rsplit("/", 1)[-1])

    def serve(self) -> int:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((self.host, self.port))
        listener.listen(1)
        self.logger.event("LISTEN", f"等待 SDK 客户端连接 tcp://{self.host}:{self.port}")
        try:
            client_socket, address = listener.accept()
            self.logger.event("ACCEPT", f"客户端已连接：{address[0]}:{address[1]}")
            connection = JsonLineConnection(client_socket, self.logger)
            try:
                self._handshake(connection)
                self.publish_initial_observation(connection)
                while True:
                    packet = connection.receive()
                    if packet is None:
                        self.logger.event("DISCONNECT", "客户端关闭连接")
                        break
                    kind = packet.get("kind")
                    if kind == "message":
                        self._handle_command(connection, packet)
                    elif kind == "phase":
                        connection.send(
                            {
                                "kind": "phase_ack",
                                "protocol": PROTOCOL_NAME,
                                "protocol_version": PROTOCOL_VERSION,
                                "name": packet.get("name"),
                            }
                        )
                    elif kind == "test_complete":
                        connection.send(
                            {
                                "kind": "test_complete_ack",
                                "protocol": PROTOCOL_NAME,
                                "protocol_version": PROTOCOL_VERSION,
                                "status": packet.get("status"),
                                "driver_protocol_errors": self.protocol_errors,
                            }
                        )
                        self.logger.event(
                            "COMPLETE",
                            f"客户端测试结束，status={packet.get('status')}",
                        )
                        break
                    else:
                        raise ValueError(f"unsupported packet kind: {kind!r}")
            finally:
                connection.close()
        finally:
            listener.close()
        return 0 if not self.protocol_errors else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Virtual F1 robot TCP endpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=25001)
    parser.add_argument(
        "--publish-interval",
        type=float,
        default=0.15,
        help="delay between feedback messages so live output is readable",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be in [1, 65535]")
    if args.publish_interval < 0:
        parser.error("--publish-interval must be >= 0")
    server = VirtualF1DriverServer(
        host=args.host,
        port=args.port,
        publish_interval_s=args.publish_interval,
        verbose=not args.quiet,
    )
    try:
        return server.serve()
    except KeyboardInterrupt:
        server.logger.event("STOP", "用户中断")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
