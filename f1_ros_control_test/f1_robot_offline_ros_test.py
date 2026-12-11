#!/usr/bin/env python3
"""Live two-endpoint TCP contract test for :mod:`f1_robot`.

Start ``f1_virtual_robot_server.py`` in terminal A, then this script in
terminal B. The real ``F1Robot`` creates its normal ROS-shaped publishers and
subscriptions; a minimal rclpy facade transports their messages over readable
newline-delimited JSON. This runner writes raw JSON only. Generate Markdown
separately with ``f1_robot_offline_report.py``.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import platform
import socket
import sys
import threading
import time
import traceback
import types
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from f1_virtual_ros_transport import (
    BOOL_TYPE,
    COMPRESSED_IMAGE_TYPE,
    GRIPPER_COMMAND_TYPE,
    IMAGE_TYPE,
    INT32_TYPE,
    JOINT_STATE_TYPE,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    JsonLineConnection,
    LiveLogger,
    message_packet,
    python_message_to_data,
    ros_type_from_python,
    validate_protocol_packet,
)


# Minimal ROS message/API classes ------------------------------------------------


class TimeMessage:
    def __init__(self, sec: int = 0, nanosec: int = 0) -> None:
        self.sec, self.nanosec = int(sec), int(nanosec)


class Header:
    def __init__(self) -> None:
        self.stamp, self.frame_id = TimeMessage(), ""


class JointState:
    def __init__(self) -> None:
        self.header = Header()
        self.name: list[str] = []
        self.position: list[float] = []
        self.velocity: list[float] = []
        self.effort: list[float] = []


class CompressedImage:
    def __init__(self) -> None:
        self.header, self.format, self.data = Header(), "", b""


class Image:
    def __init__(self) -> None:
        self.header = Header()
        self.height = self.width = self.is_bigendian = self.step = 0
        self.encoding, self.data = "", b""


class GripperCommand:
    def __init__(self) -> None:
        self.position = self.max_effort = 0.0


class Bool:
    def __init__(self) -> None:
        self.data = False


class Int32:
    def __init__(self) -> None:
        self.data = 0


for _class, _module_name in (
    (JointState, "sensor_msgs.msg"),
    (CompressedImage, "sensor_msgs.msg"),
    (Image, "sensor_msgs.msg"),
    (GripperCommand, "control_msgs.msg"),
    (Bool, "std_msgs.msg"),
    (Int32, "std_msgs.msg"),
):
    _class.__module__ = _module_name


@dataclass(frozen=True)
class Endpoint:
    node: str
    topic: str
    message_type: str


@dataclass
class Subscription:
    node: "FakeNode"
    message_type: type
    topic: str
    callback: Callable[[Any], None]
    active: bool = True


class FakeClockNow:
    def __init__(self, stamp_ns: int) -> None:
        self.stamp_ns = stamp_ns

    def to_msg(self) -> TimeMessage:
        return TimeMessage(self.stamp_ns // 1_000_000_000, self.stamp_ns % 1_000_000_000)


class FakeClock:
    def now(self) -> FakeClockNow:
        return FakeClockNow(time.time_ns())


class QoSProfile:
    def __init__(self, depth: int) -> None:
        self.depth, self.history, self.reliability, self.durability = depth, None, None, None


class HistoryPolicy:
    KEEP_LAST = "KEEP_LAST"


class ReliabilityPolicy:
    BEST_EFFORT, RELIABLE = "BEST_EFFORT", "RELIABLE"


class DurabilityPolicy:
    VOLATILE = "VOLATILE"


class FakeExecutor:
    def __init__(self) -> None:
        self.shutdown_event = threading.Event()

    def add_node(self, node: Any) -> None:
        del node

    def spin(self) -> None:
        self.shutdown_event.wait()

    def shutdown(self, timeout_sec: float | None = None) -> None:
        del timeout_sec
        self.shutdown_event.set()


class RemotePublisher:
    def __init__(self, graph: "RemoteRosGraph", node: "FakeNode", message_type: type, topic: str) -> None:
        self.graph, self.node, self.message_type, self.topic = graph, node, message_type, topic

    def publish(self, message: Any) -> None:
        self.graph.publish(self.node, self.message_type, self.topic, message)


class RemoteRosGraph:
    def __init__(self, connection: JsonLineConnection, logger: LiveLogger) -> None:
        self.connection, self.logger = connection, logger
        self.condition = threading.Condition(threading.RLock())
        self.sequence = 0
        self.publisher_endpoints: list[Endpoint] = []
        self.subscription_endpoints: list[Endpoint] = []
        self.subscriptions: dict[str, list[Subscription]] = defaultdict(list)
        self.sent_messages: list[dict[str, Any]] = []
        self.received_messages: list[dict[str, Any]] = []
        self.command_acks: dict[str, dict[str, Any]] = {}
        self.complete_ack: dict[str, Any] | None = None
        self.receiver_error: str | None = None

    def add_publisher(self, node: "FakeNode", message_type: type, topic: str) -> RemotePublisher:
        self.publisher_endpoints.append(Endpoint(node.name, topic, ros_type_from_python(message_type)))
        return RemotePublisher(self, node, message_type, topic)

    def add_subscription(self, node: "FakeNode", message_type: type, topic: str, callback: Callable[[Any], None]) -> Subscription:
        sub = Subscription(node, message_type, topic, callback)
        self.subscriptions[topic].append(sub)
        self.subscription_endpoints.append(Endpoint(node.name, topic, ros_type_from_python(message_type)))
        return sub

    def remove_node(self, node: "FakeNode") -> None:
        for subscriptions in self.subscriptions.values():
            for subscription in subscriptions:
                if subscription.node is node:
                    subscription.active = False

    def publish(self, node: "FakeNode", message_type: type, topic: str, message: Any) -> None:
        if not isinstance(message, message_type):
            raise TypeError(f"{topic} expected {message_type.__name__}, got {type(message).__name__}")
        with self.condition:
            self.sequence += 1
            message_id = f"sdk-msg-{self.sequence:04d}"
        ros_type = ros_type_from_python(message_type)
        packet = message_packet(
            topic=topic,
            message_type=ros_type,
            data=python_message_to_data(message, ros_type),
            message_id=message_id,
            source=node.name,
        )
        with self.condition:
            self.sent_messages.append(packet)
            self.condition.notify_all()
        self.connection.send(packet)

    def start_receiver(self) -> None:
        threading.Thread(target=self._receive_loop, name="f1-wire-rx", daemon=True).start()

    def _receive_loop(self) -> None:
        try:
            while True:
                packet = self.connection.receive()
                if packet is None:
                    return
                validate_protocol_packet(packet)
                kind = packet.get("kind")
                if kind == "message":
                    self._dispatch(packet)
                elif kind == "command_ack":
                    with self.condition:
                        self.command_acks[str(packet.get("message_id"))] = packet
                        self.condition.notify_all()
                elif kind == "test_complete_ack":
                    with self.condition:
                        self.complete_ack = packet
                        self.condition.notify_all()
                elif kind == "phase_ack":
                    continue
                else:
                    raise ValueError(f"unsupported server packet kind: {kind!r}")
        except Exception:
            self.receiver_error = traceback.format_exc()
            self.logger.event("RECEIVER-ERROR", self.receiver_error)
            with self.condition:
                self.condition.notify_all()

    def _dispatch(self, packet: Mapping[str, Any]) -> None:
        topic, ros_type = str(packet["topic"]), str(packet["message_type"])
        message = wire_data_to_message(ros_type, packet["data"])
        with self.condition:
            self.received_messages.append(dict(packet))
            subscriptions = list(self.subscriptions.get(topic, ()))
            self.condition.notify_all()
        for subscription in subscriptions:
            if subscription.active:
                if not isinstance(message, subscription.message_type):
                    raise TypeError(f"subscription mismatch on {topic}")
                subscription.callback(message)

    def _wait(self, predicate: Callable[[], Any], timeout_s: float, label: str) -> Any:
        deadline = time.monotonic() + timeout_s
        with self.condition:
            while True:
                value = predicate()
                if value is not None:
                    return value
                if self.receiver_error:
                    raise RuntimeError(self.receiver_error)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"timed out waiting for {label}")
                self.condition.wait(remaining)

    def wait_for_ack(self, message_id: str, timeout_s: float) -> dict[str, Any]:
        return self._wait(lambda: self.command_acks.get(message_id), timeout_s, message_id)

    def send_phase(self, name: str, description: str) -> None:
        self.connection.send({
            "kind": "phase", "protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION, "name": name,
            "description": description,
        })

    def finish(self, status: str, timeout_s: float) -> dict[str, Any]:
        self.connection.send({
            "kind": "test_complete", "protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION, "status": status,
        })
        return self._wait(lambda: self.complete_ack, timeout_s, "test_complete_ack")


class FakeNode:
    def __init__(self, graph: RemoteRosGraph, name: str) -> None:
        self.graph, self.name, self.clock = graph, name, FakeClock()

    def create_publisher(self, message_type: type, topic: str, qos: Any) -> RemotePublisher:
        del qos
        return self.graph.add_publisher(self, message_type, topic)

    def create_subscription(self, message_type: type, topic: str, callback: Callable[[Any], None], qos: Any) -> Subscription:
        del qos
        return self.graph.add_subscription(self, message_type, topic, callback)

    def create_client(self, service_type: type, service_name: str) -> Any:
        raise NotImplementedError(f"services not emulated: {service_type} {service_name}")

    def get_clock(self) -> FakeClock:
        return self.clock

    def destroy_node(self) -> None:
        self.graph.remove_node(self)


class FakeRosRuntime:
    def __init__(self, graph: RemoteRosGraph) -> None:
        self.graph, self.initialized = graph, False

    def ok(self) -> bool:
        return self.initialized

    def init(self, args: Any = None) -> None:
        del args
        self.initialized = True

    def shutdown(self) -> None:
        self.initialized = False

    def create_node(self, name: str) -> FakeNode:
        return FakeNode(self.graph, name)


def _apply_header(message: Any, data: Mapping[str, Any]) -> None:
    header, stamp = data.get("header", {}), data.get("header", {}).get("stamp", {})
    message.header.stamp = TimeMessage(int(stamp.get("sec", 0)), int(stamp.get("nanosec", 0)))
    message.header.frame_id = str(header.get("frame_id", ""))


def wire_data_to_message(ros_type: str, data: Mapping[str, Any]) -> Any:
    if ros_type == JOINT_STATE_TYPE:
        message = JointState()
        _apply_header(message, data)
        message.name = [str(value) for value in data.get("name", [])]
        message.position = [float(value) for value in data.get("position", [])]
        message.velocity = [float(value) for value in data.get("velocity", [])]
        message.effort = [float(value) for value in data.get("effort", [])]
        return message
    if ros_type == COMPRESSED_IMAGE_TYPE:
        message = CompressedImage()
        _apply_header(message, data)
        message.format = str(data.get("format", ""))
        message.data = base64.b64decode(str(data.get("data_b64", "")))
        return message
    if ros_type == IMAGE_TYPE:
        message = Image()
        _apply_header(message, data)
        message.height, message.width = int(data.get("height", 0)), int(data.get("width", 0))
        message.encoding, message.is_bigendian = str(data.get("encoding", "")), int(data.get("is_bigendian", 0))
        message.step, message.data = int(data.get("step", 0)), base64.b64decode(str(data.get("data_b64", "")))
        return message
    raise TypeError(f"wire deserialization not implemented for {ros_type}")


def _module(name: str) -> types.ModuleType:
    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    return module


def install_fake_ros_modules(runtime: FakeRosRuntime) -> None:
    rclpy = _module("rclpy")
    rclpy.ok, rclpy.init, rclpy.shutdown, rclpy.create_node = runtime.ok, runtime.init, runtime.shutdown, runtime.create_node
    executors = _module("rclpy.executors"); executors.SingleThreadedExecutor = FakeExecutor
    qos = _module("rclpy.qos")
    qos.QoSProfile, qos.HistoryPolicy, qos.ReliabilityPolicy, qos.DurabilityPolicy = QoSProfile, HistoryPolicy, ReliabilityPolicy, DurabilityPolicy
    sensor_msgs, sensor_msgs_msg = _module("sensor_msgs"), _module("sensor_msgs.msg")
    sensor_msgs_msg.JointState, sensor_msgs_msg.CompressedImage, sensor_msgs_msg.Image = JointState, CompressedImage, Image
    sensor_msgs.msg = sensor_msgs_msg
    control_msgs, control_msgs_msg = _module("control_msgs"), _module("control_msgs.msg")
    control_msgs_msg.GripperCommand = GripperCommand; control_msgs.msg = control_msgs_msg
    std_msgs, std_msgs_msg = _module("std_msgs"), _module("std_msgs.msg")
    std_msgs_msg.Bool, std_msgs_msg.Int32 = Bool, Int32; std_msgs.msg = std_msgs_msg
    sys.modules.update({
        "rclpy": rclpy, "rclpy.executors": executors, "rclpy.qos": qos,
        "sensor_msgs": sensor_msgs, "sensor_msgs.msg": sensor_msgs_msg,
        "control_msgs": control_msgs, "control_msgs.msg": control_msgs_msg,
        "std_msgs": std_msgs, "std_msgs.msg": std_msgs_msg,
    })


# Test plan ------------------------------------------------------------------


TEST_PLAN = [
    ("CONN-001", "通信连接", "TCP 两端连接正常建立", "客户端成功连接虚拟驱动 host:port"),
    ("CONN-002", "通信连接", "协议版本握手成功", f"{PROTOCOL_NAME} v{PROTOCOL_VERSION}"),
    ("CONN-003", "通信连接", "控制 publisher topic/type 注册正确", "手臂及双夹爪 3 项匹配"),
    ("CONN-004", "通信连接", "状态 subscription topic/type 注册正确", "关节、双夹爪及三相机 6 项匹配"),
    ("OBS-001", "Observation", "完整关节维度", "left=7, right=7, head=3, body=5"),
    ("OBS-002", "Observation", "状态时间戳有效", "sec/nanosec 不是同时为 0"),
    ("OBS-003", "Observation", "状态 frame_id 正确", "/hal/joint_states 使用 base_link"),
    ("OBS-004", "Observation", "关节角度度转弧度正常", "10°→0.174532925199 rad"),
    ("OBS-005", "Observation", "夹爪状态归一化正常", "20/80→0.2/0.8"),
    ("OBS-006", "Observation", "三路相机收到完整", "head/hand_left/hand_right"),
    ("OBS-007", "Observation", "相机 Header 和格式有效", "时间戳非零、frame_id 非空、format=jpeg"),
    ("CMD-001", "手臂命令", "双臂 topic/type 正确", "/motion_ctl/joint_ctl JointState"),
    ("CMD-002", "手臂命令", "命令时间戳由 SDK 生成", "Header stamp 非零"),
    ("CMD-003", "手臂命令", "命令 frame_id 正确", "base_link"),
    ("CMD-004", "手臂命令", "双臂名称和顺序正确", "左 7 + 右 7"),
    ("CMD-005", "手臂命令", "弧度转 F1 角度正常", "目标度数与预期一致"),
    ("CMD-006", "手臂命令", "velocity/effort 格式正确", "均为空数组"),
    ("CMD-007", "手臂命令", "虚拟驱动接受双臂命令", "远端 ACK accepted=true"),
    ("CMD-008", "手臂命令", "单臂命令完整 7 轴", "不可只发部分关节"),
    ("SAFE-001", "安全校验", "6 轴不完整命令被拒绝", "本地拒绝且网络零发送"),
    ("GRIP-001", "夹爪命令", "左夹爪格式与归一化转换", "0.35→35, effort=6"),
    ("GRIP-002", "夹爪命令", "右夹爪 close 转换", "1.0→100, effort=10"),
    ("SAFE-002", "安全校验", "超范围夹爪命令被拒绝", "1.01 本地拒绝且网络零发送"),
    ("FEED-001", "反馈闭环", "关节目标由驱动回传", "左右关节反馈匹配最后命令"),
    ("FEED-002", "反馈闭环", "夹爪目标由驱动回传", "反馈为 0.35/1.0"),
    ("CONN-005", "通信连接", "驱动端最终无协议错误", "test_complete_ack errors=[]"),
]


@dataclass
class CheckResult:
    id: str
    category: str
    name: str
    expected: str
    status: str
    actual: str


class Collector:
    def __init__(self) -> None:
        self.plan = {item[0]: item for item in TEST_PLAN}
        self.results: list[CheckResult] = []

    def check(self, check_id: str, condition: bool, actual: str) -> None:
        item = self.plan[check_id]
        result = CheckResult(check_id, item[1], item[2], item[3], "PASS" if condition else "FAIL", actual)
        self.results.append(result)
        print(f"[{result.status}] {result.id} {result.name} | expected={result.expected} | actual={result.actual}", flush=True)

    @property
    def failed(self) -> int:
        return sum(result.status == "FAIL" for result in self.results)


def _close(actual: Sequence[float], expected: Sequence[float], tolerance: float = 1e-9) -> bool:
    return len(actual) == len(expected) and all(math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tolerance) for a, b in zip(actual, expected))


def _find_received(graph: RemoteRosGraph, topic: str) -> list[dict[str, Any]]:
    return [packet for packet in graph.received_messages if packet.get("topic") == topic]


def _endpoints(endpoints: Sequence[Endpoint]) -> list[dict[str, str]]:
    return [asdict(endpoint) for endpoint in endpoints]


def _sample(packet: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if packet is None:
        return None
    sample = json.loads(json.dumps(packet, ensure_ascii=False))
    data = sample.get("data", {})
    if "data_b64" in data:
        data["encoded_length"] = len(data.pop("data_b64"))
    return sample


def run_test(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    start_perf, started_at = time.perf_counter(), datetime.now().astimezone().isoformat()
    logger, collector = LiveLogger("F1-SDK-TEST", verbose=not args.quiet), Collector()
    sock = connection = graph = robot = handshake = completion_ack = None
    local_endpoint: str | None = None
    exception_text: str | None = None
    samples: dict[str, Any] = {}
    observations: dict[str, Any] = {}
    try:
        logger.event(
            "CONNECT",
            f"绑定 tcp://{args.local_host}:{args.local_port}，连接虚拟驱动 tcp://{args.host}:{args.port}",
        )
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.settimeout(args.timeout)
        sock.bind((args.local_host, args.local_port))
        sock.connect((args.host, args.port))
        sock.settimeout(None)
        local_address = sock.getsockname()
        local_endpoint = f"tcp://{local_address[0]}:{local_address[1]}"
        collector.check(
            "CONN-001",
            True,
            f"{local_endpoint} <-> tcp://{args.host}:{args.port}",
        )
        connection = JsonLineConnection(sock, logger)
        graph = RemoteRosGraph(connection, logger)
        install_fake_ros_modules(FakeRosRuntime(graph))
        from f1_robot import LEFT_ARM_JOINTS, RIGHT_ARM_JOINTS, F1Robot, F1RobotConfig, F1SafetyError

        config = F1RobotConfig(decode_images=False, camera_transport="compressed", head_body_transport="ros", state_max_age_s=5.0, image_max_age_s=5.0)
        robot = F1Robot(config)
        connection.send({
            "kind": "hello", "protocol": PROTOCOL_NAME,
            "protocol_version": PROTOCOL_VERSION, "role": "f1_robot_test_client",
            "sdk_file": str((Path(__file__).resolve().parent / "f1_robot.py").resolve()),
            "publishers": _endpoints(graph.publisher_endpoints),
            "subscriptions": _endpoints(graph.subscription_endpoints),
        })
        handshake = connection.receive()
        if handshake is None: raise ConnectionError("driver disconnected during handshake")
        validate_protocol_packet(handshake)
        collector.check("CONN-002", handshake.get("kind") == "hello_ack" and handshake.get("connection_ok") is True, f"kind={handshake.get('kind')}, connection_ok={handshake.get('connection_ok')}")
        collector.check("CONN-003", handshake.get("missing_publishers") == [], f"missing_publishers={handshake.get('missing_publishers')}")
        collector.check("CONN-004", handshake.get("missing_subscriptions") == [], f"missing_subscriptions={handshake.get('missing_subscriptions')}")
        graph.start_receiver()

        graph.send_phase("observation", "等待并验证初始 observation")
        obs = robot.get_observation(timeout_s=args.timeout)
        collector.check("OBS-001", len(obs.states.left_arm) == 7 and len(obs.states.right_arm) == 7 and len(obs.states.head) == 3 and len(obs.states.body) == 5, f"left={len(obs.states.left_arm)}, right={len(obs.states.right_arm)}, head={len(obs.states.head)}, body={len(obs.states.body)}")
        joints = _find_received(graph, "/hal/joint_states")
        samples["initial_joint_state"] = _sample(joints[0] if joints else None)
        headers = [packet["data"]["header"] for packet in joints]
        collector.check("OBS-002", bool(headers) and all(int(h["stamp"]["sec"]) or int(h["stamp"]["nanosec"]) for h in headers), f"stamps={[h['stamp'] for h in headers]}")
        collector.check("OBS-003", bool(headers) and all(h.get("frame_id") == "base_link" for h in headers), f"frame_ids={[h.get('frame_id') for h in headers]}")
        collector.check("OBS-004", math.isclose(obs.states.left_arm[0], math.radians(10), abs_tol=1e-12), f"left_j1={obs.states.left_arm[0]:.12f} rad")
        collector.check("OBS-005", _close(obs.states.gripper_states, [0.2, 0.8]), f"gripper_states={obs.states.gripper_states}")
        camera_payloads = {"head": obs.images.head, "hand_left": obs.images.hand_left, "hand_right": obs.images.hand_right}
        collector.check("OBS-006", all(value is not None for value in camera_payloads.values()), str({name: len(value or b'') for name, value in camera_payloads.items()}))
        collector.check("OBS-007", all(frame.stamp_ns > 0 and frame.frame_id and frame.encoding == "jpeg" for frame in obs.images.frames.values()), str({name: {"stamp_ns": frame.stamp_ns, "frame_id": frame.frame_id, "format": frame.encoding} for name, frame in obs.images.frames.items()}))
        observations["initial"] = {"arm_count": len(obs.states.arm_joint_states), "head_count": len(obs.states.head), "body_count": len(obs.states.body), "gripper_normalized": obs.states.gripper_states, "camera_bytes": {name: len(value or b'') for name, value in camera_payloads.items()}}

        if args.step_delay: time.sleep(args.step_delay)
        graph.send_phase("dual_arm", "发送双臂 14 轴命令并等待 ACK/反馈")
        left_deg = [12, -22, 24, -42, 5, 6, 7]; right_deg = [-12, -22, -24, -42, -5, 6, -7]
        robot.set_arm_joints(left=[math.radians(v) for v in left_deg], right=[math.radians(v) for v in right_deg])
        dual = graph.sent_messages[-1]; samples["dual_arm_command"] = _sample(dual); data = dual["data"]
        ack = graph.wait_for_ack(dual["message_id"], args.timeout)
        collector.check("CMD-001", dual["topic"] == "/motion_ctl/joint_ctl" and dual["message_type"] == JOINT_STATE_TYPE, f"topic={dual['topic']}, type={dual['message_type']}")
        stamp = data["header"]["stamp"]
        collector.check("CMD-002", int(stamp["sec"]) != 0 or int(stamp["nanosec"]) != 0, f"stamp={stamp}")
        collector.check("CMD-003", data["header"]["frame_id"] == "base_link", f"frame_id={data['header']['frame_id']}")
        collector.check("CMD-004", tuple(data["name"]) == LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS, f"count={len(data['name'])}, names={data['name']}")
        collector.check("CMD-005", _close(data["position"], left_deg + right_deg), f"position_deg={data['position']}")
        collector.check("CMD-006", data["velocity"] == [] and data["effort"] == [], f"velocity={data['velocity']}, effort={data['effort']}")
        collector.check("CMD-007", ack.get("accepted") is True and ack.get("errors") == [], f"accepted={ack.get('accepted')}, errors={ack.get('errors')}")

        if args.step_delay: time.sleep(args.step_delay)
        graph.send_phase("single_arm", "发送单左臂完整 7 轴命令")
        second_left = [11, -21, 23, -41, 4, 5, 6]
        robot.set_arm_joints(left=second_left, unit="deg")
        single = graph.sent_messages[-1]; single_ack = graph.wait_for_ack(single["message_id"], args.timeout)
        collector.check("CMD-008", tuple(single["data"]["name"]) == LEFT_ARM_JOINTS and len(single["data"]["position"]) == 7 and single_ack.get("accepted") is True, f"count={len(single['data']['name'])}, accepted={single_ack.get('accepted')}")
        before = len(graph.sent_messages); rejected = False
        try: robot.set_arm_joints(left=[0.0] * 6)
        except ValueError: rejected = True
        collector.check("SAFE-001", rejected and len(graph.sent_messages) == before, f"rejected={rejected}, network_delta={len(graph.sent_messages)-before}")

        if args.step_delay: time.sleep(args.step_delay)
        graph.send_phase("grippers", "发送左右夹爪命令")
        robot.set_gripper("left", 0.35, max_effort=6)
        left_grip = graph.sent_messages[-1]; samples["left_gripper_command"] = _sample(left_grip); left_ack = graph.wait_for_ack(left_grip["message_id"], args.timeout)
        collector.check("GRIP-001", left_grip["topic"] == "/motion_ctl/gripper/left" and left_grip["message_type"] == GRIPPER_COMMAND_TYPE and math.isclose(left_grip["data"]["position"], 35) and math.isclose(left_grip["data"]["max_effort"], 6) and left_ack.get("accepted") is True, f"data={left_grip['data']}, accepted={left_ack.get('accepted')}")
        robot.close_gripper("right")
        right_grip = graph.sent_messages[-1]; samples["right_gripper_command"] = _sample(right_grip); right_ack = graph.wait_for_ack(right_grip["message_id"], args.timeout)
        collector.check("GRIP-002", right_grip["topic"] == "/motion_ctl/gripper/right" and math.isclose(right_grip["data"]["position"], 100) and math.isclose(right_grip["data"]["max_effort"], 10) and right_ack.get("accepted") is True, f"data={right_grip['data']}, accepted={right_ack.get('accepted')}")
        before = len(graph.sent_messages); rejected = False
        try: robot.set_gripper("left", 1.01)
        except F1SafetyError: rejected = True
        collector.check("SAFE-002", rejected and len(graph.sent_messages) == before, f"rejected={rejected}, network_delta={len(graph.sent_messages)-before}")

        feedback = robot.get_observation(timeout_s=args.timeout)
        collector.check("FEED-001", _close([feedback.states.position_deg[name] for name in LEFT_ARM_JOINTS], second_left) and _close([feedback.states.position_deg[name] for name in RIGHT_ARM_JOINTS], right_deg), "left/right feedback matches latest accepted targets")
        collector.check("FEED-002", _close(feedback.states.gripper_states, [0.35, 1.0]), f"gripper_states={feedback.states.gripper_states}")
        observations["final"] = {"left_arm_deg": [feedback.states.position_deg[name] for name in LEFT_ARM_JOINTS], "right_arm_deg": [feedback.states.position_deg[name] for name in RIGHT_ARM_JOINTS], "gripper_normalized": feedback.states.gripper_states}
        completion_ack = graph.finish("PASS" if collector.failed == 0 else "FAIL", args.timeout)
        collector.check("CONN-005", completion_ack.get("driver_protocol_errors") == [], f"driver_protocol_errors={completion_ack.get('driver_protocol_errors')}")
    except Exception:
        exception_text = traceback.format_exc(); print(exception_text, file=sys.stderr, flush=True)
    finally:
        if robot is not None: robot.close()
        if connection is not None: connection.close()
        elif sock is not None: sock.close()

    planned = [item[0] for item in TEST_PLAN]; executed = [result.id for result in collector.results]
    unexecuted = [item for item in planned if item not in executed]
    failed = collector.failed + (1 if exception_text else 0) + len(unexecuted)
    passed = sum(result.status == "PASS" for result in collector.results)
    status = "PASS" if failed == 0 and len(executed) == len(planned) else "FAIL"
    document = {
        "schema": "f1-offline-contract-test-result/v2",
        "metadata": {"generated_at": datetime.now().astimezone().isoformat(), "started_at": started_at, "duration_s": round(time.perf_counter()-start_perf, 6), "python": platform.python_version(), "sdk_file": str((Path(__file__).resolve().parent/"f1_robot.py").resolve()), "test_file": str(Path(__file__).resolve()), "client_endpoint": local_endpoint, "driver_endpoint": f"tcp://{args.host}:{args.port}", "protocol": PROTOCOL_NAME, "protocol_version": PROTOCOL_VERSION},
        "test_plan": [{"id": i[0], "category": i[1], "name": i[2], "expected": i[3]} for i in TEST_PLAN],
        "summary": {"status": status, "planned": len(planned), "executed": len(executed), "passed": passed, "failed": failed, "unexecuted": unexecuted},
        "results": [asdict(result) for result in collector.results],
        "connection": {"tcp_connected": any(r.id == "CONN-001" and r.status == "PASS" for r in collector.results), "handshake": handshake, "completion_ack": completion_ack, "sdk_publishers": [] if graph is None else _endpoints(graph.publisher_endpoints), "sdk_subscriptions": [] if graph is None else _endpoints(graph.subscription_endpoints), "sent_message_count": 0 if graph is None else len(graph.sent_messages), "received_message_count": 0 if graph is None else len(graph.received_messages)},
        "observations": observations, "message_samples": samples, "exception": exception_text,
        "limitations": ["验证 TCP 承载的 ROS 形状消息和 Python 接口契约，不等于真实 DDS 序列化测试。", "未模拟真实 ROS 2 QoS 协商、discovery、丢包和调度。", "相机使用标记字节且 decode_images=False，未验证 OpenCV JPEG 解码。", "未模拟机器人动力学、碰撞、物理方向和动作完成时间。", "头/躯干 UDP 与 f1_msgs service 不在本轮测试范围。"],
    }
    return document, 0 if status == "PASS" else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live two-endpoint offline test for f1_robot.py")
    parser.add_argument("--host", default="127.0.0.1"); parser.add_argument("--port", type=int, default=25001)
    parser.add_argument("--local-host", default="127.0.0.1"); parser.add_argument("--local-port", type=int, default=25002)
    parser.add_argument("--timeout", type=float, default=10.0); parser.add_argument("--step-delay", type=float, default=0.4)
    parser.add_argument("--result-json", type=Path, default=Path(__file__).resolve().parent/"test_outputs"/"f1_offline_ros_test"/"f1_offline_ros_test_result.json")
    parser.add_argument("--quiet", action="store_true"); args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535: parser.error("--port must be in [1, 65535]")
    if not 0 <= args.local_port <= 65535: parser.error("--local-port must be in [0, 65535]")
    if args.timeout <= 0: parser.error("--timeout must be > 0")
    if args.step_delay < 0: parser.error("--step-delay must be >= 0")
    result, exit_code = run_test(args)
    path = args.result_json.resolve(); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    summary = result["summary"]
    print(f"\nF1 two-endpoint offline test: {summary['status']} ({summary['passed']}/{summary['planned']} passed)")
    print(f"Raw JSON result: {path}")
    print(f"Generate report separately with:\n  python3 f1_robot_offline_report.py {path}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
