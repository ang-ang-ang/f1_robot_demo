#!/usr/bin/env python3
"""F1 robot communication wrapper based on the external interface document v1.5.

The module is deliberately importable on a computer without ROS 2.  ROS
dependencies are loaded only by :meth:`F1Robot.connect`, which makes it
possible to develop and test command validation without access to the robot.

Public API units follow the convention used by most robot learning stacks:

* joint angles: radians;
* TCP position: metres, TCP Euler angles: radians;
* gripper/hand position: normalized to [0, 1].

Set ``unit="deg"`` or ``normalized=False`` on command methods when working in
the native F1 units (degrees, millimetres, and percentages).
"""

from __future__ import annotations

import argparse
import importlib
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Mapping, Sequence


LEFT_ARM_JOINTS = tuple(f"arm_l_j{i}" for i in range(1, 8))
RIGHT_ARM_JOINTS = tuple(f"arm_r_j{i}" for i in range(1, 8))
ARM_JOINTS = LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS
HEAD_JOINTS = tuple(f"head_j{i}" for i in range(1, 4))
BODY_JOINTS = tuple(f"body_j{i}" for i in range(1, 6))
LEFT_HAND_JOINTS = (
    "hand_l_thumb",
    "hand_l_index",
    "hand_l_middle",
    "hand_l_ring",
    "hand_l_little",
    "hand_l_thumb_rot",
)
RIGHT_HAND_JOINTS = tuple(name.replace("hand_l_", "hand_r_") for name in LEFT_HAND_JOINTS)
HAND_JOINTS = LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS

CAMERA_NAMES = ("head", "hand_left", "hand_right")
CAMERA_TOPIC_PREFIX = {
    "head": "/camera/head",
    "hand_left": "/camera/left_wrist",
    "hand_right": "/camera/right_wrist",
}

# The document contains three slightly different arm limit sets.  These are
# the intersection (the conservative choice) of section 1, the controller
# error example, and the IK response in section 4.  They can be overridden in
# F1RobotConfig after the real controller configuration has been confirmed.
_ARM_LIMITS_ONE_SIDE_DEG = (
    (-170.0, 170.0),
    (-94.0, 120.0),
    (-170.0, 170.0),
    (-140.0, 55.0),
    (-170.0, 170.0),
    (-60.0, 60.0),
    (-90.0, 90.0),
)
DEFAULT_JOINT_LIMITS_DEG: dict[str, tuple[float, float]] = {
    **dict(zip(LEFT_ARM_JOINTS, _ARM_LIMITS_ONE_SIDE_DEG, strict=True)),
    **dict(zip(RIGHT_ARM_JOINTS, _ARM_LIMITS_ONE_SIDE_DEG, strict=True)),
    "head_j1": (-40.0, 40.0),
    "head_j2": (-25.0, 25.0),
    "head_j3": (-15.0, 15.0),
    "body_j1": (-130.0, 130.0),
    "body_j2": (-10.0, 10.0),
    "body_j3": (-70.0, 0.0),
    "body_j4": (-55.0, 0.0),
    "body_j5": (-30.0, 0.0),
}

UDP_MOTOR_IDS = dict(zip(HEAD_JOINTS + BODY_JOINTS, range(8), strict=True))
UDP_PACKET_FORMAT = "<IBfffI"


class F1RobotError(RuntimeError):
    """Base error for F1 communication and validation failures."""


class F1DependencyError(F1RobotError):
    """Raised when the runtime ROS 2 dependencies are unavailable."""


class F1NotConnectedError(F1RobotError):
    """Raised when an operation needs a live ROS connection."""


class F1SafetyError(F1RobotError):
    """Raised when a command violates a documented safety constraint."""


class F1TimeoutError(F1RobotError):
    """Raised when the requested state or image data does not arrive."""


@dataclass(frozen=True)
class F1RobotConfig:
    """Runtime configuration for :class:`F1Robot`."""

    node_name: str = "f1_robot_client"
    frame_id: str = "base_link"
    camera_transport: str = "compressed"
    decode_images: bool = True
    subscribe_depth: bool = False
    start_spin_thread: bool = True
    head_body_transport: str = "udp"
    udp_host: str = "127.0.0.1"
    udp_port: int = 50001
    head_body_rate_hz: float = 1000.0
    head_body_max_step_deg: float = 0.001
    gripper_max_effort: float = 10.0
    state_max_age_s: float = 1.0
    image_max_age_s: float = 1.0
    joint_limits_deg: Mapping[str, tuple[float, float]] = field(
        default_factory=lambda: dict(DEFAULT_JOINT_LIMITS_DEG)
    )

    def __post_init__(self) -> None:
        if self.camera_transport not in {"compressed", "raw"}:
            raise ValueError("camera_transport must be 'compressed' or 'raw'")
        if self.head_body_transport not in {"udp", "ros"}:
            raise ValueError("head_body_transport must be 'udp' or 'ros'")
        if not (1 <= self.udp_port <= 65535):
            raise ValueError("udp_port must be in [1, 65535]")
        if self.head_body_rate_hz <= 0.0:
            raise ValueError("head_body_rate_hz must be > 0")
        if self.head_body_max_step_deg <= 0.0:
            raise ValueError("head_body_max_step_deg must be > 0")


@dataclass(frozen=True)
class CameraFrame:
    """One color or depth camera sample."""

    name: str
    stamp_ns: int
    frame_id: str
    received_monotonic: float
    image: Any | None
    encoded: bytes | None
    encoding: str
    width: int | None = None
    height: int | None = None


@dataclass(frozen=True)
class F1RobotState:
    """A merged snapshot of F1 state topics.

    Named maps retain every received joint.  Convenience group fields use
    radians and normalized gripper values for G2-like callers.
    """

    stamp_ns: int
    received_monotonic: float
    position_deg: Mapping[str, float]
    velocity: Mapping[str, float]
    effort: Mapping[str, float]
    left_arm: tuple[float, ...]
    right_arm: tuple[float, ...]
    head: tuple[float, ...]
    body: tuple[float, ...]
    left_hand: tuple[float, ...]
    right_hand: tuple[float, ...]
    left_gripper: float | None
    right_gripper: float | None
    left_tcp: tuple[float, ...] | None
    right_tcp: tuple[float, ...] | None
    left_arm_disturbance: tuple[float, ...] | None
    right_arm_disturbance: tuple[float, ...] | None

    @property
    def arm_joint_states(self) -> list[float]:
        return list(self.left_arm + self.right_arm)

    @property
    def head_joint_states(self) -> list[float]:
        return list(self.head)

    @property
    def waist_joint_states(self) -> list[float]:
        return list(self.body)

    @property
    def gripper_states(self) -> list[float]:
        return [value for value in (self.left_gripper, self.right_gripper) if value is not None]


@dataclass(frozen=True)
class F1Images:
    """G2-like image payloads plus lossless access to frame metadata.

    ``head``, ``hand_left`` and ``hand_right`` return decoded arrays when
    decoding is enabled, otherwise compressed bytes.  Use ``frames`` when the
    timestamp, frame id, encoding, or both payload forms are needed.
    """

    frames: Mapping[str, CameraFrame] = field(default_factory=dict)
    depth_frames: Mapping[str, CameraFrame] = field(default_factory=dict)

    @staticmethod
    def _payload(frame: CameraFrame | None) -> Any | None:
        if frame is None:
            return None
        return frame.image if frame.image is not None else frame.encoded

    @property
    def head(self) -> Any | None:
        return self._payload(self.frames.get("head"))

    @property
    def hand_left(self) -> Any | None:
        return self._payload(self.frames.get("hand_left"))

    @property
    def hand_right(self) -> Any | None:
        return self._payload(self.frames.get("hand_right"))

    @property
    def depth(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {name: self._payload(frame) for name, frame in self.depth_frames.items()}
        )


@dataclass(frozen=True)
class F1Observation:
    states: F1RobotState
    images: F1Images


@dataclass(frozen=True)
class F1Action:
    """G2-style grouped action.  Joint fields use ``unit``."""

    left_arm: Sequence[float] | None = None
    right_arm: Sequence[float] | None = None
    head: Sequence[float] | None = None
    body: Sequence[float] | None = None
    left_gripper: float | None = None
    right_gripper: float | None = None
    unit: str = "rad"
    gripper_normalized: bool = True


def _stamp_ns(message: Any) -> int:
    header = getattr(message, "header", None)
    stamp = getattr(header, "stamp", None)
    if stamp is None:
        return 0
    return int(getattr(stamp, "sec", 0)) * 1_000_000_000 + int(getattr(stamp, "nanosec", 0))


def _frame_id(message: Any) -> str:
    return str(getattr(getattr(message, "header", None), "frame_id", ""))


def _as_finite(values: Sequence[float], expected: int, label: str) -> list[float]:
    result = [float(value) for value in values]
    if len(result) != expected:
        raise ValueError(f"{label} requires {expected} values, got {len(result)}")
    if not all(math.isfinite(value) for value in result):
        raise ValueError(f"{label} contains NaN or infinity")
    return result


def _to_degrees(values: Sequence[float], unit: str) -> list[float]:
    if unit == "deg":
        return [float(value) for value in values]
    if unit == "rad":
        return [math.degrees(float(value)) for value in values]
    raise ValueError("unit must be 'rad' or 'deg'")


class F1Robot:
    """Thread-safe F1 ROS 2/UDP robot interface.

    Constructing with ``auto_connect=False`` is useful for offline validation.
    The default creates subscriptions and a background ROS executor.
    """

    def __init__(
        self,
        config: F1RobotConfig | None = None,
        *,
        node: Any | None = None,
        auto_connect: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config or F1RobotConfig()
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._condition = threading.Condition(threading.RLock())
        self._positions_deg: dict[str, float] = {}
        self._velocity: dict[str, float] = {}
        self._effort: dict[str, float] = {}
        self._joint_stamp_ns = 0
        self._joint_received = 0.0
        self._gripper_pct: dict[str, float] = {}
        self._gripper_stamp_ns: dict[str, int] = {}
        self._gripper_received: dict[str, float] = {}
        self._tcp_native: dict[str, tuple[float, ...]] = {}
        self._tcp_stamp_ns: dict[str, int] = {}
        self._disturbance: dict[str, tuple[float, ...]] = {}
        self._images: dict[str, CameraFrame] = {}
        self._depth_images: dict[str, CameraFrame] = {}
        self._decode_errors: dict[str, str] = {}
        self._node = node
        self._executor: Any | None = None
        self._spin_thread: threading.Thread | None = None
        self._publishers: dict[str, Any] = {}
        self._subscriptions: list[Any] = []
        self._service_clients: dict[str, Any] = {}
        self._ros: dict[str, Any] = {}
        self._connected = False
        self._closed = False
        self._owns_node = node is None
        self._owns_rclpy_init = False
        self._udp_socket: socket.socket | None = None
        self._udp_sequence = 1
        if auto_connect:
            self.connect(node=node)

    def __enter__(self) -> "F1Robot":
        if not self._connected:
            self.connect(node=self._node)
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        del exc_type, exc, traceback
        self.close()

    @property
    def connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def node(self) -> Any:
        self._require_connected()
        return self._node

    def connect(self, *, node: Any | None = None) -> "F1Robot":
        """Create ROS publishers/subscribers and optionally start spinning."""

        if self.connected:
            return self
        if self._closed:
            raise F1RobotError("a closed F1Robot instance cannot be reconnected")
        self._load_ros_dependencies()
        rclpy = self._ros["rclpy"]
        if node is not None:
            self._node = node
            self._owns_node = False
        if self._node is None:
            if not rclpy.ok():
                rclpy.init(args=None)
                self._owns_rclpy_init = True
            self._node = rclpy.create_node(self.config.node_name)
            self._owns_node = True
        self._create_ros_interfaces()
        if self.config.head_body_transport == "udp":
            self._udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._connected = True
        if self.config.start_spin_thread:
            self._start_executor()
        return self

    def close(self) -> None:
        """Release the executor, node, and UDP socket.  Safe to call twice."""

        if self._closed:
            return
        self._closed = True
        self._connected = False
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=2.0)
            except TypeError:
                self._executor.shutdown()
            except Exception:
                pass
        if self._spin_thread is not None and self._spin_thread.is_alive():
            self._spin_thread.join(timeout=2.0)
        if self._node is not None and self._owns_node:
            try:
                self._node.destroy_node()
            except Exception:
                pass
        if self._udp_socket is not None:
            self._udp_socket.close()
            self._udp_socket = None
        rclpy = self._ros.get("rclpy")
        if rclpy is not None and self._owns_rclpy_init:
            try:
                if rclpy.ok():
                    rclpy.shutdown()
            except Exception:
                pass

    def _load_ros_dependencies(self) -> None:
        if self._ros:
            return
        try:
            import rclpy
            from control_msgs.msg import GripperCommand
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import (
                DurabilityPolicy,
                HistoryPolicy,
                QoSProfile,
                ReliabilityPolicy,
            )
            from sensor_msgs.msg import CompressedImage, Image, JointState
            from std_msgs.msg import Bool, Int32
        except ImportError as exc:
            raise F1DependencyError(
                "ROS 2 Python dependencies are unavailable. Source the F1 ROS 2 "
                "environment (including rclpy, sensor_msgs and control_msgs) first."
            ) from exc
        self._ros = {
            "rclpy": rclpy,
            "GripperCommand": GripperCommand,
            "SingleThreadedExecutor": SingleThreadedExecutor,
            "QoSProfile": QoSProfile,
            "ReliabilityPolicy": ReliabilityPolicy,
            "HistoryPolicy": HistoryPolicy,
            "DurabilityPolicy": DurabilityPolicy,
            "CompressedImage": CompressedImage,
            "Image": Image,
            "JointState": JointState,
            "Bool": Bool,
            "Int32": Int32,
        }

    def _qos(self, *, sensor: bool) -> Any:
        qos = self._ros["QoSProfile"](depth=1 if sensor else 10)
        qos.history = self._ros["HistoryPolicy"].KEEP_LAST
        qos.reliability = (
            self._ros["ReliabilityPolicy"].BEST_EFFORT
            if sensor
            else self._ros["ReliabilityPolicy"].RELIABLE
        )
        qos.durability = self._ros["DurabilityPolicy"].VOLATILE
        return qos

    def _create_ros_interfaces(self) -> None:
        JointState = self._ros["JointState"]
        GripperCommand = self._ros["GripperCommand"]
        sensor_qos = self._qos(sensor=True)
        command_qos = self._qos(sensor=False)
        self._publishers["joints"] = self._node.create_publisher(
            JointState, "/motion_ctl/joint_ctl", command_qos
        )
        self._publishers["left_tcp"] = self._node.create_publisher(
            JointState, "/motion_ctl/left_arm/tcp_pos_ctl", command_qos
        )
        self._publishers["right_tcp"] = self._node.create_publisher(
            JointState, "/motion_ctl/right_arm/tcp_pos_ctl", command_qos
        )
        self._publishers["left_gripper"] = self._node.create_publisher(
            GripperCommand, "/motion_ctl/gripper/left", command_qos
        )
        self._publishers["right_gripper"] = self._node.create_publisher(
            GripperCommand, "/motion_ctl/gripper/right", command_qos
        )
        self._publishers["whole_body"] = self._node.create_publisher(
            self._ros["Int32"], "/motion_ctl/whole_ctl", command_qos
        )
        self._publishers["waist_lift"] = self._node.create_publisher(
            self._ros["Bool"], "/control/waist/updown", command_qos
        )
        self._subscriptions.extend(
            [
                self._node.create_subscription(
                    JointState, "/hal/joint_states", self._on_joint_state, sensor_qos
                ),
                self._node.create_subscription(
                    JointState,
                    "/motion_ctl/gripper/left/state",
                    lambda msg: self._on_gripper_state("left", msg),
                    sensor_qos,
                ),
                self._node.create_subscription(
                    JointState,
                    "/motion_ctl/gripper/right/state",
                    lambda msg: self._on_gripper_state("right", msg),
                    sensor_qos,
                ),
                self._node.create_subscription(
                    JointState,
                    "/state/left_arm/tcp_pos",
                    lambda msg: self._on_tcp_state("left", msg),
                    sensor_qos,
                ),
                self._node.create_subscription(
                    JointState,
                    "/state/right_arm/tcp_pos",
                    lambda msg: self._on_tcp_state("right", msg),
                    sensor_qos,
                ),
                self._node.create_subscription(
                    JointState,
                    "/state/left_arm/joint_force",
                    lambda msg: self._on_disturbance("left", msg),
                    sensor_qos,
                ),
                self._node.create_subscription(
                    JointState,
                    "/state/right_arm/joint_force",
                    lambda msg: self._on_disturbance("right", msg),
                    sensor_qos,
                ),
            ]
        )
        ImageType = (
            self._ros["CompressedImage"]
            if self.config.camera_transport == "compressed"
            else self._ros["Image"]
        )
        suffix = "/color/image_raw/compressed" if self.config.camera_transport == "compressed" else "/color/image_raw"
        for camera_name, prefix in CAMERA_TOPIC_PREFIX.items():
            callback = lambda msg, name=camera_name: self._on_color_image(name, msg)
            self._subscriptions.append(
                self._node.create_subscription(ImageType, prefix + suffix, callback, sensor_qos)
            )
        if self.config.subscribe_depth:
            Image = self._ros["Image"]
            for camera_name, prefix in CAMERA_TOPIC_PREFIX.items():
                depth_topic = prefix + (
                    "/depth/image_raw" if camera_name == "head" else "/depth/image_rect_raw"
                )
                callback = lambda msg, name=camera_name: self._on_depth_image(name, msg)
                self._subscriptions.append(
                    self._node.create_subscription(Image, depth_topic, callback, sensor_qos)
                )

    def _start_executor(self) -> None:
        self._executor = self._ros["SingleThreadedExecutor"]()
        self._executor.add_node(self._node)
        self._spin_thread = threading.Thread(
            target=self._executor.spin,
            name=f"{self.config.node_name}-spin",
            daemon=True,
        )
        self._spin_thread.start()

    def _on_joint_state(self, message: Any) -> None:
        names = [str(name) for name in getattr(message, "name", [])]
        positions = list(getattr(message, "position", []))
        velocity = list(getattr(message, "velocity", []))
        effort = list(getattr(message, "effort", []))
        now = self._monotonic()
        with self._condition:
            for index, name in enumerate(names):
                if index < len(positions) and math.isfinite(float(positions[index])):
                    self._positions_deg[name] = float(positions[index])
                if index < len(velocity) and math.isfinite(float(velocity[index])):
                    self._velocity[name] = float(velocity[index])
                if index < len(effort) and math.isfinite(float(effort[index])):
                    self._effort[name] = float(effort[index])
            self._joint_stamp_ns = max(self._joint_stamp_ns, _stamp_ns(message))
            self._joint_received = now
            self._condition.notify_all()

    def _on_gripper_state(self, side: str, message: Any) -> None:
        positions = list(getattr(message, "position", []))
        if not positions:
            return
        value = float(positions[0])
        if not math.isfinite(value):
            return
        with self._condition:
            self._gripper_pct[side] = value
            self._gripper_stamp_ns[side] = _stamp_ns(message)
            self._gripper_received[side] = self._monotonic()
            self._condition.notify_all()

    def _on_tcp_state(self, side: str, message: Any) -> None:
        positions = list(getattr(message, "position", []))
        if len(positions) < 6:
            return
        values = tuple(float(value) for value in positions[:6])
        if not all(math.isfinite(value) for value in values):
            return
        with self._condition:
            self._tcp_native[side] = values
            self._tcp_stamp_ns[side] = _stamp_ns(message)
            self._condition.notify_all()

    def _on_disturbance(self, side: str, message: Any) -> None:
        effort = tuple(float(value) for value in list(getattr(message, "effort", []))[:7])
        if len(effort) != 7 or not all(math.isfinite(value) for value in effort):
            return
        with self._condition:
            self._disturbance[side] = effort
            self._condition.notify_all()

    def _on_color_image(self, name: str, message: Any) -> None:
        try:
            frame = self._decode_camera_message(name, message)
        except Exception as exc:
            with self._condition:
                self._decode_errors[name] = f"{type(exc).__name__}: {exc}"
                self._condition.notify_all()
            return
        with self._condition:
            self._images[name] = frame
            self._decode_errors.pop(name, None)
            self._condition.notify_all()

    def _on_depth_image(self, name: str, message: Any) -> None:
        try:
            frame = self._decode_raw_image(name, message)
        except Exception as exc:
            with self._condition:
                self._decode_errors[f"{name}_depth"] = f"{type(exc).__name__}: {exc}"
            return
        with self._condition:
            self._depth_images[name] = frame
            self._condition.notify_all()

    def _decode_camera_message(self, name: str, message: Any) -> CameraFrame:
        if self.config.camera_transport == "raw":
            return self._decode_raw_image(name, message)
        encoded = bytes(getattr(message, "data", b""))
        image = None
        if self.config.decode_images:
            try:
                import cv2
                import numpy as np
            except ImportError as exc:
                raise F1DependencyError(
                    "decode_images=True requires numpy and opencv-python"
                ) from exc
            image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise F1RobotError("OpenCV could not decode compressed camera data")
        return CameraFrame(
            name=name,
            stamp_ns=_stamp_ns(message),
            frame_id=_frame_id(message),
            received_monotonic=self._monotonic(),
            image=image,
            encoded=encoded,
            encoding=str(getattr(message, "format", "compressed")),
        )

    def _decode_raw_image(self, name: str, message: Any) -> CameraFrame:
        encoded = bytes(getattr(message, "data", b""))
        width = int(getattr(message, "width", 0))
        height = int(getattr(message, "height", 0))
        encoding = str(getattr(message, "encoding", ""))
        image = None
        if self.config.decode_images:
            try:
                import numpy as np
            except ImportError as exc:
                raise F1DependencyError("decode_images=True requires numpy") from exc
            specifications = {
                "bgr8": (np.uint8, 3),
                "rgb8": (np.uint8, 3),
                "mono8": (np.uint8, 1),
                "8UC1": (np.uint8, 1),
                "mono16": (np.uint16, 1),
                "16UC1": (np.uint16, 1),
                "32FC1": (np.float32, 1),
            }
            if encoding not in specifications:
                raise F1RobotError(f"unsupported raw image encoding: {encoding!r}")
            dtype, channels = specifications[encoding]
            endian = ">" if bool(getattr(message, "is_bigendian", False)) else "<"
            dtype = np.dtype(dtype).newbyteorder(endian)
            row_values = int(getattr(message, "step", 0)) // dtype.itemsize
            array = np.frombuffer(encoded, dtype=dtype)
            if array.size < row_values * height:
                raise F1RobotError("raw image data is shorter than height * step")
            array = array[: row_values * height].reshape(height, row_values)
            useful = array[:, : width * channels]
            image = useful.reshape(height, width, channels) if channels > 1 else useful.reshape(height, width)
            if encoding == "rgb8":
                image = image[:, :, ::-1]
        return CameraFrame(
            name=name,
            stamp_ns=_stamp_ns(message),
            frame_id=_frame_id(message),
            received_monotonic=self._monotonic(),
            image=image,
            encoded=None if self.config.decode_images else encoded,
            encoding=encoding,
            width=width,
            height=height,
        )

    def get_state(self, *, timeout_s: float | None = None, require_complete: bool = True) -> F1RobotState:
        """Return the newest merged robot state, waiting when requested."""

        if timeout_s is not None:
            self._wait_for(lambda: self._state_ready(require_complete), timeout_s, "robot state")
        with self._condition:
            if require_complete and not self._state_ready(True):
                raise F1TimeoutError(f"incomplete robot state; missing: {', '.join(self._missing_state())}")
            return self._snapshot_state()

    def get_observation(
        self,
        timeout_s: float = 5.0,
        *,
        require_cameras: bool = True,
        require_depth: bool = False,
        require_grippers: bool = True,
        max_age_s: float | None = None,
    ) -> F1Observation:
        """Return a G2-like state plus head/left-wrist/right-wrist image snapshot."""

        required_age = self.config.state_max_age_s if max_age_s is None else max_age_s

        def ready() -> bool:
            if not self._state_ready(True, require_grippers=require_grippers):
                return False
            now = self._monotonic()
            if required_age is not None and now - self._joint_received > required_age:
                return False
            if require_cameras:
                for name in CAMERA_NAMES:
                    frame = self._images.get(name)
                    if frame is None:
                        return False
                    image_age = self.config.image_max_age_s if max_age_s is None else max_age_s
                    if image_age is not None and now - frame.received_monotonic > image_age:
                        return False
            if require_depth:
                for name in CAMERA_NAMES:
                    frame = self._depth_images.get(name)
                    if frame is None:
                        return False
                    image_age = self.config.image_max_age_s if max_age_s is None else max_age_s
                    if image_age is not None and now - frame.received_monotonic > image_age:
                        return False
            return True

        self._wait_for(ready, timeout_s, "complete F1 observation")
        with self._condition:
            return F1Observation(states=self._snapshot_state(), images=self._snapshot_images())

    def _wait_for(self, predicate: Callable[[], bool], timeout_s: float, label: str) -> None:
        if timeout_s < 0.0:
            raise ValueError("timeout_s must be >= 0")
        deadline = self._monotonic() + timeout_s
        with self._condition:
            while not predicate():
                remaining = deadline - self._monotonic()
                if remaining <= 0.0:
                    details = self.connection_status()
                    raise F1TimeoutError(f"timed out waiting for {label}: {details}")
                self._condition.wait(timeout=remaining)

    def _state_ready(self, complete: bool, *, require_grippers: bool = False) -> bool:
        if not self._positions_deg:
            return False
        if complete and any(name not in self._positions_deg for name in ARM_JOINTS + HEAD_JOINTS + BODY_JOINTS):
            return False
        if require_grippers and ("left" not in self._gripper_pct or "right" not in self._gripper_pct):
            return False
        return True

    def _missing_state(self) -> list[str]:
        missing = [name for name in ARM_JOINTS + HEAD_JOINTS + BODY_JOINTS if name not in self._positions_deg]
        if "left" not in self._gripper_pct:
            missing.append("left_gripper")
        if "right" not in self._gripper_pct:
            missing.append("right_gripper")
        return missing

    def _snapshot_state(self) -> F1RobotState:
        def radians_for(names: Iterable[str]) -> tuple[float, ...]:
            return tuple(math.radians(self._positions_deg[name]) for name in names if name in self._positions_deg)

        def tcp_for(side: str) -> tuple[float, ...] | None:
            native = self._tcp_native.get(side)
            if native is None:
                return None
            return tuple(value / 1000.0 for value in native[:3]) + tuple(
                math.radians(value) for value in native[3:6]
            )

        latest_stamp = max(
            [self._joint_stamp_ns, *self._gripper_stamp_ns.values(), *self._tcp_stamp_ns.values()],
            default=0,
        )
        latest_received = max(
            [self._joint_received, *self._gripper_received.values()], default=0.0
        )
        return F1RobotState(
            stamp_ns=latest_stamp,
            received_monotonic=latest_received,
            position_deg=MappingProxyType(dict(self._positions_deg)),
            velocity=MappingProxyType(dict(self._velocity)),
            effort=MappingProxyType(dict(self._effort)),
            left_arm=radians_for(LEFT_ARM_JOINTS),
            right_arm=radians_for(RIGHT_ARM_JOINTS),
            head=radians_for(HEAD_JOINTS),
            body=radians_for(BODY_JOINTS),
            left_hand=tuple(self._positions_deg[name] / 100.0 for name in LEFT_HAND_JOINTS if name in self._positions_deg),
            right_hand=tuple(self._positions_deg[name] / 100.0 for name in RIGHT_HAND_JOINTS if name in self._positions_deg),
            left_gripper=self._gripper_pct.get("left", None) / 100.0 if "left" in self._gripper_pct else None,
            right_gripper=self._gripper_pct.get("right", None) / 100.0 if "right" in self._gripper_pct else None,
            left_tcp=tcp_for("left"),
            right_tcp=tcp_for("right"),
            left_arm_disturbance=self._disturbance.get("left"),
            right_arm_disturbance=self._disturbance.get("right"),
        )

    def _snapshot_images(self) -> F1Images:
        return F1Images(
            frames=MappingProxyType(dict(self._images)),
            depth_frames=MappingProxyType(dict(self._depth_images)),
        )

    def connection_status(self) -> dict[str, Any]:
        """Return local receive status without requiring a live ROS graph query."""

        with self._condition:
            now = self._monotonic()
            return {
                "connected": self.connected,
                "missing_state": self._missing_state(),
                "joint_age_s": None if not self._joint_received else now - self._joint_received,
                "gripper_age_s": {
                    side: now - received for side, received in self._gripper_received.items()
                },
                "camera_age_s": {
                    name: now - frame.received_monotonic for name, frame in self._images.items()
                },
                "camera_decode_errors": dict(self._decode_errors),
            }

    def set_arm_joints(
        self,
        *,
        left: Sequence[float] | None = None,
        right: Sequence[float] | None = None,
        unit: str = "rad",
    ) -> None:
        """Command one or both arms; each supplied arm must contain all 7 joints."""

        if left is None and right is None:
            raise ValueError("at least one of left or right must be supplied")
        names: list[str] = []
        values_deg: list[float] = []
        if left is not None:
            names.extend(LEFT_ARM_JOINTS)
            values_deg.extend(_to_degrees(_as_finite(left, 7, "left arm"), unit))
        if right is not None:
            names.extend(RIGHT_ARM_JOINTS)
            values_deg.extend(_to_degrees(_as_finite(right, 7, "right arm"), unit))
        self._check_joint_limits(names, values_deg)
        self._publish_joint_command(names, values_deg)

    def set_head_joints(self, values: Sequence[float], *, unit: str = "rad") -> None:
        self.set_head_body_joints(head=values, unit=unit)

    def set_body_joints(self, values: Sequence[float], *, unit: str = "rad") -> None:
        self.set_head_body_joints(body=values, unit=unit)

    def set_head_body_joints(
        self,
        *,
        head: Sequence[float] | None = None,
        body: Sequence[float] | None = None,
        unit: str = "rad",
    ) -> None:
        """Safely interpolate head/body joints using the configured transport.

        A fresh current state is mandatory.  This prevents a blind jump at
        startup, which the F1 document explicitly warns against.
        """

        if head is None and body is None:
            raise ValueError("at least one of head or body must be supplied")
        names: list[str] = []
        targets: list[float] = []
        if head is not None:
            names.extend(HEAD_JOINTS)
            targets.extend(_to_degrees(_as_finite(head, 3, "head"), unit))
        if body is not None:
            names.extend(BODY_JOINTS)
            targets.extend(_to_degrees(_as_finite(body, 5, "body"), unit))
        self._check_joint_limits(names, targets)
        with self._condition:
            missing = [name for name in names if name not in self._positions_deg]
            age = self._monotonic() - self._joint_received if self._joint_received else math.inf
            if missing:
                raise F1SafetyError(f"cannot interpolate without current joints: {missing}")
            if age > self.config.state_max_age_s:
                raise F1SafetyError(
                    f"joint state is stale ({age:.3f}s > {self.config.state_max_age_s:.3f}s)"
                )
            starts = [self._positions_deg[name] for name in names]
        waypoints = self._interpolation_waypoints(
            starts, targets, self.config.head_body_max_step_deg
        )
        period = 1.0 / self.config.head_body_rate_hz
        next_tick = self._monotonic()
        for waypoint in waypoints:
            if self.config.head_body_transport == "udp":
                self._send_udp_joint_command(names, waypoint)
            else:
                self._publish_joint_command(names, waypoint)
            next_tick += period
            remaining = next_tick - self._monotonic()
            if remaining > 0.0:
                self._sleep(remaining)

    @staticmethod
    def _interpolation_waypoints(
        starts: Sequence[float], targets: Sequence[float], max_step_deg: float
    ) -> list[list[float]]:
        if len(starts) != len(targets):
            raise ValueError("starts and targets length mismatch")
        if max_step_deg <= 0.0:
            raise ValueError("max_step_deg must be > 0")
        if not starts:
            return []
        steps = max(1, math.ceil(max(abs(b - a) for a, b in zip(starts, targets, strict=True)) / max_step_deg))
        return [
            [a + (b - a) * index / steps for a, b in zip(starts, targets, strict=True)]
            for index in range(1, steps + 1)
        ]

    def set_gripper(
        self,
        side: str,
        position: float,
        *,
        normalized: bool = True,
        max_effort: float | None = None,
    ) -> None:
        side = self._validate_side(side)
        value = float(position) * 100.0 if normalized else float(position)
        if not math.isfinite(value) or not 0.0 <= value <= 100.0:
            raise F1SafetyError("gripper position must be in [0, 1] normalized or [0, 100] native")
        effort = self.config.gripper_max_effort if max_effort is None else float(max_effort)
        if not math.isfinite(effort) or effort < 0.0:
            raise F1SafetyError("max_effort must be finite and >= 0")
        self._require_connected()
        message = self._ros["GripperCommand"]()
        message.position = value
        message.max_effort = effort
        self._publishers[f"{side}_gripper"].publish(message)

    def open_gripper(self, side: str, *, max_effort: float | None = None) -> None:
        self.set_gripper(side, 0.0, max_effort=max_effort)

    def close_gripper(self, side: str, *, max_effort: float | None = None) -> None:
        self.set_gripper(side, 1.0, max_effort=max_effort)

    def set_dexterous_hand(
        self, side: str, positions: Sequence[float], *, normalized: bool = True
    ) -> None:
        side = self._validate_side(side)
        values = _as_finite(positions, 6, f"{side} dexterous hand")
        percentages = [value * 100.0 for value in values] if normalized else values
        if any(value < 0.0 or value > 100.0 for value in percentages):
            raise F1SafetyError("dexterous-hand positions must be in [0, 1] or [0, 100]")
        names = LEFT_HAND_JOINTS if side == "left" else RIGHT_HAND_JOINTS
        self._publish_joint_command(names, percentages)

    def move_tcp(
        self,
        side: str,
        pose: Sequence[float],
        *,
        unit: str = "si",
        use_nsp: bool = False,
        nsp_type: int = 0,
        nsp_params: Sequence[float] = (0.0, 0.0, 0.0),
        nsp_angle: float = 0.0,
    ) -> None:
        """Command an arm TCP pose.

        ``unit='si'`` means metres/radians.  ``unit='native'`` means
        millimetres/degrees, matching the F1 topic.
        """

        side = self._validate_side(side)
        values = _as_finite(pose, 6, f"{side} TCP pose")
        if unit == "si":
            xyzabc = [value * 1000.0 for value in values[:3]] + [
                math.degrees(value) for value in values[3:]
            ]
        elif unit == "native":
            xyzabc = values
        else:
            raise ValueError("unit must be 'si' or 'native'")
        if nsp_type not in (0, 1):
            raise ValueError("nsp_type must be 0 (NEAR_REF) or 1 (NEAR_DIR)")
        params = _as_finite(nsp_params, 3, "nsp_params")
        command = xyzabc + [float(bool(use_nsp)), float(nsp_type), *params, float(nsp_angle)]
        self._require_connected()
        message = self._new_joint_message(
            ("x", "y", "z", "rx", "ry", "rz", "use_nsp", "nsp_type", "nsp_p1", "nsp_p2", "nsp_p3", "nsp_angle"),
            command,
        )
        self._publishers[f"{side}_tcp"].publish(message)

    def set_whole_body_pose(self, pose_id: int) -> None:
        """Request a pose from the robot's ``whole_body_config.ini`` (normally 1 or 2)."""

        if int(pose_id) <= 0:
            raise ValueError("pose_id must be a positive integer")
        self._require_connected()
        message = self._ros["Int32"]()
        message.data = int(pose_id)
        self._publishers["whole_body"].publish(message)

    def move_waist_lift(self, up: bool) -> None:
        """Trigger the configured 5 cm/3 s waist lift motion (True=up)."""

        self._require_connected()
        message = self._ros["Bool"]()
        message.data = bool(up)
        self._publishers["waist_lift"].publish(message)

    def set_drag_mode(
        self,
        target_arm: str = "both",
        *,
        drag_type: int = 1,
        duration_ms: int = 0,
        timeout_s: float = 3.0,
    ) -> Any:
        """Call ``/motor_ctl/set_drag_mode`` and return its ROS response."""

        if int(drag_type) not in range(0, 6):
            raise ValueError("drag_type must be 0..5")
        if int(duration_ms) < 0:
            raise ValueError("duration_ms must be >= 0")
        return self._call_f1_service(
            "/motor_ctl/set_drag_mode",
            "SetDragMode",
            {
                "target_arm": self._service_arm_id(target_arm, both=True, zero_based=False),
                "drag_type": int(drag_type),
                "duration_ms": int(duration_ms),
            },
            timeout_s,
        )

    def set_control_mode(
        self, target_arm: str = "both", *, mode: int = 1, timeout_s: float = 3.0
    ) -> Any:
        """Set arm mode (1=position, 3=torque)."""

        if int(mode) not in (1, 3):
            raise ValueError("mode must be 1 (position) or 3 (torque)")
        return self._call_f1_service(
            "/motor_ctl/set_control_mode",
            "SetControlMode",
            {
                "target_arm": self._service_arm_id(target_arm, both=True, zero_based=False),
                "mode": int(mode),
            },
            timeout_s,
        )

    def set_impedance_type(
        self, target_arm: str = "both", *, impedance_type: int = 1, timeout_s: float = 3.0
    ) -> Any:
        """Set torque-mode impedance type (1=joint, 2=Cartesian, 3=force)."""

        if int(impedance_type) not in (1, 2, 3):
            raise ValueError("impedance_type must be 1, 2 or 3")
        return self._call_f1_service(
            "/motor_ctl/set_impedance_type",
            "SetImpedanceType",
            {
                "target_arm": self._service_arm_id(target_arm, both=True, zero_based=False),
                "imp_type": int(impedance_type),
            },
            timeout_s,
        )

    def forward_kinematics(
        self,
        side: str,
        joints: Sequence[float],
        *,
        unit: str = "rad",
        compute_nsp: bool = False,
        timeout_s: float = 3.0,
    ) -> Any:
        """Call the F1 FK service; the returned object uses native mm/degree units."""

        joint_deg = _to_degrees(_as_finite(joints, 7, "FK joints"), unit)
        arm_names = LEFT_ARM_JOINTS if self._validate_side(side) == "left" else RIGHT_ARM_JOINTS
        self._check_joint_limits(arm_names, joint_deg)
        return self._call_f1_service(
            "/kinematics/forward_kinematics",
            "ForwardKinematics",
            {
                "target_arm": self._service_arm_id(side, both=False, zero_based=True),
                "joint_positions": joint_deg,
                "compute_nsp": bool(compute_nsp),
            },
            timeout_s,
        )

    def inverse_kinematics(
        self,
        side: str,
        reference_joints: Sequence[float],
        *,
        target_pose: Sequence[float] | None = None,
        target_xyzabc: Sequence[float] | None = None,
        unit: str = "si",
        use_nsp: bool = False,
        nsp_type: int = 0,
        nsp_params: Sequence[float] = (),
        nsp_angle_deg: float = 0.0,
        timeout_s: float = 3.0,
    ) -> Any:
        """Call the F1 IK service.

        Supply a 16-element row-major ``target_pose`` and/or a 6-element
        ``target_xyzabc``.  With ``unit='si'``, xyzabc is metres/radians and
        reference joints are radians.  The response remains in F1 native
        degree units so its limit/singularity fields are not obscured.
        """

        side = self._validate_side(side)
        if target_pose is None and target_xyzabc is None:
            raise ValueError("target_pose or target_xyzabc is required")
        pose_matrix = [0.0] * 16 if target_pose is None else _as_finite(target_pose, 16, "target_pose")
        xyzabc = [0.0] * 6 if target_xyzabc is None else _as_finite(target_xyzabc, 6, "target_xyzabc")
        references = _as_finite(reference_joints, 7, "reference_joints")
        if unit == "si":
            references = _to_degrees(references, "rad")
            xyzabc = [value * 1000.0 for value in xyzabc[:3]] + [
                math.degrees(value) for value in xyzabc[3:]
            ]
        elif unit != "native":
            raise ValueError("unit must be 'si' or 'native'")
        if nsp_type not in (0, 1):
            raise ValueError("nsp_type must be 0 or 1")
        params = [float(value) for value in nsp_params]
        if use_nsp and nsp_type == 1:
            params = _as_finite(params, 3, "nsp_params")
        elif params and len(params) != 3:
            raise ValueError("nsp_params must be empty or contain 3 values")
        return self._call_f1_service(
            "/kinematics/inverse_kinematics",
            "InverseKinematics",
            {
                "target_arm": self._service_arm_id(side, both=False, zero_based=True),
                "target_pose": pose_matrix,
                "ref_joints": references,
                "target_xyzabc": xyzabc,
                "use_nsp": bool(use_nsp),
                "nsp_type": int(nsp_type),
                "nsp_params": params,
                "nsp_angle": float(nsp_angle_deg),
            },
            timeout_s,
        )

    def _call_f1_service(
        self,
        service_name: str,
        service_type_name: str,
        fields: Mapping[str, Any],
        timeout_s: float,
    ) -> Any:
        self._require_connected()
        if timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0")
        try:
            service_module = importlib.import_module("f1_msgs.srv")
            service_type = getattr(service_module, service_type_name)
        except (ImportError, AttributeError) as exc:
            raise F1DependencyError(
                f"f1_msgs.srv.{service_type_name} is unavailable; source the F1 workspace"
            ) from exc
        client_key = f"{service_name}:{service_type_name}"
        client = self._service_clients.get(client_key)
        if client is None:
            client = self._node.create_client(service_type, service_name)
            self._service_clients[client_key] = client
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise F1TimeoutError(f"service unavailable: {service_name}")
        request = service_type.Request()
        for name, value in fields.items():
            setattr(request, name, value)
        future = client.call_async(request)
        completed = threading.Event()
        future.add_done_callback(lambda _: completed.set())
        if not completed.wait(timeout_s):
            try:
                future.cancel()
            except Exception:
                pass
            raise F1TimeoutError(f"service response timed out: {service_name}")
        exception = future.exception()
        if exception is not None:
            raise F1RobotError(f"service {service_name} failed: {exception}") from exception
        return future.result()

    @staticmethod
    def _service_arm_id(side: str, *, both: bool, zero_based: bool) -> int:
        value = str(side).lower()
        if zero_based:
            mapping = {"left": 0, "right": 1}
        else:
            mapping = {"left": 1, "right": 2}
            if both:
                mapping["both"] = 3
        if value not in mapping:
            expected = "left/right/both" if both else "left/right"
            raise ValueError(f"target_arm must be {expected}")
        return mapping[value]

    def hold_position(self, *, include_head_body: bool = False) -> None:
        """Re-command the latest arm/gripper positions.

        Head/body are excluded by default because the v1.5 document routes
        them through a high-rate, finely interpolated UDP protocol.
        """

        state = self.get_state(require_complete=True)
        self.set_arm_joints(left=state.left_arm, right=state.right_arm)
        if state.left_gripper is not None:
            self.set_gripper("left", state.left_gripper)
        if state.right_gripper is not None:
            self.set_gripper("right", state.right_gripper)
        if include_head_body:
            self.set_head_body_joints(head=state.head, body=state.body)

    def execute_action(self, action: F1Action | Mapping[str, Any] | Any) -> None:
        """Execute an F1 action or the grouped shape used by the G2 scripts.

        G2-style aliases ``waist``, ``left_effector`` and ``right_effector``
        are accepted.  Nested ``values=[[...]]`` containers are unwrapped.
        Timestamps and trajectory timing in a G2 Action are intentionally not
        used because the F1 topic contract has no corresponding fields.
        """

        if not isinstance(action, F1Action):
            action = self._coerce_action(action)
        if action.left_arm is not None or action.right_arm is not None:
            self.set_arm_joints(left=action.left_arm, right=action.right_arm, unit=action.unit)
        if action.head is not None or action.body is not None:
            self.set_head_body_joints(head=action.head, body=action.body, unit=action.unit)
        if action.left_gripper is not None:
            self.set_gripper("left", action.left_gripper, normalized=action.gripper_normalized)
        if action.right_gripper is not None:
            self.set_gripper("right", action.right_gripper, normalized=action.gripper_normalized)

    @classmethod
    def _coerce_action(cls, source: Any) -> F1Action:
        def field_value(name: str, default: Any = None) -> Any:
            if isinstance(source, Mapping):
                return source.get(name, default)
            return getattr(source, name, default)

        def unwrap(value: Any) -> Any:
            if isinstance(value, Mapping) and "values" in value:
                value = value["values"]
            elif hasattr(value, "values") and not isinstance(value, (str, bytes)):
                candidate = getattr(value, "values")
                value = candidate() if callable(candidate) else candidate
            while (
                isinstance(value, Sequence)
                and not isinstance(value, (str, bytes))
                and len(value) == 1
                and isinstance(value[0], Sequence)
                and not isinstance(value[0], (str, bytes))
            ):
                value = value[0]
            return value

        def scalar(value: Any) -> float | None:
            value = unwrap(value)
            if value is None:
                return None
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                if len(value) != 1:
                    raise ValueError("effector action must contain exactly one value")
                value = value[0]
            return float(value)

        left_arm = unwrap(field_value("left_arm"))
        right_arm = unwrap(field_value("right_arm"))
        head = unwrap(field_value("head"))
        body = unwrap(field_value("body", field_value("waist")))
        left_gripper = field_value("left_gripper")
        if left_gripper is None:
            left_gripper = field_value("left_effector")
        right_gripper = field_value("right_gripper")
        if right_gripper is None:
            right_gripper = field_value("right_effector")
        if all(
            value is None
            for value in (left_arm, right_arm, head, body, left_gripper, right_gripper)
        ):
            raise TypeError("action has no recognized F1/G2 control fields")
        return F1Action(
            left_arm=left_arm,
            right_arm=right_arm,
            head=head,
            body=body,
            left_gripper=scalar(left_gripper),
            right_gripper=scalar(right_gripper),
            unit=str(field_value("unit", "rad")),
            gripper_normalized=bool(field_value("gripper_normalized", True)),
        )

    def _check_joint_limits(self, names: Sequence[str], values_deg: Sequence[float]) -> None:
        if len(names) != len(values_deg):
            raise ValueError("joint names and positions length mismatch")
        for name, value in zip(names, values_deg, strict=True):
            if not math.isfinite(value):
                raise F1SafetyError(f"{name} target is not finite")
            limits = self.config.joint_limits_deg.get(name)
            if limits is None:
                continue
            lower, upper = limits
            if not lower <= value <= upper:
                raise F1SafetyError(
                    f"{name} target {value:.6f} deg exceeds configured limit [{lower}, {upper}]"
                )

    def _publish_joint_command(self, names: Sequence[str], positions_deg: Sequence[float]) -> None:
        self._require_connected()
        message = self._new_joint_message(names, positions_deg)
        self._publishers["joints"].publish(message)

    def _new_joint_message(self, names: Sequence[str], positions: Sequence[float]) -> Any:
        message = self._ros["JointState"]()
        message.header.stamp = self._node.get_clock().now().to_msg()
        message.header.frame_id = self.config.frame_id
        message.name = list(names)
        message.position = [float(value) for value in positions]
        message.velocity = []
        message.effort = []
        return message

    def _send_udp_joint_command(self, names: Sequence[str], positions_deg: Sequence[float]) -> None:
        self._require_connected()
        if self._udp_socket is None:
            raise F1NotConnectedError("UDP transport is not initialized")
        for name, angle in zip(names, positions_deg, strict=True):
            motor_id = UDP_MOTOR_IDS[name]
            packet = self.pack_udp_command(self._udp_sequence, motor_id, angle)
            self._udp_socket.sendto(packet, (self.config.udp_host, self.config.udp_port))
            self._udp_sequence = 1 if self._udp_sequence >= 0xFFFFFFFF else self._udp_sequence + 1

    @staticmethod
    def pack_udp_command(seq: int, motor_id: int, target_angle_deg: float) -> bytes:
        if not 0 <= int(seq) <= 0xFFFFFFFF:
            raise ValueError("seq must fit uint32")
        if not 0 <= int(motor_id) <= 7:
            raise ValueError("motor_id must be in [0, 7]")
        angle = float(target_angle_deg)
        if not math.isfinite(angle):
            raise ValueError("target_angle_deg must be finite")
        return struct.pack(UDP_PACKET_FORMAT, int(seq), int(motor_id), angle, 0.0, 0.0, 0)

    @staticmethod
    def _validate_side(side: str) -> str:
        normalized = str(side).lower()
        if normalized not in {"left", "right"}:
            raise ValueError("side must be 'left' or 'right'")
        return normalized

    def _require_connected(self) -> None:
        if not self.connected:
            raise F1NotConnectedError("F1Robot is not connected")


def _offline_check() -> int:
    robot = F1Robot(auto_connect=False)
    packet = robot.pack_udp_command(1, 0, 1.25)
    starts = [0.0, -5.0]
    targets = [0.002, -5.001]
    waypoints = robot._interpolation_waypoints(starts, targets, 0.001)
    assert len(packet) == struct.calcsize(UDP_PACKET_FORMAT) == 21
    assert len(waypoints) == 2
    robot._check_joint_limits(["head_j1", "body_j4"], [0.0, -5.0])
    print("F1 offline check passed")
    print(f"  ROS imports deferred: yes")
    print(f"  configured joint limits: {len(robot.config.joint_limits_deg)}")
    print(f"  UDP packet size: {len(packet)} bytes")
    print(f"  camera topics: {len(CAMERA_NAMES)} color streams")
    return 0


def _monitor(args: argparse.Namespace) -> int:
    config = F1RobotConfig(
        camera_transport=args.camera_transport,
        decode_images=not args.no_decode,
        subscribe_depth=args.depth,
        head_body_transport=args.head_body_transport,
    )
    with F1Robot(config) as robot:
        observation = robot.get_observation(
            timeout_s=args.timeout,
            require_cameras=not args.no_cameras,
            require_depth=args.depth,
            require_grippers=not args.no_grippers,
            max_age_s=None,
        )
        state = observation.states
        print(
            f"state: arm={len(state.arm_joint_states)} head={len(state.head)} "
            f"body={len(state.body)} gripper={state.gripper_states}"
        )
        for name in CAMERA_NAMES:
            frame = observation.images.frames.get(name)
            if frame is None:
                print(f"camera {name}: missing")
            else:
                shape = getattr(frame.image, "shape", None)
                print(
                    f"camera {name}: stamp_ns={frame.stamp_ns} encoding={frame.encoding} "
                    f"shape={shape} encoded_bytes={len(frame.encoded or b'')}"
                )
        if args.depth:
            for name in CAMERA_NAMES:
                frame = observation.images.depth_frames[name]
                print(
                    f"depth {name}: stamp_ns={frame.stamp_ns} encoding={frame.encoding} "
                    f"shape={getattr(frame.image, 'shape', None)}"
                )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="F1 robot ROS 2/UDP communication wrapper")
    subparsers = parser.add_subparsers(dest="command")
    subparsers.add_parser("offline-check", help="validate pure-Python protocol logic")
    monitor = subparsers.add_parser("monitor", help="read one state/camera observation (no control)")
    monitor.add_argument("--timeout", type=float, default=10.0)
    monitor.add_argument("--camera-transport", choices=("compressed", "raw"), default="compressed")
    monitor.add_argument("--head-body-transport", choices=("udp", "ros"), default="udp")
    monitor.add_argument("--no-decode", action="store_true")
    monitor.add_argument("--no-cameras", action="store_true")
    monitor.add_argument("--no-grippers", action="store_true")
    monitor.add_argument("--depth", action="store_true")
    args = parser.parse_args(argv)
    if args.command in (None, "offline-check"):
        return _offline_check()
    if args.command == "monitor":
        return _monitor(args)
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
