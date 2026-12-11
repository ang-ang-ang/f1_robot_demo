# F1Robot 通信与使用说明

实现文件：[f1_robot.py](../f1_robot.py)。它把 F1 的 ROS 2 topic、service 和头/躯干 UDP 接口封装为一个 `F1Robot` 类，并提供接近现有 G2 `observation/action` 的字段。

## 1. 当前完成范围

- 读取双臂、头、躯干和灵巧手关节状态；
- 读取左右夹爪状态；
- 读取左右 TCP 位姿和双臂关节扰动力；
- 读取头部、左腕、右腕三路彩色相机（压缩或 raw）；
- 可选读取三路 raw 深度图；
- 输出单臂/双臂 7 轴关节控制；
- 输出头/躯干细粒度插值控制（默认 UDP，兼容 ROS topic）；
- 控制普通夹爪和 6 自由度灵巧手；
- 控制左右臂 TCP 位姿及 NSP 参数；
- 调用拖动模式、运动模式、阻抗类型、FK、IK service；
- 触发配置好的全身位姿和升降装置。

底盘没有封装，因为 PDF 只列出了 topic 名，明确要求参考另一份供应商文档，缺少消息定义和控制语义。没有消息契约时猜测实现会有真机风险。

## 2. 单位约定

类的默认公共接口使用：

- 关节：弧度；
- TCP：米 + 弧度；
- 夹爪/灵巧手：`0.0..1.0`；
- `F1RobotState.left_arm/right_arm/head/body`：弧度；
- `F1RobotState.left_tcp/right_tcp`：米 + 弧度。

F1 原生接口使用度、mm 和 `0..100`。需要原生单位时，关节命令传 `unit="deg"`，TCP 传 `unit="native"`，夹爪/灵巧手传 `normalized=False`。状态的完整原生关节值保留在 `state.position_deg`。

## 3. 机器人端准备

在 F1 主机上：

```bash
/home/user/workspace/start_all.sh
```

然后进入包含 `rclpy`、`sensor_msgs`、`control_msgs` 和 `f1_msgs` 的 F1 ROS 2 环境。PDF 没有给出唯一的 `setup.bash` 路径，需按机器人实际安装目录 source。先做只读检查：

```bash
ros2 topic list
ros2 topic type /hal/joint_states
ros2 topic hz /hal/joint_states
ros2 topic type /camera/head/color/image_raw/compressed
ros2 topic echo /hal/joint_states --once
```

若控制程序不在机器人本机，还要确保两端 ROS Domain ID、DDS 实现、网段和防火墙一致。注意：文档的 UDP 默认目标是回环地址 `127.0.0.1`，所以头/躯干 UDP 控制默认要求脚本运行在 F1 主机；远程运行时必须先向厂家确认 UDP 是否允许绑定非回环地址，再修改 `udp_host`。

## 4. 离线检查（当前无真机即可运行）

仓库当前机器没有 ROS 2 Python 包，因此设计为延迟导入。以下命令不会连接机器人，也不会发控制：

```bash
python3 f1_robot.py offline-check
python3 -m unittest discover -s tests -p 'test_f1_robot.py' -v
```

### 虚拟 ROS 2 节点端到端测试

虚拟测试由两个独立通信端组成：虚拟驱动默认监听 `127.0.0.1:25001`，SDK 测试端默认绑定 `127.0.0.1:25002`，通过 TCP JSON-lines 协议传递 ROS 形状的消息。两个终端都会实时打印发送/接收方向、topic、ROS 类型、时间戳、frame ID、关节名称和具体数值。

终端 A 启动虚拟 F1 驱动：

```bash
cd /home/test/software/test_corobot
python3 f1_virtual_robot_server.py --port 25001
```

终端 B 启动 SDK 测试客户端：

```bash
cd /home/test/software/test_corobot
python3 f1_robot_offline_ros_test.py \
  --local-port 25002 \
  --port 25001
```

客户端使用一个由 TCP transport 支撑的最小 `rclpy` facade，让真正的 `F1Robot` 通过正常的 `create_publisher/create_subscription` 路径通信；它不会直接调用 `F1Robot` 的内部 callback。服务端收到命令后校验字段、返回 ACK，再发布模拟执行后的状态。

测试内容包括：

- 虚拟驱动分两条 `/hal/joint_states` 消息发布双臂与头/躯干，检查 SDK 按名称合并；
- 发布左右夹爪状态及头、左腕、右腕三路 `CompressedImage`；
- 检查 `get_observation()` 的关节维度、度到弧度转换、夹爪归一化、图像数据及元信息；
- 检查双臂 14 轴和单臂完整 7 轴 `JointState` 命令；
- 检查连接握手、发布/订阅 topic 和消息类型是否正常建立；
- 检查状态与命令时间戳非零、`frame_id`、关节名称顺序、角度单位和空 `velocity/effort`；
- 检查左右 `GripperCommand` 的 topic、`position` 和 `max_effort`；
- 检查 6 轴不完整手臂命令和超范围夹爪命令在发布前被拒绝；
- 虚拟驱动回传执行后的关节/夹爪状态，再通过 `get_observation()` 核对闭环结果。

测试客户端只生成原始 JSON，不在测试过程中生成 Markdown：

```text
test_outputs/f1_offline_ros_test/f1_offline_ros_test_result.json
```

测试结束后再用独立报告生成器读取 JSON：

```bash
python3 f1_robot_offline_report.py \
  test_outputs/f1_offline_ros_test/f1_offline_ros_test_result.json
```

生成：

```text
test_outputs/f1_offline_ros_test/f1_offline_ros_test_result.md
```

JSON 内的 `test_plan` 是运行前定义的完整测试点清单；`results` 是实际执行结果。报告将二者分开显示，因此测试提前中止时也能看到哪些项目没有执行。自定义文件位置示例：

```bash
python3 f1_robot_offline_ros_test.py \
  --local-port 25002 \
  --port 25001 \
  --result-json /tmp/f1_result.json

python3 f1_robot_offline_report.py \
  /tmp/f1_result.json \
  --output /tmp/f1_report.md
```

`--step-delay` 控制各命令阶段的停顿时间，默认 `0.4` 秒，便于观察实时输出；自动化测试可以设置为 `0`。服务端的 `--publish-interval` 控制反馈消息间隔。

该测试验证 Python 层的 topic、消息类型与字段契约，不模拟 DDS 序列化、真实 QoS 协商、网络丢包、设备调度、相机 JPEG 解码或机器人动力学。这些仍需要真机 ROS 2 集成测试。

## 5. 只读通信检查

连接真机后，先关闭图像解码，仅检查 ROS 消息是否到达：

```bash
python3 f1_robot.py monitor --timeout 15 --no-decode
```

这会等待完整的 14 臂关节、3 头关节、5 躯干关节、双夹爪和三路彩色图，不发送任何控制。若机器人没有安装普通夹爪状态节点：

```bash
python3 f1_robot.py monitor --timeout 15 --no-decode --no-grippers
```

若只检查关节：

```bash
python3 f1_robot.py monitor --timeout 15 --no-decode --no-cameras --no-grippers
```

要解码图片，需要安装与 ROS 2 Python 环境兼容的 NumPy/OpenCV。解码后彩色图统一为 OpenCV BGR 数组：

```bash
python3 f1_robot.py monitor --timeout 15
```

## 6. Python API

### 获取状态与三路图片

```python
from f1_robot import F1Robot, F1RobotConfig

config = F1RobotConfig(
    camera_transport="compressed",
    decode_images=True,
    subscribe_depth=False,
    head_body_transport="udp",
)

with F1Robot(config) as robot:
    obs = robot.get_observation(timeout_s=10.0, require_depth=False)

    # 与 G2 类似的便利字段，单位为弧度/归一化值
    print(obs.states.arm_joint_states)     # 左 7 + 右 7
    print(obs.states.head_joint_states)    # 3
    print(obs.states.waist_joint_states)   # F1 body_j1..j5
    print(obs.states.gripper_states)       # 左、右，0..1

    # 与 G2 一样，三个便利字段直接是图像数组
    head_bgr = obs.images.head
    left_wrist_bgr = obs.images.hand_left
    right_wrist_bgr = obs.images.hand_right

    # 时间戳、frame_id、编码等元信息保留在 frames 中
    head_frame = obs.images.frames["head"]
    print(head_frame.stamp_ns, head_frame.encoding)
```

当 `decode_images=False` 时，`obs.images.head/hand_left/hand_right` 直接是压缩字节；完整帧也可从 `obs.images.frames` 取得，不需要 NumPy/OpenCV。

### 双臂与夹爪

```python
with F1Robot() as robot:
    state = robot.get_state(timeout_s=5.0)

    # 安全的保持指令：每条手臂始终给齐 7 个值
    robot.set_arm_joints(left=state.left_arm, right=state.right_arm)

    robot.open_gripper("left")
    robot.close_gripper("right", max_effort=10.0)
    robot.set_gripper("left", 0.35)  # 归一化；F1 原生值为 35
```

`set_arm_joints()` 会在发布前检查值长、NaN/Inf 和保守关节限位；超限会抛出 `F1SafetyError`，不会发送。

### G2 风格的组合 Action

```python
from f1_robot import F1Action, F1Robot

with F1Robot() as robot:
    state = robot.get_state(timeout_s=5.0)
    action = F1Action(
        left_arm=state.left_arm,
        right_arm=state.right_arm,
        left_gripper=0.0,
        right_gripper=0.0,
    )
    robot.execute_action(action)
```

也可以传同名字段的字典。`execute_action()` 还兼容现有 G2 脚本使用的嵌套字段形状，包括 `left_arm/right_arm.values=[[...]]`、`head=[[...]]`、`waist.values=[[...]]` 和 `left_effector/right_effector=[[...]]`；G2 的时间戳与轨迹参考时间会被忽略，因为 F1 topic 没有对应字段。F1 原生单位契约仍由此类统一转换和校验。

### 头部/躯干

```python
import math
from f1_robot import F1Robot

with F1Robot() as robot:
    # 先收到新鲜的 /hal/joint_states，才能开始插值
    robot.get_state(timeout_s=5.0)
    robot.set_head_joints([math.radians(1.0), 0.0, 0.0])
```

默认依据 PDF v1.5 使用 UDP，并按 1000 Hz、最大每步 0.001° 插值。调用是同步的，大角度运动会按该安全速度持续较长时间。若经厂家确认目标固件仍使用 3.3 的 ROS topic：

```python
config = F1RobotConfig(head_body_transport="ros")
robot = F1Robot(config)
```

无当前状态、状态过期或目标超限时不会发送。

### TCP、灵巧手及其他 topic

```python
# TCP 默认单位：m + rad
robot.move_tcp("left", [0.303, 0.291, 0.255, -1.658, 0.192, -1.501])

# 拇指、食指、中指、无名指、小指、拇指摆动，均为 0..1
robot.set_dexterous_hand("right", [0.8, 0.9, 0.9, 0.9, 0.9, 0.3])

robot.set_whole_body_pose(1)
robot.move_waist_lift(up=True)
```

### Service

```python
response = robot.set_drag_mode("left", drag_type=1, duration_ms=0)
response = robot.set_drag_mode("left", drag_type=0)  # 退出拖动
response = robot.set_control_mode("both", mode=1)    # 位置模式

fk = robot.forward_kinematics("left", state.left_arm, compute_nsp=True)
ik = robot.inverse_kinematics(
    "left",
    state.left_arm,
    target_xyzabc=[0.381, 0.098, 0.1745, -1.553, 0.0, -2.094],
)
if not ik.success or ik.is_out_range or ik.is_joint_exceeded or any(ik.is_singular):
    raise RuntimeError(f"IK rejected: {ik.message}")
```

Service 返回原始 ROS response，尤其 IK/FK 仍为原生 mm/度，便于完整检查厂家提供的可达、奇异和限位标志。使用外部 executor 时配置 `start_spin_thread=False`，但调用 service 期间外部 executor 必须持续 spin。

## 7. 首次真机联调顺序

1. 急停可用，机器人周围净空，首次测试人员能够直接断电/急停。
2. 执行厂家启动脚本，只运行 `monitor --no-decode`，核对所有关节名称、顺序和角度。
3. 核对 `motor_ctl.log` 与实际固件限位；将确认值写入 `F1RobotConfig(joint_limits_deg=...)`。
4. 开启图像解码，逐路核对时间戳、分辨率、颜色顺序；再启用深度图。
5. 只发送当前双臂位置（hold），确认无动作、无报错。
6. 普通夹爪先从当前值做极小变化，确认 `0=开、100=闭` 和 `max_effort` 的实际效果。
7. 单个手臂关节做小角度测试，但仍给齐该臂 7 个值；运动后回到已验证位置。
8. 头/躯干先核对 UDP 目标地址和固件版本，再以很小角度目标测试插值。
9. TCP/IK 最后测试；发送 IK 结果前必须检查 success、可达、奇异和关节超限字段。

## 8. 尚待真机确认

- `/hal/joint_states` 是一个包含全部关节的消息，还是多个消息分批发布；类已支持合并两种形式。
- 相机实际 QoS、帧率、分辨率及 compressed `format` 字符串。
- 三份手臂限位数据中哪一份与目标固件完全一致。
- 头/躯干最终采用 UDP 还是仍保留 ROS topic，以及 UDP 是否只监听回环地址。
- 普通夹爪与灵巧手是否在同一台硬件上同时存在。
- 头/腕深度图实际编码（预计 `16UC1`）及深度尺度。
- TCP 欧拉角的精确定义/旋转次序；PDF 只在 FK `xyzabc` 中提到 XYZ 欧拉角顺序。
- ROS topic 和 service 的实际 QoS、发布频率、失败反馈与动作完成语义。当前控制 topic 是 fire-and-forget，完成状态需通过状态反馈判断。

这些事项不会阻止离线开发，但在确认前不应直接运行大范围动作。
