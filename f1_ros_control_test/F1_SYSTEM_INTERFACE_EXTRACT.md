# F1 系统接口摘要（依据外发文档 v1.5）

来源：`F1系统接口清单【外发版本】-0818.pdf`，37 页，文档版本 v1.5（2026-06-26）。本摘要是开发时使用的可检索版本，不替代厂家原始文档。

## 单位和关节

- ROS 2 `JointState.position` 中 F1 关节角使用**度**，不是 ROS 常见的弧度。
- 手臂：左、右各 7 轴，名称分别为 `arm_l_j1..j7`、`arm_r_j1..j7`。
- 头部：`head_j1..j3`，依次是 yaw、pitch、roll。
- 躯干：`body_j1..j5`，依次包含腰 yaw、腰 roll、腰 pitch、膝和脚踝。
- 灵巧手：每侧 6 个值（拇指、食指、中指、无名指、小指弯曲及拇指摆动），范围 `0..100`。
- 夹爪：范围 `0..100`；`0` 完全张开，`100` 闭合。
- TCP：平移为 mm，欧拉角为度。

文档中的手臂限位有矛盾：第一节、电机报错示例和 IK 返回值出现了三组不同数据。本实现默认取三者的保守交集：

| 轴 | 默认限制（度） |
|---|---:|
| J1 | `[-170, 170]` |
| J2 | `[-94, 120]` |
| J3 | `[-170, 170]` |
| J4 | `[-140, 55]` |
| J5 | `[-170, 170]` |
| J6 | `[-60, 60]` |
| J7 | `[-90, 90]` |

头/躯干文档限位：`head_j1 [-40,40]`、`head_j2 [-25,25]`、`head_j3 [-15,15]`、`body_j1 [-130,130]`、`body_j2 [-10,10]`、`body_j3 [-70,0]`、`body_j4 [-55,0]`、`body_j5 [-30,0]`，单位均为度。

## Topic

| 方向 | Topic | 类型 | 用途 |
|---|---|---|---|
| 控制端→F1 | `/motion_ctl/joint_ctl` | `sensor_msgs/msg/JointState` | 手臂、灵巧手控制；旧版也用于头/躯干 |
| F1→控制端 | `/hal/joint_states` | `sensor_msgs/msg/JointState` | 手臂、头、躯干、灵巧手状态 |
| 控制端→F1 | `/motion_ctl/left_arm/tcp_pos_ctl` | `sensor_msgs/msg/JointState` | 左臂 TCP 控制 |
| 控制端→F1 | `/motion_ctl/right_arm/tcp_pos_ctl` | `sensor_msgs/msg/JointState` | 右臂 TCP 控制 |
| F1→控制端 | `/state/left_arm/tcp_pos` | `sensor_msgs/msg/JointState` | 左臂 TCP 状态 |
| F1→控制端 | `/state/right_arm/tcp_pos` | `sensor_msgs/msg/JointState` | 右臂 TCP 状态 |
| F1→控制端 | `/state/left_arm/joint_force` | `sensor_msgs/msg/JointState` | 左臂 7 轴扰动力（N·m） |
| F1→控制端 | `/state/right_arm/joint_force` | `sensor_msgs/msg/JointState` | 右臂 7 轴扰动力（N·m） |
| 控制端→F1 | `/motion_ctl/gripper/left` | `control_msgs/msg/GripperCommand` | 左夹爪 |
| 控制端→F1 | `/motion_ctl/gripper/right` | `control_msgs/msg/GripperCommand` | 右夹爪 |
| F1→控制端 | `/motion_ctl/gripper/left/state` | `sensor_msgs/msg/JointState` | 左夹爪状态 |
| F1→控制端 | `/motion_ctl/gripper/right/state` | `sensor_msgs/msg/JointState` | 右夹爪状态 |
| 控制端→F1 | `/motion_ctl/whole_ctl` | `std_msgs/msg/Int32` | 配置文件中的全身位姿 ID |
| 控制端→F1 | `/control/waist/updown` | `std_msgs/msg/Bool` | 升降装置，true 上升、false 下降 |

手臂控制时，每条被控制的手臂必须一次给齐 7 个关节。头/躯干不能发生大步长跳变；文档测试参数为 1000 Hz、每步 0.001°。

## 三路相机

| 相机 | 压缩彩色图 | Raw 彩色图 | 深度图 |
|---|---|---|---|
| 头部 | `/camera/head/color/image_raw/compressed` | `/camera/head/color/image_raw` | `/camera/head/depth/image_raw` |
| 左腕 | `/camera/left_wrist/color/image_raw/compressed` | `/camera/left_wrist/color/image_raw` | `/camera/left_wrist/depth/image_rect_raw` |
| 右腕 | `/camera/right_wrist/color/image_raw/compressed` | `/camera/right_wrist/color/image_raw` | `/camera/right_wrist/depth/image_rect_raw` |

压缩彩色图类型是 `sensor_msgs/msg/CompressedImage`；raw 彩色图和 raw 深度图为 `sensor_msgs/msg/Image`。文档也列出了 `compressedDepth` topic，但没有明确给出插件和编码契约，当前类选择订阅 raw 深度图。

## 头部/躯干 UDP

文档 v1.2 说明 UDP 替代 3.3 的 ROS 头/躯干控制。目标为 `127.0.0.1:50001`，小端包格式是 `<I B f f f I`：

1. `uint32 seq`
2. `uint8 motor_id`，0..7 对应 `head_j1..j3, body_j1..j5`
3. `float32 target_angle`，度
4. `float32 velocity = 0`
5. `float32 acceleration = 0`
6. `uint32 crc = 0`

状态仍从 `/hal/joint_states` 获取。

## Service

| Service | 类型 | 用途 |
|---|---|---|
| `/motor_ctl/set_drag_mode` | `f1_msgs/srv/SetDragMode` | 拖动模式 |
| `/motor_ctl/set_control_mode` | `f1_msgs/srv/SetControlMode` | 位置/扭矩模式 |
| `/motor_ctl/set_impedance_type` | `f1_msgs/srv/SetImpedanceType` | 关节/坐标/力控阻抗 |
| `/kinematics/forward_kinematics` | `f1_msgs/srv/ForwardKinematics` | FK，可计算 NSP |
| `/kinematics/inverse_kinematics` | `f1_msgs/srv/InverseKinematics` | IK 和可达/奇异/限位状态 |

## 启动信息

机器人端以 `user` 用户执行 `/home/user/workspace/start_all.sh`。文档称该脚本会启动电机控制、夹爪、头部相机和两个腕部相机节点。夹爪不可控时检查 `can0/can1` 是否为 UP；厂家日志位于 `/home/user/workspace/logs2/motor_ctl.log`。
