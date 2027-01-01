# 四轮差速机器人视觉对准与吸取 · A + B1

在发放的 Gazebo 场地中，用 ROS 2 控制底盘和四关节机械臂。YOLO11n 识别食品、工具、仪器和药品，RGB-D 相机提供深度，底盘根据目标相对位置调整朝向和距离。可按一次键完成自动选面、避障接近和视觉微调，抓取与抬升分别由操作者执行。

## 资源与开发说明

基于发放的 training_ws，使用 ROS 2 Jazzy、Gazebo Harmonic、ros2_control、gz_ros2_control、diff_drive_controller、joint_trajectory_controller、teleop_twist_keyboard、TF2、OpenCV、PyTorch 和 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)。模型与依赖的许可说明见 [NOTICE](NOTICE)、[LICENSE](LICENSE) 与 [Ultralytics 许可说明](https://www.ultralytics.com/license)。

使用 ChatGPT / Codex 辅助方案设计、代码、参数计算、离线测试、排错及文档整理。原始环境安装、数据采集、模型训练及工具箱抓取演示由本人在仿真环境执行。

**第一次运行**先完成[环境与构建](#build)。已有环境推荐使用下方[完整演示入口](#guide)，也可直接选下面的一项，每次只启动一套仿真。整体链路见[系统架构与数据流](#architecture)。

现场演示 3 号仪器箱可直接按[B1 操作说明](#b1-正式演示与-3-号仪器箱实测)启动 V5n，展示自主选面和停车后的六帧复核。

| 任务 | 终端 1 的启动命令 | 观察内容 |
| --- | --- | --- |
| [A2 键盘遥控](#drive) | `ros2 launch training_control control.launch.py` | 四轮反馈、里程计、主动及超时停车 |
| [手动偏移与避障复位](#return-home) | `ros2 launch training_control control.launch.py sensors:=true spawn:=pickup` | 记住车位，手动开走，按 r 绕障返回并恢复朝向 |
| [按编号初始化与自动选面对准](#return-pickup) | `python3 tools/b1.py` | 输入 1～8 选择初始车位，终端 2 手动制造偏差，按 r 选面并对准 |
| [A3 / A4 固定抓取](#arm) | `ros2 launch training_control control.launch.py spawn:=pickup` | 轨迹结果、密封状态和离地画面 |
| [B1 视觉对准](#vision) | `ros2 launch training_vision vision.launch.py` | 先激活视觉环境，手动制造偏差，再启动对准 |
| [B1.1 数据与训练](#train) | 从提交的数据包恢复训练数据 | 无需重新训练即可演示 |

## 考核验收与提交材料

本仓库收录 A+B1 机器人仿真的最终源码、配置和训练证据。2026-12-30 的验收记录如下；各次实测数据分别保留，不将不同轮次混合计算。

| 考核项 | 验收结果 |
| --- | --- |
| A2 底盘驾驶 | 主动停车后四轮零速；超时停车 PASS，仿真停车时间 0.610 s |
| A3 四关节轨迹 | 接近和抬升均 SUCCEEDED，四关节误差在 0.03 rad 容差内 |
| A4 定点抓取 | 工具箱 cargo_1 抬升离地并保持密封，吸附后及抬升后间隙均 7.02 mm |
| B1 视觉对准 | 3 号仪器箱 cargo_2 自主选面对准、停车后连续 6 帧通过，末次前后 +1.4 cm、横向 −1.2 cm |
| B1 补充抓取 | 仪器箱抓取并抬升，复核 sealed: true，间隙 7.02 mm |

- [12 页机器人仿真验收报告](materials/acceptance-report.pdf)
- [B1 模型训练与实验材料](materials/B1/README.md)
- [V5 数据扩充与盲测](training_records/b1_v5/README.md)
- [V5n 正式演示权重](src/training_vision/models/b1_v5n.pt)（SHA-256：`sha256sum -c training_records/b1_v5/model.sha256`）

仿真演示视频待录制后补充；A5、A6 与方向答辩属于现场考核，本仓库不声称已通过这些现场评分项。

<a id="guide"></a>
## 从一条命令开始完整演示

每个阶段只用一个终端。Gazebo 在后台运行，驾驶、反馈和验收结果都在当前阶段的终端显示。可以按下表分别打开窗口保留各阶段结果，也可以按顺序复用同一个窗口。退出当前阶段、等命令行返回后，再启动下一项。

每个新终端先加载工作区，然后执行表中对应的一条命令。

```bash
cd /path/to/ROS2-training &&
source /opt/ros/jazzy/setup.bash &&
source install/setup.bash
```

| 终端 | 阶段 | 启动命令 | 同一终端内的操作和验收 |
| --- | --- | --- | --- |
| 1 | A2 底盘 | `python3 tools/demo.py a2` | 输入 `d` 回车，键盘驾驶。看四轮反馈和里程计，按 `k` 主动停车。轻点 `i` 松手，看超时停车 PASS。按 Ctrl+C 退出驾驶。 |
| 2 | A3 轨迹 | `python3 tools/demo.py a3` | 输入 `a` 回车执行空载接近，核对轨迹结果和四关节反馈。输入 `l` 回车执行空载抬升。Gazebo 保持运行，观察姿态后在终端 2 按回车结束 A3。 |
| 3 | A4 抓取 | `python3 tools/demo.py a4` | 输入 `g` 回车抓取。核对箱号、密封和间隙后，单独输入 `l` 回车抬升。`v` 回车复核密封，在 Gazebo 观察离地。 |
| 4 | B1 对准 | `python3 tools/demo.py b1` | 选工位，输入 `r` 回车开始驾驶。手动制造偏差，按 `k` 停稳，再按一次 `r` 自主对准。六帧通过后可输入 `g` 回车抓取、`l` 回车抬升、`v` 回车复核，也可输入 `q` 回车结束。 |

阶段完成、Gazebo 退出后，当前终端会显示“下一步”、目标终端编号和一条完整启动命令。按提示从 A2 进入 A3、A4，再到 B1。B1 六帧对准通过后，输入 `q` 回车会显示“B1 演示结束”。阶段中途也可用 `q` 退出。启动失败时终端会给出仿真日志路径。

### 阅读代码的顺序

- `tools/demo.py`、`tools/demo_steps.py`、`tools/demo_observe.py`：演示阶段、终端分工、可复制的命令和只读观察窗口。
- `tools/drive_monitor.py`、`src/training_control/config/controllers.yaml`：四轮反馈、里程计及超时停车。
- `src/training_vision/scripts/detect_cargo.py`、`locate_cargo.py`：YOLO 检测、同步深度、三维反投影和 TF 坐标转换。
- `src/training_vision/scripts/local_navigation.py`、`tools/pickup_faces.py`：雷达定位、占据栅格、A* 搜索、箱面选择、实际来路脱困及动态重规划。
- `tools/realign_tool.py`、`tools/return_pickup.py`：视觉闭环、六帧复核、各阶段的停车。
- `tools/arm_pose.py`、`tools/pickup.py`、`src/training_sim/src/suction_system.cpp`：关节轨迹、停稳判据、吸盘服务和密封条件。

## B1 正式演示与 3 号仪器箱实测

**正式演示默认使用 YOLO11n V5n，V4 留作备用。** 相机为 15 Hz，模型输入尺寸 640，置信度阈值 0.35，FP32。V5n 权重随视觉包安装，演示无需恢复数据集。首次使用请先完成[环境与构建](#build)。

### 3 号仪器箱现场演示

**终端 4 · B1**　结束上一阶段后运行。权重校验通过后，输入 `3` 回车选择仪器箱。

```bash
cd /path/to/ROS2-training &&
source /opt/ros/jazzy/setup.bash &&
source install/setup.bash &&
python3 tools/demo.py b1
```

在同一终端输入 `r` 回车启动驾驶。等“已记录车前箱顶位置”后用方向键制造偏差，按 `k` 停稳，再按一次 `r` 自主选面。观察现场规划和六帧复核。显示“仪器箱已对准，连续 6 帧通过，底盘已停稳”后，如需继续验证抓取，依菜单输入 `g`、`l`、`v`（每次回车并核对反馈）；也可输入 `q` 回车结束。

**2026-12-29 Gazebo 实测通过。** 操作者手动制造偏差后，小车自主选择仪器箱入口侧接近。切换到视觉微调时，车位误差为 9.6 cm，朝向误差为 +0.1°。最后一次打印的视觉误差为前后 +1.3 cm、横向 +0.3 cm。底盘停稳后连续 6 帧定位通过，从 1/6 到 6/6 的日志间隔约 0.31 秒。现场截图中仪器箱识别置信度为 0.93，预览为 15.2 FPS。本轮验收止于对准，抓取和抬升均未执行。[本轮原始 ROS 日志](training_records/b1_v5/gazebo_station3.log)

**备用 V4**　需要复现 V4 时，先退出上一套仿真，在 B1 终端改用下列命令。它直接选中 3 号工位，其余操作同上。仓库保留 V4 权重及相应复测记录。[自主脱困设计与 V4 复测记录](docs/b1_escape.md)

```bash
cd /path/to/ROS2-training &&
source /opt/ros/jazzy/setup.bash &&
source install/setup.bash &&
sha256sum -c training_records/b1_v4/model.sha256 &&
python3 tools/b1.py 3 --model src/training_vision/models/b1_v4.pt --guide
```

## 工程结构

| 路径 | 职责 |
| --- | --- |
| `src/training_sim` | 场地、地图、物资标签与吸盘插件 |
| `src/training_description` | 机器人、关节限位、RGB-D、雷达和 TF |
| `src/training_bringup` | 生成场地，启动 Gazebo、机器人和 ROS 桥接 |
| `src/training_control` | 四轮速度与四关节位置接口、三个控制器、抓取姿态 |
| `src/training_vision` | 模型、识别、三维定位、底盘对准 |
| `tools`、`tests` | 采集、恢复、操作辅助和离线测试 |
| `training_records/yolo11n` | 配置、原始数据压缩包、曲线、混淆矩阵、对准日志 |

发放模型的原始启动方式、场地尺寸和其他接口见[仿真底座说明](docs/original_sim.md)。单独运行底座不会加载本项目的三个控制器。

<a id="architecture"></a>
## 系统架构与数据流

下图对应最终提交版 ROS 2 Jazzy + Gazebo Harmonic 的运行链路。正式 B1 演示使用 V5n 全程识别；自主接近由传感器地图动态规划，接近并停稳后才启动目标三维定位和视觉微调。抓取与抬升由操作者单独确认，不是视觉成功后的自动动作。

```mermaid
flowchart TB
    SIM["Gazebo Harmonic<br/>场地、机器人、相机、雷达、吸盘"]
    SIM -->|RGB 图像| DET["detect_cargo<br/>YOLO11n V5n 检测"]
    SIM -->|深度图、相机内参| LOC["locate_cargo<br/>时间同步、深度反投影、TF 转换"]
    DET -->|/vision/detections| LOC
    DET -->|/vision/image| VIEW["实时识别预览"]
    SIM -->|雷达点云、深度图| MAP["return_home / local_navigation<br/>定位、障碍栅格与安全检查"]
    TF["robot_state_publisher<br/>机器人 TF"] --> LOC

    subgraph BASE["底盘控制 · A2 / B1"]
        KEY["teleop_twist_keyboard / 手动驾驶"]
        PLAN["pickup_faces / return_pickup<br/>自主选面、A* 接近与重规划"]
        ALIGN["realign_tool<br/>前后及横向误差、停车保护"]
        CMD["/diff_drive_controller/cmd_vel<br/>TwistStamped"]
        KEY --> CMD
        PLAN --> CMD
        ALIGN --> CMD
        PLAN -->|接近停稳后进入微调| ALIGN
    end

    MAP --> PLAN
    MAP --> ALIGN
    LOC -->|/vision/target_point| ALIGN
    CMD --> DIFF["diff_drive_controller<br/>轮速换算、0.5 秒超时停车"]
    DIFF -->|gz_ros2_control 四轮指令| SIM
    SIM -->|ros2_control 轮组及关节反馈| FB["/joint_states 和<br/>/diff_drive_controller/odom"]
    FB --> MAP
    FB --> ALIGN
    FB -->|/joint_states| TF

    subgraph ARM["机械臂与吸取 · A3 / A4"]
        CONFIRM["操作者确认目标、底盘停稳<br/>分别执行抓取、抬升"]
        POSE["arm_pose.py / pickup.py"]
        TRAJ["arm_controller<br/>FollowJointTrajectory"]
        SUCTION["吸盘服务 /suction/set"]
        CONFIRM --> POSE
        POSE --> TRAJ
        POSE --> SUCTION
    end
    ALIGN -.->|六帧复核通过| CONFIRM
    FB --> POSE
    TRAJ -->|gz_ros2_control 四关节指令| SIM
    SUCTION --> SIM
    SIM -->|/suction/sealed| POSE
```

- **A2：** 手动或自主控制节点择一发布速度指令，四轮反馈用于里程计，不能同时由多个控制节点争夺速度话题。
- **A3 / A4：** 关节轨迹结果、关节状态和吸盘密封反馈分别验证到位与抓取；间隙工具只用于仿真评估。
- **B1：** 检测框不是直接的车体坐标。定位节点匹配深度、相机内参与 TF 后发布底盘坐标系目标点；正式演示先按深度与雷达观测规划，再闭环微调并完成六帧复核。独立的普通局部对准入口 `align_cargo` 不在图示正式 B1 链路内，不具备完整避障规划能力。
- **训练与运行分离：** 数据采集与标注、模型训练和离线评估不参与在线底盘控制；演示默认读取 `b1_v5n.pt`，不使用物资仿真真值作导航或对准输入。

<a id="build"></a>
## A1 环境与构建

使用 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic 和 Python 3.12。先装好 Jazzy、colcon 和 rosdep。仅首次初始化 rosdep 时执行 `sudo rosdep init`。下文均使用 Bash，所有终端先进入含 `src/` 和本 README 的工作区根目录。首次构建用未激活虚拟环境的新终端。将示例中的 `/path/to/ROS2-training` 替换为实际克隆目录。

```bash
source /opt/ros/jazzy/setup.bash
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
source install/setup.bash
```

预期 5 个包编译完成。修改源码后重新构建。**每个新终端**都先执行下面两行。

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

### B1 视觉环境

只做 A 部分可跳过本节。已有可用的 `~/.venvs/ros-yolo` 时只需激活。新建时用系统 Python，保留 ROS 的 cv_bridge 等系统包。

```bash
sudo apt install python3-venv python3-pyqt5 ros-jazzy-rqt-image-view -y
python3 -m venv --system-site-packages ~/.venvs/ros-yolo
source ~/.venvs/ros-yolo/bin/activate
```

按硬件选一条 PyTorch 安装命令。原训练环境为 RTX 5060 Laptop GPU、PyTorch 2.7.1、CUDA 12.8。

```bash
# NVIDIA，驱动需兼容 CUDA 12.8
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
# 纯 CPU 机器改用下面这条，去掉开头的井号
# python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
```

```bash
python -m pip install ultralytics==8.3.200 numpy==1.26.4 opencv-python==4.11.0.86
python -c "import torch, cv_bridge, ultralytics; print(torch.__version__, torch.cuda.is_available())"
python -m unittest discover -s tests -v
```

离线测试无需启动 Gazebo。测试使用真实权重在 CPU 上抽检四类图片，检查关节限位、标注相机开关、深度换算、对准与停车判据。测试中的速度和深度输入包含合成数据，Gazebo 联调需单独完成。

2026-12-30 提交版复测：167 项离线测试全部通过。四个倒车恢复相关旧断言的原因、碰撞扫掠对照及复现命令见 [离线断言核查](docs/b1_escape.md#2026-12-30-提交版离线断言核查)。本次修订未改变控制算法。

<a id="drive"></a>
## A2 键盘与自动停车

正式验收在终端 1 运行上表的 A2 入口。以下为手动调试方式，可分别运行底盘、遥控和只读监控。

**终端 1** 启动默认入口仿真，保持 Gazebo 运行。

```bash
ros2 launch training_control control.launch.py
```

**终端 2** 等待三个控制器均为 `active`，再启动官方键盘节点。下面的遥控命令也用于 B1。

```bash
ros2 control list_controllers
ros2 run teleop_twist_keyboard teleop_twist_keyboard \
  --ros-args -p stamped:=true -p use_sim_time:=true \
  -p speed:=0.2 -p turn:=0.8 \
  -r cmd_vel:=/diff_drive_controller/cmd_vel
```

切换英文输入法，焦点放在终端 2。`i` 前进，`,` 后退，`j` 左转，`l` 右转，`k` 主动停车，Ctrl+C 退出。先演示各方向和主动停车，再让机器人停在前方有余量的位置。

**终端 3** 提前启动实时底盘监控面板，在终端 2 手动驾驶时观察反馈。

```bash
python3 tools/drive_monitor.py
```

面板以 10 Hz 刷新，持续显示最后收到的线速度和角速度指令、四轮关节位置和转速，以及基于轮组位置反馈的里程计（X、Y、航向、实际线速度和角速度）。它只订阅 ROS 话题，不发送任何运动指令。反馈中断时对应数值显示为缺失，指令年龄和停车时间以仿真时间计算。

超时停车栏出现 READY 后，将车辆停在前方有余量的位置，在终端 2 轻点一次 `i` 后松手，不按 `k` 或回车。面板会自动测量并显示 PASS / CHECK，之后新的直行指令可以开始下一次检测。主动停车会显示本轮超时停车未验收。Ctrl+C 关闭面板。

如需独立验收或保存原始停车时序，可继续使用以下原有命令。它最多等待 60 秒，出现 READY 后同样轻点一次 i。原始关节及里程计也可以通过 ROS CLI 查看。

```bash
ros2 topic echo /joint_states --once
ros2 topic echo /diff_drive_controller/odom --once --field twist.twist
python3 tools/check_stop.py
```

记录检测结果时可将最后一条命令写为 `python3 tools/check_stop.py | tee /tmp/a2-stop.log`。

- 配置见 [controllers.yaml](src/training_control/config/controllers.yaml)。轮距 0.30 m，轮半径 0.07 m，位置反馈里程计 50 Hz，速度指令超时 0.5 s。
- `PASS` 要求先测到前进，随后从最后一条前进指令起 0.45～0.90 秒内进入稳定停车，连续至少 0.15 秒满足 |v| < 0.01 m/s 且 |ω| < 0.02 rad/s。这是辅助观察容差，以仿真时间计算。
- `CHECK Zero velocity command` 表示收到显式零速指令，无法据此判断超时停车。重试时不要按回车、k 或 Ctrl+C。其他 `CHECK` 提示可用于排查变速、转向、时间戳乱序、多个发布者或里程计断流。另可用 `ros2 topic echo /diff_drive_controller/odom --field twist.twist` 展示全过程。

本次 [Gazebo 超时停车实测记录](training_records/a2/timeout_stop.log) 中共收到 38 条 0.200 m/s 的前进指令。最后一条的仿真时间为 676.662 s，里程计在 0.618 s 后进入稳定停车，判定为 `PASS`。控制器的 0.5 s 是指令超时设置，0.618 s 是从最后一条指令到轮组反馈满足停车判据的实测间隔。

<a id="return-home"></a>
## 手动偏移与避障复位

**先记车位，再开走。** 复位只移动空载底盘，目标是本次启动时记录的位置和车头朝向。可以挪动箱子，小车会保留原目标。退出节点后记录清空。手动驾驶和 `align_cargo` 仍由操作者负责避障。

**终端 1** 已运行 B1 视觉仿真时可以继续用。也可单独启动带传感器的仿真，机械臂初始为 home。

```bash
ros2 launch training_control control.launch.py sensors:=true spawn:=pickup
```

**终端 2** 先停稳，退出其他遥控、对准节点，确认吸盘关闭且空载，四个关节在 home。刚完成抬升的场景须先把箱子放稳再松开吸盘。如果只是重新测试，可关闭旧仿真并按上面命令启动新场景。

```bash
ros2 run training_vision return_home --ros-args -p use_sim_time:=true
```

1. 出现“已记住原车位和朝向”再操作。使用英文输入，保持此终端焦点。按住 ↑ ↓ 前后移动（0.10 m/s），← → 左右转向（0.50 rad/s）。低速微调用 `i` 前进、`,` 后退、`j` 左转、`l` 右转，`u o m .` 组合转弯，速度为 0.05 m/s 和 0.25 rad/s。按 `k` 或空格停车并查看当前车心相对原车位的 x、y（米）和朝向误差（原朝向减去当前朝向）。
2. 初测先按住英文逗号 `,` 后退约 4 秒，按 `k` 停稳，再按住 `j` 约 2 秒，按 `k` 停稳。按一次 `r` 验证空路返回。再选一段两侧有空位的路线，手动开走，停车后在 Gazebo 中把一个箱子挪到返程直线上，给小车和原车位留出净空。让箱子落稳并处于传感器可见范围内。不要拖动小车或重置仿真时钟。
3. 按 `r` 后先制动，再规划返程。接近原车位时检查转向空间，若车头前有箱子，优先尝试在车位后方调整方向再直行入位。终端显示位置和朝向误差、车心坐标、转心偏移和速度指令。车心距离原点不超过 2.5 cm、航向误差不超过约 2° 且停稳 0.5 仿真秒后显示“复位成功”。可继续用同一原点测试。按 `k` 或空格取消，`q` 或 Ctrl+C 退出。
4. 若提示原车位被占、车身净空不足或没有路线，先检查现场。移开障碍或手动安全驶离，待传感器看清空位后按 `r` 重试。传感器超时、定位丢失、重复控制、机械臂离开 home 或检测到吸附时停止自主控制。单次返程最长 120 仿真秒。

**挪箱绕行示例**　从 `spawn:=pickup` 的工具箱前出发，先后退约 20 cm，左转至车头朝向同排绿色食品箱的一侧。沿第一排平行方向倒车，直到车身在蓝色仪器箱和红色药品箱之间的空地，距原位约 1.6 m。用 `k` 停稳，在 Gazebo 中把第一排蓝色仪器箱水平移到车和原位的连线中点，保留两侧绕行空间。等箱子落稳、传感器看清后按一次 `r`。观察小车是否绕开箱子、回到原位并恢复朝向。若箱子进入车身扫过的范围，按 `k` 取消。手动驾驶时要留意车尾与墙的距离。

**靠墙大角度复位**　从工具箱前出发，后退约 31 cm，左转至车头朝向绿色食品箱一侧，沿平行于箱子排列的方向前进约 95 cm，再左转约 30～48°。分段用 `k` 停车检查位置和周围净空，避免车尾碰箱。车心约在 x=0、y=+0.84 m，朝向误差约 −138° 时，按一次 `r`。这些数值仅供复现实验，控制器不依赖指定起点或箱位。

直接入位需要转动至少 90° 时，若较短的转向会让车尾或机械臂扫到障碍，控制器还会检查另一方向的完整转弯、直行、入位和当前速度指令。显示“短转向受阻，反向绕转”时，小车会沿另一方向转动，继续检查最新地图。两侧都不通时会尝试规划其他路线，无安全路线则停车。

侧向入位时，车心会绕转心移动，位置误差可能先增大再减小。控制器会同时检查转心与车心的位置，沿弯道分段检查可通行区域。若中途提示“原车位已保留，可按 r 重试”，本轮已停车，需确认环境安全后再重试。

<a id="return-pickup"></a>
### 按编号初始化与自动选面对准

**终端 1** 先用 Ctrl+C 结束旧仿真，加载工作区环境后运行下面的命令。菜单按从入口看向场内的方向显示，输入编号并回车，按 `q` 可在启动前退出。

```bash
python3 tools/b1.py
```

| 默认场地（seed=7） | 最左 | 左二 | 左三 | 最右 |
| --- | --- | --- | --- | --- |
| 上面一排（远） | 5 药品 | 6 工具 | 7 食品 | 8 仪器 |
| 下面一排（近） | 1 食品 | 2 工具 | 3 仪器 | 4 药品 |

编号跟随格位，Gazebo 中的箱号从零开始。可用 `python3 tools/b1.py 6` 直接选 6 号，自动启动带传感器的仿真和全程 YOLO 预览。用 `--seed 20` 可切换远排物资顺序，菜单与当次场地一致。小车启动时朝向 +X，车心位于所选箱中心靠入口一侧 0.445 m 处。切换编号需要重启仿真。

**终端 2** 加载环境，等控制器就绪后，复制菜单给出的完整命令。例如 1 号食品箱使用 `~/.venvs/ros-yolo/bin/python tools/return_pickup.py --target food --shared-yolo`。编号只用于初始化。按 `r` 时，小车从当前位置选择接近目标箱的一面。抓取和抬升仍须分开执行。

**远排 5～8 号** 的车位在两排之间，默认场地下车尾与后方箱子相距约 18 cm。先检查净空，勿照搬下面近排示例的长按后退动作。

**手动控制**　点击终端 2，切换到英文输入法。按住 ↑ 前进、↓ 后退（0.10 m/s），← 左转、→ 右转（0.50 rad/s）。靠近箱子时可用 `i`、`,`、`j`、`l` 以一半速度微调。按 `k` 或空格停车。终端会显示收到的指令，长按时会更新定位坐标和朝向。指令只代表程序收到按键，实际移动请看坐标和朝向变化。

#### 车载相机与 YOLO 实时预览

在图形桌面运行 `python3 tools/b1.py 1` 后，终端 1 随 Gazebo 启动相机窗口和一个 YOLO 检测进程。终端 2 的 `--shared-yolo` 会等待该进程就绪，接近完成后才启动三维定位。对准完成、取消或退出终端 2 都不会关闭预览。单独运行 `python3 tools/pickup.py` 和 `python3 tools/arm_pose.py lift` 时画面继续更新。结束演示时在终端 1 按 Ctrl+C，预览和 YOLO 会随仿真关闭。

若曾手动启动临时检测程序，请先退出它。不要同时启动另一套识别或定位进程。共享检测进程在微调途中失联、被替换或出现重复发布者时，程序停止微调。单独复核可运行 `~/.venvs/ros-yolo/bin/python tools/realign_tool.py --target food --shared-yolo --check-only`。

检测器、预览和三维定位会根据发布端选择订阅方式，优先使用 RELIABLE，兼容 BEST_EFFORT。每个订阅队列只保留最新消息，定位仍按原图时间戳与深度图配对。相机配置为每仿真秒 15 帧。在同一 Gazebo 场景、V4 640、静止仪器箱下，隔离测试的预览组件平均收到 14.96 帧/秒，三维定位约 15 次/秒。窗口 FPS 统计收到的带框图，不代表 GPU 推理速度或显示器刷新率。

窗口顶部显示本次指定的目标类别，图中各框标注实际检测类别和置信度，如 `food 0.98`。帧率取自近期收到的检测画面。即使其他箱子也有框，微调仍只使用指定类别及附近箱位。

相机窗口只读。模型加载期间显示原始彩色画面，收到 `/vision/image` 后显示带框画面。若检测图比原图落后至少 0.6 仿真秒或 1 秒未更新，会回到原始画面。两个图像流都中断时会清除旧画面。驾驶时请让终端 2 保持键盘焦点，按 `k` 或空格停车。关闭窗口只会关闭显示。若误关窗口，可在已加载 ROS 环境的终端运行 `python3 tools/camera_view.py` 重新查看当前检测画面。

用 `python3 tools/b1.py 1 --no-preview` 可禁用全程预览，按菜单给出的命令操作时，仅在微调阶段加载 YOLO。直接用 `control.launch.py` 启动仿真时，未发现共享检测进程的 `return_pickup.py` 和 `realign_tool.py` 仍可自行启动临时预览，随各自程序退出而关闭。

手动模式的速度来自按键。自动选面和接近使用深度图跟踪箱顶、雷达定位与障碍地图，里程计用于判断运动状态。进入微调后才根据 YOLO 检测框和对应深度计算目标相对位置，修正距离与朝向。是否可以抓取以终端的连续 6 帧复核结果为准。

#### 自动选面如何工作

[自主脱困设计与答辩记录](docs/b1_escape.md) · [旧版离线日志](training_records/b1_escape/before.log) · [新版离线日志](training_records/b1_escape/after.log) · [复现实验](tests/check_escape.py)

Gazebo 实测记录见[栅格绕行](training_records/b1_escape/gazebo_grid.log)和[分段直退与受阻换面](training_records/b1_escape/gazebo_retreat.log)。复测中小车在第一段结束后停车复核，左侧入位连续两次受阻后改选远侧，最终通过仪器箱六帧复核。

工位编号用于设置仿真初始车位和选择物资类别。按 `r` 后，控制器根据本轮的雷达定位、箱顶观测、障碍地图和行驶轨迹计算路线。四个箱面、斜向角度、候选退距的采样间隔和安全余量是预设参数。试验时可以从同一工位开到不同位置，对照终端里的来路长度、候选数量、所选箱面和目标车位。

- 先保持小车静止，深度相机连续三帧确认车前约 20 cm 见方的箱顶。以墙面定位为参考，跟踪箱心和朝向。若箱子暂时被遮挡，保留上次观测。箱子重现时，只有距上次估计 30 cm 内的唯一候选才可更新。请避免大幅瞬移箱子或把两个同类箱子紧挨着摆放。
- 小车比较入口侧、右侧、远侧和左侧的可行车位。车心距箱心约 44.5 cm，允许小角度斜向接近。根据路线长度、转向量和周围障碍物间距选面。原来的一面仍可能最合适。
- 对每个候选车位，即使相距超过 65 cm，也先按实际朝向和转心检查转向、直行、最后入位时车身、车轮和抬起的机械臂经过的空间。直接入位受阻时再用 A* 搜索绕行路线。常规方向都不可行时，先检查左右偏转 12° 的斜向入位路线，再考虑沿来路后退。
- 行驶中持续复核。路线受阻时，终端会显示受阻的一面和原因。小车停稳后自动重新规划，同一面允许重试一次，再次受阻后改选其他面。若箱心移动超过 4.5 cm 或朝向明显改变，停车后按新箱位重新选面。整个过程仍可按 `k` 或空格中止。
- 若小车贴近邻箱，四面都无法直接驶入，程序会检查最近直行驶入的轨迹和障碍地图。程序会比较不同直退距离，检查从候选停车点到箱前的转向、行驶和入位过程，并复核提前 1.5 cm 停下时能否从同一面接近。若常规路线均不可行，会再尝试相对箱面法线左右偏转 12° 接近，吸盘仍对准箱顶中心。直退距离保留 2 cm 制动余量，来路连续且检查通过后，才以最高 3 cm/s 沿来路直退，最多 60 cm。停稳后根据最新地图重新选面。低速直退时，仅对起步时已在车侧的低障碍，轮外侧的地图余量从 3.5 cm 调为 2 cm。新进入的后方区域和转向动作保留原余量。
- **长直线驶入箱间**。若单段 60 cm 内没有可安全转向入位的停车点，而连续记录的直行来路更长，程序会先检查两段直退和后续入位路线。第一段计划退 50 cm，停稳后按原始来路记录和最新障碍地图再检查第二段及入位路线。第二段最多 40 cm，两段合计最多 90 cm，速度仍不超过 3 cm/s。来路中断、车位偏离或复核不通过时保持停车。
- **规划余量内的脱困**。手动偏移进入机械臂前方的规划余量时，如果当前车体、车轮以及撤离通道的检查均通过，允许沿连续记录过的直行来路以不超过 0.02 m/s 原路退出。只对已经存在的前部机械臂余量重叠允许分离方向的直退，任何旋转、前进、新进入的障碍格、车身碰撞或未知区域都不使用这一例外。恢复完整净空后停车重新规划。实测无位移时停止。历史轨迹和失败地图只来自现场传感器。
- **转弯后的短来路**。最后一次前移即使不足 14 cm，若能连续验证该段、之前的原地转向和更早的直行记录，也允许保留 2 cm 制动余量后执行第一段低速直退。仅在剩余直行不超过 2.5 cm 时考虑先转向。停稳后再次检查前一段来路及障碍，禁止在记录中断或碰撞检查不通过时倒车。真实失败地图已纳入离线测试。
- **局部脱困与全局绕行衔接**。距物资较远时，直退或多段前移的终点可以是已观测的栅格绕行入口。程序先验证来路、扫掠空间和后续全局路径，再执行退出动作。停稳后按最新地图复核或重新选面。若全局路径受阻，继续检查安全的局部出口。失败停车时保存 `runs/planning_failures/escape_*.npz`，包含实测障碍栅格、观测区域、轨迹、车位和目标位，用于复现规划失败。
- **车位和朝向联合搜索**。如果直接入位、栅格绕行和可验证的倒车都不能解决问题，停车分批搜索前进路线，不要求最后一次操作是转向。以实测转心推算转向时车身的移动，搜索最多四段转向和前进组合。首段角度间隔 5°，后续 15°，每次前移可选 15、20、30、45 cm。每轮最多展开 72 个状态，最多启动两轮。前移前检查后续入位空间，执行中复核当前段，段间停车。目标移动时停车重新选面，按 k 可取消。搜索耗尽表示在当前地图和预算内没有找到路线。
- **转弯后短距离驶入箱间**。程序会检查上一次原地转弯和转弯前的直行轨迹。两段倒车和中间转向都通过检查后才起步。第一段结束后先停稳，再原地转向，停稳复核后才开始第二段。含转弯的两段计划倒车距离合计不超过 60 cm。
- 跨列接近时，若箱顶被深度图上沿或左右边缘截断，程序保留上次记录的箱心，仍将观测到的障碍用于避障。等箱顶重新看清后再更新箱心。
- **B1 中途暂停**。雷达定位或有效深度图超过 0.38 仿真秒未更新时，立即发零速度。自暂停起 1.5 仿真秒内两者都恢复，选面接近阶段会先停稳再复核。若正在倒车，按实测车位检查剩余路段，发现新增障碍或车身偏离来路就停车。重新按 `r` 时只计入车后连续可验证的行程。视觉微调阶段发生暂停会清空计数，恢复后须重新通过 6 帧复核。超时、主动取消和手动驾驶均不会自动续行。
- **拐点受阻与无进展保护**。栅格新路线在执行前检查实测转心能否接入下一段；同一位置重复受阻或控制过程中长期无实际位置、朝向进展时，停止当前路线并交给换面及脱困搜索。超时、取消或最终无安全路线时保存实测地图快照。
- **注意车后盲区。** 不要在小车身后放置传感器看不到的新障碍。按 `k` 或空格可中止。程序退出后轨迹会清空，请从目标箱前开始本轮试验。来路不足时禁止倒车，前进绕行也不可行时保持停车。
- 初始箱顶跟踪只判断几何形状。停稳后用指定类别、局部位置和吸盘下方的箱顶深度复核。请确认物资身份，特别是现场有两个同类箱子时。需要严格回原车位和原朝向时，单独使用上面的 `return_home`。

#### 兼容原有的近排类别选择

B1 现场指定第一排任一物资时，两个终端选同一类别。下例使用仪器。未指定时沿用工具箱。

| 从入口向场内看 | 食品 | 工具 | 仪器 | 药品 |
| --- | --- | --- | --- | --- |
| 第一排从左到右 | 1 | 2 | 3 | 4 |
| 目标类别 | `food` | `tool` | `instrument` | `medicine` |
| 默认场地箱号，仅供核对 | `cargo_0` | `cargo_1` | `cargo_2` | `cargo_3` |

**终端 1** 启动带传感器的空载仿真，机械臂在 home，吸盘关闭。换工位时先结束上一套仿真，勿同时启动其他视觉、遥控或机械臂控制程序。

```bash
ros2 launch training_control control.launch.py sensors:=true spawn:=pickup target_class:=instrument
```

`spawn:=pickup` 依据场地的 `near_order` 选择对应列，在箱子前方 0.445 m 启动。选择 `spawn:=start` 时仍从入口启动。选面根据实测箱顶和障碍地图，视觉微调使用指定类别的检测框、深度和 TF，运行中不读取物资真值。

**终端 2** 在加载 Jazzy 和工作区环境后执行：

```bash
~/.venvs/ros-yolo/bin/python tools/return_pickup.py --target instrument
```

1. 等“已记录车前箱顶位置”，核对目标类别。以近排为例，按英文逗号后退约 4 秒，按 `k` 停车，再按 `j` 或 `l` 转向约 2 秒，按 `k` 停车。两侧工位靠墙，注意车尾和机械臂的转动空间。
2. 可选测试：在 Gazebo 中把第一排目标箱沿小车原朝向往远处平移约 8 cm，保持箱顶水平，等它落稳。若手动开车时已经碰移了它，可直接用当前箱位。也可将车开到目标侧面的空地再停车。确保目标在挪动后能被相机看到。
3. 回到终端 2，**按一次 `r`**。观察“选择箱子右侧”等提示。底盘避障接近选定的一面，停稳后启动指定类别的三维定位，按目标的新位置微调。连续 6 帧合格、底盘停稳且吸盘口下方检测到箱顶后，程序停车并退出。此命令不会控制机械臂或开关吸盘。
4. 看到所选类别“已对准”并回到命令行后，确认目标正确且车和箱子都未再移动，再单独运行 `python3 tools/pickup.py`。如果等待期间位置变了，先运行 `~/.venvs/ros-yolo/bin/python tools/realign_tool.py --target instrument` 重新对准。加 `--check-only` 可只复核、不开车。
5. 抓取会停在吸附姿态。确认 `sealed: true`、箱体编号正确且间隙在 1–13 mm 范围内，需要抬升时再单独运行 `python3 tools/arm_pose.py lift`。

没有可行的接近和退出路线时停车，可检查路线后按 `r` 重试。接近途中按 `k` 或空格取消并回到手动模式。进入视觉微调后，按 `k`、空格或 `q` 停车退出。取消或对准失败后请勿抓取。

若已显示“选面接近成功”但视觉复核超时，保持仿真和车位不变，等程序退出后单独运行 `~/.venvs/ros-yolo/bin/python tools/realign_tool.py --target instrument --check-only`，按实际类别替换 `instrument`。观察“停车复核”的计数和最终结果。每个定位点必须在 0.30 秒内到达，重复帧不计数。仅在底盘停稳且吸盘口下方持续检测到箱顶时，相邻合格点之间可等待至 0.80 秒。间隔过长、误差超限、底盘移动或箱顶检查失败都会清零。行驶仍需连续三个间隔不超过 0.30 秒的新定位点。

`--target` 只选择视觉类别，不移动出生点，也不跨列寻路。微调只接受近距离目标，范围见下节。同类同时可见时定位节点取面积最大的框，无法验证两个相邻同类箱子的身份。若只需返回原车位，请使用上面的 `return_home`。

### 手动驾驶时碰移了原工具箱，分步处理

在 `return_home` 中，`r` 只恢复原车位和朝向。若灰色工具箱被推离红色标记，先完成复位，再按 `q` 退出底盘控制，保留当前 Gazebo 进程和箱子位置。以下命令适用于由 `control.launch.py sensors:=true` 启动的仿真，须先退出其他视觉或底盘控制节点。确认近处只有一个目标工具箱，机械臂在 home、吸盘关闭、车身周围有空间。在已加载 Jazzy 和工作区的终端运行：

```bash
~/.venvs/ros-yolo/bin/python tools/realign_tool.py
```

若只想确认当前姿态是否可以抓取，运行 `~/.venvs/ros-yolo/bin/python tools/realign_tool.py --check-only`。该模式只发零速度，仍需移动时会提示并退出。确认结果在本次启动的定位进程退出后显示并写入 ROS 日志。

脚本在现有场景中启动识别和定位，自动微调底盘。按 Ctrl+C 可中止。它只接近可见的近处工具箱（视觉点前方 0.36～0.85 m、左右 0.23 m 内），不能区分两个相邻的同类箱子。连续三个新点确认目标后才允许移动。每次运动前检查雷达和深度地图上的车身扫掠范围，数据异常、目标跳变或超过局部范围时停车。请注意后方盲区。底盘微调后会离开原车位。

视觉点按原有 0.466 m 参考距离控制。底盘停稳时还会检查实际吸取位置（车心前 0.445 m）周围 60 mm 方形范围内的九个深度采样点。连续六个新定位点满足条件才提示“工具箱已对准”。此时确认对准了原工具箱，待脚本正常退出后再执行 `python3 tools/pickup.py`，检查密封和间隙再决定是否抬升。未通过检查请勿下压。

**检查深度图和雷达**　节点会分别根据深度图和雷达点云的桥接发布端选择订阅方式。支持可靠传输时显示 `RELIABLE`，否则使用兼容的 `BEST_EFFORT`，两者的接收队列都只保留最新一帧。记住原车位约 10 仿真秒后打印一次深度图收到的帧数、有效帧数、控制循环观测到的最长未更新时间和超时次数。手动模式下已停稳且没有操作时，未更新不足 0.8 秒的短暂超时只计入统计。有效深度图超过 0.38 秒未更新就发零速度，期间不接受移动或复位指令。

**等待深度图时**　手动驾驶遇到数据中断会停车，看到“数据已恢复”后重新按键。自主返程中若仅深度图失效，小车立即停车。若在 1.5 仿真秒内恢复，停稳后依据最新地图重新规划。超时、其他故障或按 `k` 取消后，需再次按 `r`。节点会保留原车位，退出程序再启动则以新的停车位置为原点。若一直提示“深度图已超时”，可在另一终端检查 `ros2 topic hz /training/camera/depth_image`。

**适用范围**　用于训练场内的局部返程。以起点为中心建立约 8 m × 8 m 的栅格，分辨率 2 cm。用雷达扫描的两组垂直墙面定位，用轮速里程计确认停稳。雷达和前向深度图更新障碍，保留暂时遮挡的区域，重复观测到空闲后才清除旧箱位。A* 预留车体和高处机械臂的旋转空间，路线受阻时停车重算。转心初值取前轮轴相对车心的位置（前方 18.5 cm），纯转向时用雷达定位变化更新估计。控制器按转心规划入位，用车心和朝向验收。每次发布自主运动指令前，检查未来 0.5 秒车身、车轮和机械臂扫过的区域。受阻时打印的距离从车心量起，并非车身边缘与障碍的间距。控制不读取 Gazebo 真值、预设箱位或识别类别。

雷达离地 40 cm，近处的 20 cm 箱子可能低于扫描线，前方深度图也有盲区。不要直接把箱子放到紧贴车身或被遮挡的位置。窄通道、墙角和观测不足时可能拒绝通行。若一直等待雷达定位，请确认仿真在运行、已启用传感器，并检查 `ros2 topic hz /training/lidar/points`。如果原车位本身不安全，复位不会强行挤回去。

<a id="arm"></a>
## A3 / A4 轨迹与吸取

退出遥控、关闭上一套仿真，待进程退出。**终端 1** 在固定工位启动。

```bash
ros2 launch training_control control.launch.py spawn:=pickup
```

**终端 2** 确认底盘停稳，查看控制器。机械臂初始姿态为 home。辅助脚本直接读取 [pickup_poses.yaml](src/training_control/config/pickup_poses.yaml)，每次向 `/arm_controller/follow_joint_trajectory` 发送一个 5 秒的目标。加 `--dry-run` 只打印参数。

```bash
ros2 control list_controllers
python3 tools/arm_pose.py approach
python3 tools/arm_pose.py lift
python3 tools/arm_pose.py status --target lift
```

每条动作以中文显示目标姿态、控制器接收状态及轨迹执行结果，保留 SUCCEEDED 和 error_code 数值。执行结束后自动读取 `/joint_states`，按名称显示四关节目标角度、实际角度、实际减目标的误差、转速和位置验收结果（容差为 0.03 rad）。确认轨迹结果成功且位置验收通过后继续。若反馈缺失，检查仿真后用 `python3 tools/arm_pose.py status --target lift` 只读复核，省略 --target 则只显示实际关节状态。

### A4 抓取步骤（B1 对准后也从这里开始）

在空载、已对准且底盘停稳的工位开始。首次复测请用新启动的固定工位，勿在已吸住箱子时重复抓取。退出遥控和自动对准，保持仿真运行。

**终端 2** 运行抓取脚本，等待输出 `sealed: true`。脚本会自动打印【吸附后】的箱体编号、间隙（mm）和范围判断，保持当前姿态，等待单独执行抬升。

```bash
python3 tools/pickup.py
```

脚本先读取密封反馈，已吸附时退出。空载时关闭吸盘，依次执行 approach 和 pickup。两次轨迹均打印中文执行结果。成功后，等待每个臂关节的位置误差不超过 0.001 rad、速度绝对值不超过 0.01 rad/s，连续满足 0.2 秒仿真时间才开启吸盘。若中断或超时，先检查实际状态，勿直接抬升或重试。

也可以手动分步操作。**两种方法选一种即可**。确认起始空载，逐行执行，服务须返回成功，两次轨迹须显示 SUCCEEDED。到达 pickup 并停稳后再开吸盘。

```bash
ros2 service call /suction/set std_srvs/srv/SetBool "{data: false}"
python3 tools/arm_pose.py approach
python3 tools/arm_pose.py pickup
ros2 service call /suction/set std_srvs/srv/SetBool "{data: true}"
ros2 topic echo /suction/sealed std_msgs/msg/Bool \
  --qos-durability transient_local --qos-reliability reliable --qos-depth 1 --once
```

只有读到 `data: true` 才抬升。服务响应仅表示开关请求已处理。若为 false，保持不动，检查吸盘口位置、朝向及与块顶面约 1～13 mm 的缝隙。

```bash
python3 tools/arm_pose.py lift
ros2 topic echo /suction/sealed std_msgs/msg/Bool \
  --qos-durability transient_local --qos-reliability reliable --qos-depth 1 --once
```

抬升动作成功后，同一终端会自动打印【抬升后】的间隙。两次读数分别取自动作结束后的新位姿，无需再运行测量命令。请核对箱体编号，观察物资随末端离地并确认密封仍为 true。按上述停稳后吸附的流程原位放回时，确保底盘未移动、下方无遮挡，先执行 `python3 tools/arm_pose.py pickup`，成功后执行 `ros2 service call /suction/set std_srvs/srv/SetBool "{data: false}"`，确认密封为 false 后抬臂。

**间隙读数**　两条脚本命令会自动查找吸盘口正对的唯一箱顶。若没有位姿、没有匹配的箱顶或编号有歧义，终端会提示原因。读数只表示几何距离，无法单独证明密封或离地。使用原始 ROS 服务手动开吸盘时，可用 `python3 tools/suction_gap.py --once --cargo auto` 单独查看。该命令不会移动机械臂。

**可选调试**　在已加载 Jazzy 环境的终端 3 中运行 `python3 tools/suction_gap.py`，每半秒显示一次固定工位工具箱的间隙，Ctrl+C 退出。加 `--once` 只读一次，其他箱体可用 `--cargo cargo_0` 等指定。无需重启仿真。

工具只读取 Gazebo 的 `/world/training_room/pose/info`。它将同帧吸盘口中心转换到箱体坐标系，用局部 z 减去半边长 100 mm，沿箱顶法线计算间隙。箱子离地或倾斜后仍使用随箱体移动的顶面。固定工位预设吸盘口高度约 207 mm，箱顶约 200 mm，目标间隙约 7 mm。在固定工位先停稳再吸附，曾测到 7.02 mm。旧流程提前开吸盘时，插件可能刚进入 1～13 mm 区间就固定相对位置，曾测到 12.99 mm。旧流程下带载直接降至 pickup 可能将箱底压入地面，请重新启动固定工位再复测。请以当前测量为准，密封状态仍看 `/suction/sealed`。间隙测量在独立进程中运行，仅用于仿真调试与结果评估。测量结果不参与对准、吸附或抬升决策。

<a id="vision"></a>
## B1.2 视觉闭环演示

退出上一套仿真。**终端 1** 激活视觉环境，再启动。默认场地参数为 `seed:=7`、`bar_gap:=1.0`，视觉入口开启传感器并关闭标注。下列两种工位任选其一。

```bash
source ~/.venvs/ros-yolo/bin/activate
ros2 launch training_vision vision.launch.py spawn:=start target_class:=tool device:=auto
```

- **从入口演示**用上面的命令，通过键盘将目标带到相机近处。该节点仅做局部对准，不负责路径规划。
- **固定工位复现**用 `ros2 launch training_vision vision.launch.py`，默认 `spawn:=pickup`，目标为近排工具箱。
- `device:=auto` 优先选择 CUDA 0，无 CUDA 时选 CPU。可指定 `device:=cpu` 或 `device:=0`。CPU 上若识别延迟过高，控制器会因消息过期而停车。
- `target_class` 可选 `food`、`tool`、`instrument`、`medicine`。同类同时可见时选面积最大的框。在此启动入口中，`spawn:=pickup` 时同时选择对应的第一排工位，`spawn:=start` 时入口不变。

**终端 2** 用 [A2 遥控命令](#drive)接近目标。固定工位可降低速度至 0.05 m/s、转速至 0.25 rad/s，轻微后退并转向，确保目标仍可见。按 k 停车，再 Ctrl+C 退出遥控。

**终端 3** 打开识别画面，在下拉框选择 `/vision/image`。

```bash
ros2 run rqt_image_view rqt_image_view
```

**终端 2** 确认终端 1 打印正确的物资类别，检查三维点并启动对准。遥控和对准不可同时发速度。

```bash
ros2 topic echo /vision/target_point --once
ros2 run training_vision align_cargo --ros-args -p use_sim_time:=true
```

对准时观察误差变化。连续 6 帧达标后，节点打印 `ALIGNMENT SUCCEEDED`，再发一次零速度并自动退出，无需按 Ctrl+C。若中途取消或未显示成功，请先检查目标点，勿直接抓取。重置仿真或重试时需重新启动对准节点。

保留仿真和视觉节点，在对准终端检查底盘。确认速度发布者数量为 0，里程计的 `linear.x` 和 `angular.z` 均接近 0，再执行上面的 A4 抓取步骤。

```bash
ros2 topic info /diff_drive_controller/cmd_vel
ros2 topic echo /diff_drive_controller/odom --once --field twist.twist
```

如需同时保存日志，在对准命令末尾加 `2>&1 | tee -i /tmp/b1-alignment.log`。`-i` 让 tee 在按 Ctrl+C 时继续读取，避免 ros2 打印退出信息时管道已关闭。

### 大偏差对准（目标在画面外）

保留终端 1 的视觉仿真，确认目标类别、原地转向空间和到目标的路径。此模式没有避障功能。退出键盘遥控后，在终端 2 直接运行下面的命令，无需等 `/vision/target_point` 出现。省略 `search:=true` 时仍使用普通模式。

```bash
ros2 run training_vision align_cargo --ros-args -p use_sim_time:=true -p search:=true 2>&1 | tee -i /tmp/b1-search.log
```

- `SEARCH` 在检测、深度、里程计更新正常且定位节点在线时，默认以 0.25 rad/s 原地向右转。要优先向左转，可在管道前加 `-p search_left:=true`。搜索时不平移，目标前向距离须在 0.30～1.20 m 之间才能跟踪。
- `TRACK` 连续确认 3 个相近的新目标点后开始对准。机械臂会遮住画面上方中央，远处先让目标留在画面一侧，默认靠近至 x = 0.62 m 时回到居中控制。日志中 `dy` 是实际横向偏差，`goal_y` 是当前期望偏差，最大为 ±0.24 m。两者差值超过 0.04 m 时只转向。请给弧形接近路线留出空间。
- x > 0.55 m 时允许使用高度超过 0.08 m 的箱体侧面点。侧向观察或高度不超过 0.15 m 时，速度限制为 0.06 m/s。最终仍须以高度在 0.15～0.25 m 的新目标点居中验收。
- `RECOVER` 锁定后目标点过期先停车。若远处侧向观察时丢失目标，距最后一次可靠定位至少 0.6 秒且传感器正常时，可小角度原地调整。每次按轮组累计转角约 0.22 rad 限制，整轮最多触发两次。重新确认 3 个新点后才能继续接近。近处丢失目标则保持停车。
- `STOP` 会注明正在等待的输入。锁定后超过 3 秒没有可靠定位、出现其他速度发布者、累计轮组里程达到 1 m、累计轮组转角达到 360° 或总耗时达到 55 秒仿真时间，均停车并报告 `ALIGNMENT STOPPED`。轮组里程计受打滑影响。按 Ctrl+C 可随时取消。
- 仅当终端显示 `ALIGNMENT SUCCEEDED` 且确认底盘停稳后，才继续抓取。离线测试覆盖出画后重新对准，实际场景需在 Gazebo 中验证。

### 如何判断对准成功

1. `detect_cargo` 对 RGB 图像推理，发布带原图时间戳的 `/vision/detections` 和画框图。置信度阈值为 0.35。
2. `locate_cargo` 在 40 ms 内匹配深度图，在框中心附近取 11×11 区域的有效深度中位数。利用相机内参反投影，经 TF 转到 `base_footprint`，发布 `/vision/target_point`。所得为可见表面点，固定抓取工位实测参考距离为 0.466 m。
3. `align_cargo` 以 10 Hz 发布 TwistStamped。线速度按 0.9 × (x − 0.466) 计算，角速度按 1.5 × atan2(y,x) 计算，分别限于 ±0.10 m/s、±0.35 rad/s。普通模式横向偏差超过 0.06 m 时先转向。
4. 前后误差小于 0.015 m、横向误差小于 0.012 m，累计连续 6 个时间戳递增的合格采样才成功。普通模式下坐标系错误、无效值、乱序、数据过期或目标丢失会触发停车保护。可在空旷位置、对准尚未完成时中断目标发布，观察速度归零。

[第一次工具箱对准记录](training_records/yolo11n/alignment.log)的初始误差为前后 58 mm、横向 −39 mm。[第二次记录](training_records/yolo11n/alignment_offset.log)的初始误差为前后 86 mm、横向 −165 mm。第二次从固定工位手动偏移后启动对准，小车先原地右转，随后前进减速，成功时前后误差为 13.3 mm、横向误差为 −10.2 mm，连续 6 帧满足判据。这些误差来自视觉目标点。该次对准后执行抓取，终端确认密封并测得 cargo_1 间隙 7.02 mm。抬升轨迹成功，工具箱离地，密封反馈仍为 true。该次未记录抬升后的间隙。

[大偏差工具箱对准记录](training_records/yolo11n/alignment_search.log)来自 Gazebo 中上一次丢失目标停车后，在该位置重新启动大偏差模式的单次测试。原地搜索后，首次跟踪的视觉误差为前后 695 mm、横向 154 mm。远处保持侧向观察，接近后居中。期间因等待深度、检测或目标点而多次停车，重新确认后恢复跟踪。最终前后误差 13.3 mm、横向误差 9.3 mm，连续 6 帧达标。从节点启动到成功约 25.3 秒。该轮未触发 `RECOVER` 小角度转向，日志只覆盖视觉对准。

**同一轮的抓取与抬升**（根据操作者提供的终端和 Gazebo 截图记录）。对准后速度指令发布者为 0，里程计线速度和角速度接近 0。操作者依次运行 `pickup.py` 和 `arm_pose.py lift`，三个轨迹动作 `approach`、`pickup`、`lift` 均成功，错误码均为 0。Gazebo 画面显示工具箱随吸盘离地。

| 阶段 | 间隙采样时刻（仿真秒） | 箱体 | 吸盘口至箱顶间隙 | 密封反馈 |
| --- | ---: | --- | ---: | --- |
| 吸附后 | 1482.628 | `cargo_1` | 7.02 mm | `true` |
| 抬升后 | 1586.912 | `cargo_1` | 7.02 mm | `true` |

两次间隙读数均位于 1～13 mm 范围内，期间未连续采样。

3 号仪器箱的 V5n 对准实测见[本轮日志](training_records/b1_v5/gazebo_station3.log)。食品、药品工位的实际对准、从场地入口接近和丢失目标停车应分别实测。视觉检测、定位和对准节点均不订阅仿真标注或货物真值。

<a id="train"></a>
## B1.1 数据集与 YOLO11n 训练

**正式 V5n 及历史五种方案的复评与再训练：** 先查看 [B1 提交材料与数据恢复](materials/B1/README.md#restore)。`python3 tools/restore_b1_datasets.py` 可从随仓库提交的压缩包还原 V5 全集（1356 张）和 V4 旧集（780 张），模型评测直接读取已提交的候选权重。详细命令见 [V5 复现说明](training_records/b1_v5/README.md#数据与复现) 与 [五种方案选型复现](training_records/b1_selection/README.md#离线复现)。只进行仿真演示无需恢复数据或训练。

下文保留初始 YOLO11n 训练及各阶段实验的记录。

[YOLO11n 增强训练与 40 组推理配置对比](training_records/b1_v2/README.md) 提供 V2 实验的复现步骤及 Gazebo 对照命令。

[V3 扩充数据与测试结果](training_records/b1_v3/README.md) 包含 480 张图片的划分、复现步骤和新角度对照实验。

[V4 扩充与跨排列测试](training_records/b1_v4/README.md) 记录 780 张图片的划分和 V3、V4 的对照结果。

答辩选型可查看[五种检测方案同场对比](training_records/b1_selection/README.md)，其中包括 OpenCV HSV、同预算训练的 YOLOv8n / YOLO11n / YOLO11s，以及当时的基准模型 V4 的命中、误检、贴边漏检与延迟。

[V5 数据扩充与盲测](training_records/b1_v5/README.md) 记录了新采集的 576 张 Gazebo 原图、等预算旧数据对照，以及新布局上的贴边识别和空背景误报。

**方法一，恢复随项目提交的数据。** 在工作区根目录运行。脚本读取 `training_records/yolo11n/` 中的压缩包和独立的 `data.yaml`，检查图片与标签配对，自动写入当前机器的绝对路径。已有 `datasets/cargo` 时会拒绝覆盖，可用 `--output datasets/restored` 指定新目录，训练命令的 data 路径也要相应调整。

```bash
python3 tools/restore_dataset.py
```

**方法二，自行采集。** 使用独立仿真，不同时启动视觉对准。终端 1 执行以下命令。

```bash
ros2 launch training_control control.launch.py sensors:=true dataset:=true spawn:=pickup
```

终端 2 用已加载 Jazzy 的系统 Python 运行。输出目录必须没有已采集的图片。

```bash
python3 tools/batch_collect.py --train-per-class 60 --val-per-class 20 --output datasets/cargo
```

仅采集时使用 Gazebo 位姿服务和 Label 插件。匹配 RGB 与标注时间戳，过滤过小的框并写入 YOLO 归一化标签。近排训练、远排验证，分别 240 和 80 张，已提交数据共 528 个框。类别顺序为 0 食品、1 工具、2 仪器、3 药品。

**复现训练。** 停止采集仿真后，在视觉环境中运行。首次可能需要下载通用预训练权重。无 GPU 时改用 `device=cpu`，训练时间会变化。

```bash
source ~/.venvs/ros-yolo/bin/activate
yolo detect train model=yolo11n.pt data=datasets/cargo/data.yaml epochs=60 imgsz=640 \
  batch=8 device=0 workers=2 project=runs/detect name=cargo_yolo11n seed=7 hsv_h=0.0 fliplr=0.0
```

提交的 [best.pt](src/training_vision/models/best.pt) 在原仿真验证集的结果如下。新训练输出在 `runs/detect/` 下，不会自动替换演示权重。仪器召回率为 69.0%，空背景、其他场地和实物泛化尚未验证。

| Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: |
| 96.4% | 84.9% | 95.7% | 93.4% |

[训练配置](training_records/yolo11n/args.yaml) · [逐轮结果](training_records/yolo11n/results.csv) · [训练曲线](training_records/yolo11n/results.png) · [混淆矩阵](training_records/yolo11n/confusion_matrix.png)

## 排查与退出

| 现象 | 优先检查 |
| --- | --- |
| 找不到功能包 | 检查 `pwd`、`ros2 pkg prefix training_vision` 是否指向本次构建，新终端重新加载环境 |
| 控制器未激活或底盘不动 | `ros2 control list_controllers`、`ros2 topic info /diff_drive_controller/cmd_vel -v`，检查仿真时钟、消息类型以及发布者数量 |
| 没有识别画面 | 确认已激活视觉环境，检查 `ros2 topic hz /training/camera/image` 和模型加载日志 |
| 检测有框但没有目标点 | 检查类别、深度、`ros2 run tf2_ros tf2_echo base_footprint camera_optical_frame` |
| 普通对准一直停车 | 目标在画面外时可用上方大偏差模式。目标在画面内则检查目标点 x 在 0.30～1.20 m、z 在 0.15～0.25 m 范围内。消息仿真年龄超过 0.3 s 或接收中断超过 0.7 s 会被拒绝 |
| 重启后仍有冲突 | 先退遥控和对准，再关闭观察工具，最后在仿真终端按 Ctrl+C，等进程退出后再启动 |

旧日志中出现过 Gazebo 退出时的段错误。服务端收到 SIGINT 后等待 SIGTERM 的时间已从默认 5 秒延长至 12 秒，仍需多轮启停验证。中文目录下的纹理路径由场地生成脚本处理。
