# 【文件职责】A2/A3/A4/B1 统一的交互式演示总入口，负责调度其他脚本而非实现底层控制。
# 【调用时机】用户在仓库根目录执行 python3 tools/demo.py a2/a3/a4/b1；B1 经 b1.py 回调 run_launch。
# 【输入与输出】读取阶段与键盘操作、控制器就绪反馈；启动 Gazebo、执行子程序并检查退出码，输出菜单与下一阶段命令。
"""从一条命令开始，按终端提示逐步演示 A2、A3、A4 和 B1。"""
import argparse
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from demo_steps import ROOT, TERMINALS, TITLES, show_stage


CONTROLLERS = {'joint_state_broadcaster', 'diff_drive_controller', 'arm_controller'}
NEXT_STAGE = {'a2': 'a3', 'a3': 'a4', 'a4': 'b1'}


# 等待三个控制器 active；B1 另验证指定 YOLO 发布者存在，失败超时返回 False。
def controllers_ready(process, detector=False):
    """读 controller_manager 的实际状态，避免仿真刚启动时就提示驱动。"""
    import rclpy
    from controller_manager_msgs.srv import ListControllers
    from rclpy.signals import SignalHandlerOptions

    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node('demo_wait_controllers')
    client = node.create_client(ListControllers, '/controller_manager/list_controllers')
    deadline = time.monotonic() + 90.
    try:
        while process.poll() is None and time.monotonic() < deadline:
            if not client.wait_for_service(timeout_sec=.3):
                continue
            future = client.call_async(ListControllers.Request())
            while not future.done() and process.poll() is None and time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=.2)
            response = future.result() if future.done() else None
            if response is not None:
                active = {c.name for c in response.controller if c.state == 'active'}
                vision_ready = not detector or any(
                    info.node_name == 'b1_cargo_detector'
                    for info in node.get_publishers_info_by_topic('/vision/detections'))
                if CONTROLLERS <= active and vision_ready:
                    return True
            time.sleep(.3)
        return False
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


# 根据阶段构造用户按键与子进程命令列表；B1 对准、抓取、抬升分别确认。
def stage_actions(stage, detector_command=None):
    """每次动作单独确认；子程序返回成功才显示下一项。"""
    python = sys.executable
    if stage == 'a2':
        return [('d', '键盘驾驶', [python, 'tools/drive_monitor.py', '--drive'])]
    if stage == 'a3':
        return [(key, label, [python, 'tools/arm_pose.py', pose, '--demo', stage])
                for key, label, pose in [('a', '空载接近', 'approach'), ('l', '空载抬升', 'lift')]]
    actions = []
    if stage == 'b1':
        actions.append(('r', '开始手动驾驶与选面对准', detector_command))
    actions.extend([
        ('g', '确认箱顶对正后抓取', [python, 'tools/pickup.py', '--demo', stage]),
        ('l', '确认密封及间隙后抬升', [python, 'tools/arm_pose.py', 'lift', '--demo', stage]),
        ('v', '复核密封并观察箱体离地', [python, 'tools/demo.py', 'verify-lift', '--task', stage]),
    ])
    return actions


# 启动 return_pickup，过滤重复正常日志但保留异常，返回真实退出码。
def run_alignment(cmd, env):
    # 完整 ROS 日志仍写入 ROS 日志目录。现场只合并正常状态，告警和错误原样显示。
    previous = None
    with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as control:
        for line in control.stdout:
            message = line.rstrip()
            if message.startswith('[INFO] '):
                message = message.removeprefix('[INFO] ')
                if ('订阅 RELIABLE，仅保留最新帧' in message or '订阅 BEST_EFFORT，仅保留最新帧' in message
                        or '指令。定位 x=' in message or message.startswith(('深度图统计', 'Cargo locator ready'))):
                    continue
                if '转心偏移=' in message:
                    message = message.partition('。位置误差')[0]
                if message == previous:
                    continue
                previous = message
            print(message, flush=True)
        return control.wait()


# 逐项等待操作者确认，再执行动作；失败不推进，q 可结束。
def operate(process, stage, detector_command=None):
    """返回动作退出码；None 表示操作者提前结束。"""
    env = {**os.environ, 'TRAINING_DEMO_STAGE': stage, 'RCUTILS_CONSOLE_OUTPUT_FORMAT': '[{severity}] {message}',
           'RCUTILS_COLORIZED_OUTPUT': '0', 'PYTHONUNBUFFERED': '1'}
    # 每个动作需要独立确认；非零退出码立即停止流程，防止错误后继续抓取。
    for key, label, cmd in stage_actions(stage, detector_command):
        while True:
            answer = input(f'{key} {label} / q 结束 > ').strip().lower()
            if answer == 'q':
                # 进入抓取菜单说明 B1 已经完成六帧对准，可以在这里结束演示。
                if stage == 'b1' and key != 'r':
                    return 0
                return None
            if answer == key:
                break
        if process.poll() is not None:
            print('仿真已退出。', flush=True)
            return 1
        if stage == 'b1' and key == 'r':
            status = run_alignment(cmd, env)
        else:
            status = subprocess.run(cmd, cwd=ROOT, env=env).returncode
        if stage == 'a3' and key == 'l':
            input('请在 Gazebo 查看机械臂姿态，观察完毕后按回车结束 A3 > ')
        if status:
            return status
    if stage in ('a4', 'b1'):
        input('核对箱号和离地状态后，回车结束本阶段 > ')
    return 0


# 启动仿真后台进程，保存日志，等待就绪，运行菜单，finally 等 Gazebo 全部退出后再交接下一阶段。
def run_launch(launch, stage, detector_command=None, *, detector=False):
    """Gazebo 在后台运行；本阶段的全部操作使用当前终端。"""
    directory = ROOT / 'log' / 'demo'
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / f'{stage}-{time.time_ns()}.log'
    print(f'终端 {TERMINALS[stage]} · {stage.upper()} {TITLES[stage]}', flush=True)
    with log.open('w') as output:
        process = subprocess.Popen(launch, cwd=ROOT, start_new_session=True,
                                   stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
    try:
        if not controllers_ready(process, detector):
            print(f'启动失败，请查看 {log}', flush=True)
            return 1
        print('三个控制器均为 active' + ('，YOLO 已就绪' if detector else '') + '。', flush=True)
        status = operate(process, stage, detector_command)
    except (EOFError, KeyboardInterrupt):
        return 130
    finally:
        launch_status = process.poll()
        if launch_status is None:
            process.send_signal(signal.SIGINT)
            process.wait()
        elif launch_status:
            print(f'仿真退出。日志 {log}', flush=True)

    # 等本轮 Gazebo 完全退出，再交接到下一终端。
    if launch_status:
        return launch_status
    if status == 0:
        if stage in NEXT_STAGE:
            show_stage(NEXT_STAGE[stage], heading=f'{stage.upper()} 完成。下一步 · ')
        else:
            print('B1 演示结束。', flush=True)
    return 0 if status is None else status


# 为 A2/A3/A4 构造控制启动命令；机械臂阶段使用固定抓取车位。
def launch_stage(stage):
    launch = ['ros2', 'launch', 'training_control', 'control.launch.py']
    if stage != 'a2':
        launch.append('spawn:=pickup')
    return run_launch(launch, stage)


# 转交 drive_monitor 的键盘驾驶模式。
def drive():
    os.execv(sys.executable, [sys.executable, str(ROOT / 'tools/drive_monitor.py'), '--drive'])


# 读取保留的 /suction/sealed；实际箱号和离地由操作者在 Gazebo 验证。
def verify_lift(stage):
    """只读密封反馈。离地和箱体身份由操作者在 Gazebo 中核对。"""
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile
    from std_msgs.msg import Bool

    received = None

    # 密封话题回调，仅保存实际布尔状态供抬升复核。
    def receive(msg):
        nonlocal received
        received = msg.data

    rclpy.init(args=[])
    node = rclpy.create_node('demo_verify_lift')
    try:
        node.create_subscription(Bool, '/suction/sealed', receive,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        deadline = time.monotonic() + 5.
        while rclpy.ok() and received is None and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    if received is not True:
        print('抬升后密封未确认。', flush=True)
        return 1
    print('抬升后 sealed: true。请在 Gazebo 核对箱号与离地状态。', flush=True)
    return 0


# 解析阶段参数，B1 先校验权重，再用 exec 转交 b1.py。
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', nargs='?', default='a2',
                        choices=('a2', 'drive', 'a3', 'a4', 'b1', 'verify-lift'))
    parser.add_argument('--task', choices=('a4', 'b1'), default='b1',
                        help='verify-lift 后的演示阶段')
    parser.add_argument('--terminals', action='store_true', help='仅打印该阶段的终端编号和启动命令')
    args = parser.parse_args(argv)
    if args.terminals:
        if args.stage not in TERMINALS:
            parser.error('--terminals 适用于 a2、a3、a4 或 b1')
        show_stage(args.stage)
        return 0
    os.chdir(ROOT)
    if args.stage in ('a2', 'a3', 'a4'):
        return launch_stage(args.stage)
    if args.stage == 'drive':
        return drive()
    if args.stage == 'verify-lift':
        return verify_lift(args.task)
    # 校验正式 V5n 是否与训练记录保存的哈希一致，权重不一致时不进入演示。
    if subprocess.run(['sha256sum', '-c', 'training_records/b1_v5/model.sha256'], stdout=subprocess.DEVNULL).returncode:
        print('V5n 权重校验失败，请检查模型文件，或按 README 启动备用 V4。', flush=True)
        return 1
    print('B1 · V5n 校验通过。', flush=True)
    # 保留 b1.py 原有工位菜单、全程检测、仿真和控制入口。
    os.execv(sys.executable, [sys.executable, str(Path('tools/b1.py')),
                             '--model', 'src/training_vision/models/b1_v5n.pt',
                             '--imgsz', '640', '--confidence', '0.35', '--guide'])


if __name__ == '__main__':
    raise SystemExit(main())
