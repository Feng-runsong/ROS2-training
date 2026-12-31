# 【文件职责】A3 四关节轨迹执行工具，也供 A4 和 B1 的独立抬升使用。
# 【调用时机】demo.py a3 中按 a/l，或 A4/B1 密封确认后按 l；也能独立执行 python3 tools/arm_pose.py lift 等。
# 【输入与输出】读取 pickup_poses.yaml，将四关节角度转成 FollowJointTrajectory 目标；读取动作状态、误差和实际关节反馈。
"""Send a named 5-second arm trajectory and report its result in Chinese."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import yaml

from demo_steps import next_step, restart_stage, stage_session


POSES = Path(__file__).resolve().parents[1] / 'src/training_control/config/pickup_poses.yaml'
POSE_LABELS = {'home': '初始姿态', 'approach': '接近姿态',
               'pickup': '吸取姿态', 'lift': '抬升姿态'}
JOINT_LABELS = {
    'arm_1_joint': '关节1 底座回转',
    'arm_2_joint': '关节2 肩部俯仰',
    'arm_3_joint': '关节3 肘部俯仰',
    'arm_4_joint': '关节4 腕部俯仰',
}
STATUS_LABELS = {'SUCCEEDED': '成功', 'ABORTED': '中止',
                 'CANCELED': '已取消', 'REJECTED': '目标被拒绝'}
POSITION_TOLERANCE = .03


# 轨迹结束后运行独立只读间隙诊断，不将 Gazebo 真值用于控制。
def report_gap(stage):
    """Run the read-only Gazebo diagnostic separately after the action has ended."""
    script = Path(__file__).resolve().with_name('suction_gap.py')
    try:
        result = subprocess.run(
            [sys.executable, str(script), '--once', '--cargo', 'auto'],
            capture_output=True, text=True, timeout=8)
        message = result.stdout.strip() or '间隙未知，请检查 Gazebo 和 Python 环境。'
    except subprocess.TimeoutExpired:
        message = '间隙未知，等待 Gazebo 位姿超时。'
    except OSError as exc:
        message = f'无法启动间隙测量，{exc}'
    print(f'【{stage}】{message}', flush=True)


# 读取指定预设姿态，构造 5 秒四关节轨迹目标字典。
def make_goal(pose):
    config = yaml.safe_load(POSES.read_text())
    return {'trajectory': {
        'joint_names': config['joint_names'],
        'points': [{'positions': config[pose], 'time_from_start': {'sec': 5}}],
    }}


# 提取轨迹最后一点的关节名和期望角度映射。
def goal_targets(goal):
    trajectory = goal['trajectory']
    return dict(zip(trajectory['joint_names'], trajectory['points'][-1]['positions'],
                    strict=True))


# 按关节名读取实际位置与速度，允许缺失值。
def joint_feedback(msg):
    if msg is None:
        return {}
    return {
        name: (msg.position[i] if i < len(msg.position) else None,
               msg.velocity[i] if i < len(msg.velocity) else None)
        for i, name in enumerate(msg.name)
    }


# 判断反馈值是否存在、有限。
def valid(value):
    return value is not None and math.isfinite(value)


# 统一终端数值格式。
def number(value):
    return f'{value:+.5f}' if valid(value) else '—'


# 格式化实际关节角和速度；有目标时计算差值与容差结果。
def joint_report(msg, targets=None):
    """Format a real feedback sample and optionally compare with a preset."""
    feedback = joint_feedback(msg)
    lines = ['【机械臂四关节实际反馈】 /joint_states']
    if msg is None:
        lines.append('  未收到关节状态，等待超时。')
    lines.append('  角度及误差单位 rad，转速单位 rad/s')
    errors = []
    for name, label in JOINT_LABELS.items():
        position, velocity = feedback.get(name, (None, None))
        title = f'  {label} ({name})'
        if targets is None:
            lines.append(title)
            lines.append(f'    实际 {number(position)}    转速 {number(velocity)}')
        else:
            target = targets.get(name)
            error = position - target if valid(position) and valid(target) else None
            errors.append(error)
            result = '待确认' if error is None else '达标' if abs(error) <= POSITION_TOLERANCE else '超差'
            lines.append(f'{title}  {result}  目标 {number(target)}   实际 {number(position)}   '
                         f'误差 {number(error)}   转速 {number(velocity)}')

    if targets is not None:
        if not all(valid(error) for error in errors):
            lines.append('  位置验收：反馈不完整，无法确认四关节误差。')
        else:
            maximum = max(abs(error) for error in errors)
            result = '通过' if maximum <= POSITION_TOLERANCE else '未通过'
            lines.append(f'  位置验收：{result}，最大绝对误差 {maximum:.5f} rad'
                         f'（容差 {POSITION_TOLERANCE:.2f} rad）')
    return '\n'.join(lines)


# 短时间订阅 joint_states 取得新反馈，不发送控制指令。
def read_joint_state(timeout=3.):
    """Wait for fresh ROS feedback without sending any controller commands."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import JointState

    latest = None

    # 收到真实 joint_states 后缓存当前关节反馈，让等待循环取得新数据。
    def receive(msg):
        nonlocal latest
        latest = msg

    rclpy.init(args=[])
    node = rclpy.create_node('arm_pose_feedback')
    try:
        node.create_subscription(JointState, '/joint_states', receive, qos_profile_sensor_data)
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
            feedback = joint_feedback(latest)
            if all(name in feedback and all(valid(v) for v in feedback[name])
                   for name in JOINT_LABELS):
                break
        return latest
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


# 读取、打印实际关节反馈，必要时核对目标误差。
def report_joints(targets=None):
    try:
        msg = read_joint_state()
    except (ImportError, RuntimeError, OSError) as exc:
        print(f'【机械臂四关节实际反馈】读取失败，{exc}。请检查 ROS 环境。', flush=True)
        return False
    print(joint_report(msg, targets), flush=True)
    feedback = joint_feedback(msg)
    complete = all(name in feedback and all(valid(v) for v in feedback[name])
                   for name in JOINT_LABELS)
    if not complete or targets is None:
        return complete
    return all(valid(targets.get(name)) and
               abs(feedback[name][0] - targets[name]) <= POSITION_TOLERANCE
               for name in JOINT_LABELS)


# 把 Action 终态与控制器 error_code 组合为验收状态。
def trajectory_result(status, error_code):
    label = STATUS_LABELS.get(status, '状态未确认')
    if status == 'SUCCEEDED' and error_code != 0:
        label = '未通过，控制器返回异常'
    code = error_code if error_code is not None else '未返回'
    return f'【轨迹执行结果】{label}（{status or "UNKNOWN"}），控制器错误码 {code}（error_code: {code}）'


# 发送 ROS 轨迹 Action、等待终态并核对反馈；中断/失败不会被当作成功。
def execute_goal(pose, goal, demo=None):
    targets = goal_targets(goal)
    print(f'【轨迹目标】{POSE_LABELS[pose]}（{pose}），计划执行时间 5 秒', flush=True)
    command = [
        'ros2', 'action', 'send_goal', '/arm_controller/follow_joint_trajectory',
        'control_msgs/action/FollowJointTrajectory', json.dumps(goal, allow_nan=False),
    ]

    # Jazzy send_goal can exit normally even for a rejected or aborted goal.
    status = None
    code = None
    raw = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True,
                          env={**os.environ, 'PYTHONUNBUFFERED': '1'}) as process:
        for line in process.stdout:
            detail = line.strip()
            raw.append(detail)
            if detail.startswith('Goal finished with status:'):
                status = detail.split(':', 1)[1].strip()
            elif detail.startswith('error_code:'):
                try:
                    code = int(detail.split(':', 1)[1].strip())
                except ValueError:
                    code = None
            elif detail == 'Goal was rejected.':
                status = 'REJECTED'

    print(trajectory_result(status, code), flush=True)
    ok = process.returncode == 0 and status == 'SUCCEEDED' and code == 0
    if not ok:
        print('轨迹未确认成功，请检查控制器。原始状态如下。', flush=True)
        print('\n'.join(raw), flush=True)

    # The feedback is a separate read-only sample after the action has ended.
    feedback_ok = report_joints(targets)
    if not ok:
        return process.returncode or 1
    if pose == 'lift' and demo != 'a3':
        report_gap('抬升后')
    option = f' --demo {demo}' if demo else ''
    if not feedback_ok:
        if stage_session():
            print('四关节位置验收未通过。', flush=True)
        next_step(2, '轨迹已结束，关节位置尚未验收，请只读复核。',
                  f'python3 tools/arm_pose.py status --target {pose}{option}')
        return 1 if demo else 0
    if demo == 'a3' and pose == 'approach':
        next_step(2, '接近姿态验收通过，执行 A3 抬升姿态（空载）。',
                  'python3 tools/arm_pose.py lift --demo a3')
    elif demo in ('a4', 'b1') and pose == 'lift':
        next_step(3, '核对密封并在 Gazebo 确认离地。',
                  f'python3 tools/demo.py verify-lift --task {demo}')
    else:
        next_step(2, '轨迹和关节验收通过，可只读复核当前姿态。',
                  f'python3 tools/arm_pose.py status --target {pose}{option}')
        if pose == 'lift' and demo is None:
            next_step(3, '若本轮为带载抬升，核对吸盘密封及箱体离地。',
                      'python3 tools/demo.py verify-lift')
    return 0


# 解析姿态、读取目标、执行动作及输出下一阶段提示。
def main():
    parser = argparse.ArgumentParser(description='执行机械臂预设轨迹或查看四关节状态')
    parser.add_argument('pose', choices=[*POSE_LABELS, 'status'])
    parser.add_argument('--dry-run', action='store_true', help='只打印轨迹参数')
    parser.add_argument('--target', choices=POSE_LABELS,
                        help='status 模式下与指定姿态比较')
    parser.add_argument('--demo', choices=('a3', 'a4', 'b1'), help='演示阶段，用于输出下一步提示')
    args = parser.parse_args()
    if args.pose == 'status':
        if args.dry_run:
            parser.error('status 已是只读模式，无需 --dry-run')
        targets = goal_targets(make_goal(args.target)) if args.target else None
        print('只读复核四关节反馈。', flush=True)
        try:
            if not report_joints(targets):
                return 1
            if args.demo == 'a3' and args.target == 'approach':
                next_step(2, '接近姿态已通过复核，执行空载抬升。',
                          'python3 tools/arm_pose.py lift --demo a3')
            elif args.demo == 'a3' and args.target == 'lift':
                restart_stage('a4', 'A3 轨迹验收完成，启动 A4 固定工位抓取。')
            elif args.demo in ('a4', 'b1') and args.target == 'lift':
                next_step(3, '抬升姿态已复核，请核对密封和离地。',
                          f'python3 tools/demo.py verify-lift --task {args.demo}')
            return 0
        except KeyboardInterrupt:
            return 130
    if args.target:
        parser.error('--target 仅用于 status 模式')
    goal = make_goal(args.pose)
    if args.dry_run:
        print(json.dumps(goal, allow_nan=False))
        return 0
    try:
        return execute_goal(args.pose, goal, args.demo)
    except (OSError, KeyboardInterrupt) as exc:
        print(f'操作已中断或无法启动，{exc}。请检查机械臂实际状态。', flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
