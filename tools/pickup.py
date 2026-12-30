"""A4: approach an aligned box, settle, then enable suction. No automatic lift."""
import argparse
import sys
import time

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rosidl_runtime_py.set_message import set_message_fields
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from std_srvs.srv import SetBool

from arm_pose import POSE_LABELS, joint_report, make_goal, report_gap, trajectory_result
from demo_steps import next_step


def settled_at(msg, targets):
    """Match by name, reject absent feedback and NaNs."""
    joints = {n: (p, v) for n, p, v in zip(msg.name, msg.position, msg.velocity)}
    return all(n in joints and abs(joints[n][0] - target) <= 0.001
               and abs(joints[n][1]) <= 0.01 for n, target in targets.items())


class Pickup:
    def __init__(self, node):
        self.node = node
        self.sealed = None
        self.targets = {}
        self.since = None
        self.last_ns = None
        self.ready = False
        self.latest_joint = None
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        node.create_subscription(Bool, '/suction/sealed', self.on_seal, qos)
        node.create_subscription(JointState, '/joint_states', self.on_joint, qos_profile_sensor_data)
        self.valve = node.create_client(SetBool, '/suction/set')
        self.arm = ActionClient(node, FollowJointTrajectory, '/arm_controller/follow_joint_trajectory')

    def on_seal(self, msg):
        self.sealed = msg.data

    def on_joint(self, msg):
        # 关节同时满足位置和速度阈值，且连续 0.2 秒，才确认停稳。
        self.latest_joint = msg
        if not self.targets:
            return
        stamp = msg.header.stamp
        ns = stamp.sec * 10**9 + stamp.nanosec
        if not settled_at(msg, self.targets):
            self.since = None
        elif self.since is None or not 0 < ns - self.last_ns <= 100_000_000:
            self.since = ns
        self.last_ns = ns
        self.ready = self.since is not None and ns - self.since >= 200_000_000

    def wait(self, condition, label, timeout=8):
        deadline = time.monotonic() + timeout
        while not condition():
            if time.monotonic() >= deadline:
                raise RuntimeError(f'超时：{label}。请检查仿真和节点状态。')
            rclpy.spin_once(self.node, timeout_sec=0.1)

    def result(self, future, label, timeout=8):
        self.wait(future.done, label, timeout)
        return future.result()

    def suction(self, enabled):
        response = self.result(self.valve.call_async(SetBool.Request(data=enabled)), '/suction/set')
        if not response.success:
            raise RuntimeError(response.message)

    def move(self, name):
        print(f'【轨迹目标】{POSE_LABELS[name]}（{name}），计划执行时间 5 秒', flush=True)
        goal = FollowJointTrajectory.Goal()
        set_message_fields(goal, make_goal(name))
        pending = self.arm.send_goal_async(goal)
        try:
            handle = self.result(pending, '接收轨迹')
            if not handle.accepted:
                raise RuntimeError(f'{POSE_LABELS[name]}（{name}）轨迹被拒绝')
            result = self.result(handle.get_result_async(), name, 30)
        except (Exception, KeyboardInterrupt):
            # A stop can arrive before the action server acknowledges the goal.
            if rclpy.ok():
                self.cancel_motion(pending)
            raise
        if result.status != GoalStatus.STATUS_SUCCEEDED or result.result.error_code != 0:
            status = {GoalStatus.STATUS_ABORTED: 'ABORTED',
                      GoalStatus.STATUS_CANCELED: 'CANCELED',
                      GoalStatus.STATUS_SUCCEEDED: 'SUCCEEDED'}.get(result.status, str(result.status))
            print(trajectory_result(status, result.result.error_code), flush=True)
            raise RuntimeError(f'{POSE_LABELS[name]}（{name}）执行失败：{result.result.error_string}')
        print(f'{POSE_LABELS[name]} {trajectory_result("SUCCEEDED", 0)}', flush=True)
        return goal.trajectory

    def cancel_motion(self, pending):
        if not pending.done():
            rclpy.spin_until_future_complete(self.node, pending, timeout_sec=1.)
        if pending.done() and not pending.exception():
            handle = pending.result()
            if not handle.accepted:
                return
            cancelled = handle.cancel_goal_async()
            rclpy.spin_until_future_complete(self.node, cancelled, timeout_sec=1.)
            if cancelled.done() and not cancelled.exception() and cancelled.result().goals_canceling:
                print('控制器已接受取消轨迹请求。', flush=True)
                return
        print('未确认取消轨迹，请检查机械臂是否停稳。', flush=True)

    def settle(self, trajectory, name):
        self.since = self.last_ns = None
        self.ready = False
        self.targets = dict(zip(trajectory.joint_names, trajectory.points[-1].positions, strict=True))
        self.wait(lambda: self.ready, f'四关节在 {POSE_LABELS[name]} 停稳')
        print(joint_report(self.latest_joint, self.targets), flush=True)

    def run(self):
        self.wait(lambda: self.sealed is not None, '初始密封反馈')
        if self.sealed:
            raise RuntimeError('已经吸住物资，保持原状。请在空载固定工位开始。')
        self.wait(lambda: self.valve.service_is_ready() and self.arm.server_is_ready(),
                  '吸盘服务和机械臂控制器')
        if self.sealed:
            raise RuntimeError('检测到已有吸附，保持原状')
        # 空载时先关闭吸盘，避免下降途中提前吸附。
        self.suction(False)
        self.move('approach')
        self.settle(self.move('pickup'), 'pickup')
        if self.sealed:
            raise RuntimeError('检测到提前吸附，请检查是否有其他程序控制吸盘')
        print('四关节已停稳，开启吸盘。', flush=True)
        self.suction(True)
        self.wait(lambda: self.sealed, '/suction/sealed 未确认密封')
        print('sealed: true，保持抓取姿态，未执行抬升。', flush=True)


def main(argv=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', choices=('a4', 'b1'), help='演示阶段，用于输出下一步提示')
    args = parser.parse_args(argv)
    rclpy.init()
    node = rclpy.create_node('pickup_after_settle')
    try:
        Pickup(node).run()
    except (RuntimeError, KeyboardInterrupt) as exc:
        print(f'未完成：{exc}。请先检查机械臂和吸盘状态，勿抬升。')
        return 1
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    report_gap('吸附后')
    option = f' --demo {args.demo}' if args.demo else ''
    next_step(2, '已确认密封。核对箱体编号和 1–13 mm 间隙后，单独执行抬升。',
              f'python3 tools/arm_pose.py lift{option}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
