# 【文件职责】只读演示观察工具，订阅实际 ROS 反馈并格式化为方便验收的文字。
# 【调用时机】需要独立观察窗口时执行；不参与自动导航或机械臂控制。
# 【输入与输出】输入 ROS 反馈、观察类型；输出关节角度/误差、轨迹目标状态或自主规划日志。
"""多终端演示的只读观察窗口。每次启动只订阅本窗口使用的话题。"""
import argparse
import time

import rclpy
from action_msgs.msg import GoalStatus, GoalStatusArray
from control_msgs.msg import JointTrajectoryControllerState
from rcl_interfaces.msg import Log
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_action_status_default, qos_profile_sensor_data

from arm_pose import JOINT_LABELS, number


# 将 Trajectory feedback 按关节名映射为角度显示。
def arm_angles(msg, field):
    positions = dict(zip(msg.joint_names, getattr(msg, field).positions))
    return '    '.join(f'{label} {number(positions.get(name))}'
                       for name, label in JOINT_LABELS.items())


GOAL_STATES = {
    GoalStatus.STATUS_ACCEPTED: '已接受', GoalStatus.STATUS_EXECUTING: '执行中',
    GoalStatus.STATUS_CANCELING: '正在取消', GoalStatus.STATUS_SUCCEEDED: '成功',
    GoalStatus.STATUS_CANCELED: '已取消', GoalStatus.STATUS_ABORTED: '中止',
}


# 按观察类型订阅对应 ROS 话题，输出指定反馈。
def watch(node, view):
    if view == 'planning':
        # ROS 日志回调，只打印 return_pickup 节点产生的选面、脱困与对准状态。
        def log(msg):
            if msg.name == 'return_pickup':
                print(f'{msg.stamp.sec}.{msg.stamp.nanosec:09d}  {msg.msg}', flush=True)

        node.create_subscription(Log, '/rosout', log, 100)
        return

    if view == 'arm-goals':
        # ROS Action 状态回调，显示轨迹目标 ID 和当前状态。
        def goals(msg):
            for goal in msg.status_list:
                goal_id = bytes(goal.goal_info.goal_id.uuid).hex()[:8]
                print(f'目标 {goal_id}  {GOAL_STATES.get(goal.status, "状态未知")}', flush=True)

        node.create_subscription(GoalStatusArray, '/arm_controller/follow_joint_trajectory/_action/status',
                                 goals, qos_profile_action_status_default)
        return

    field = 'feedback' if view == 'arm-feedback' else 'error'
    title = '实际角度' if field == 'feedback' else '跟踪误差（参考减实际）'
    next_display = 0.

    # 关节控制器反馈回调，显示实际角度或参考减实际的误差。
    def sample(msg):
        # 控制器高频发布。只打印新收到的样本，将屏幕输出限制在每秒四行。
        nonlocal next_display
        now = time.monotonic()
        if now >= next_display:
            stamp = msg.header.stamp
            print(f'{stamp.sec}.{stamp.nanosec:09d}  {title} rad  {arm_angles(msg, field)}', flush=True)
            next_display = now + .25

    node.create_subscription(JointTrajectoryControllerState, '/arm_controller/controller_state',
                             sample, qos_profile_sensor_data)


# 创建观察节点、注册订阅，处理回调直到退出。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('view', choices=('arm-feedback', 'arm-error', 'arm-goals', 'planning'))
    view = parser.parse_args().view
    rclpy.init(args=[])
    node = rclpy.create_node('demo_watch_' + view.replace('-', '_'))
    try:
        watch(node, view)
        print('只读观察已启动，等待本阶段的数据。按 Ctrl+C 退出此窗口。', flush=True)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
