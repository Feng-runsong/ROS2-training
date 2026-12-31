#!/usr/bin/env python3
# 【文件职责】基础视觉闭环对准节点，另含可选的转动搜索；与正式 B1 的避障选面微调流程区别使用。
# 【调用时机】手动运行 ros2 run training_vision align_cargo 时，由定时器周期调用 control；正式 B1 使用 tools/realign_tool.py。
# 【输入与输出】输入 /vision/target_point，搜索模式额外使用检测、深度和里程计；输出 /diff_drive_controller/cmd_vel，不控制吸盘。

import math
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from geometry_msgs.msg import PointStamped, TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray


# 将数值限制在上下限，防止比例控制速度过大。
def clamp(value, low, high):
    return max(low, min(high, value))


# 把 ROS 时间戳转换为秒。
def stamp_seconds(msg):
    stamp = msg.header.stamp
    return stamp.sec + stamp.nanosec * 1e-9


# 可选搜索状态机；未确认近处目标前只允许受限转向。
class TargetSearch:
    """Opt-in acquisition. Only a confirmed target permits translation."""

    # 初始化转向方向、搜索计时和传感器反馈。
    def __init__(self, node, turn_left):
        self.turn = 0.25 if turn_left else -0.25
        self.start = self.previous = None
        self.detection = self.depth = self.odom = 0.0
        self.rotation = self.distance = 0.0
        self.last_point = None
        self.hits = 0
        self.locked = False
        self.side = 0
        self.recovery_start = None
        self.recovery_turn = 0.0
        self.retries = 0
        self.last_seen = None
        self.failure = None
        self.state = ''
        self.log = node.get_logger()
        self.subscriptions = [
            node.create_subscription(Detection2DArray, '/vision/detections',
                                     self.on_detection, qos_profile_sensor_data),
            node.create_subscription(Image, '/training/camera/depth_image',
                                     self.on_depth, qos_profile_sensor_data),
            node.create_subscription(Odometry, '/diff_drive_controller/odom',
                                     self.on_odom, qos_profile_sensor_data),
        ]

    # 保存检测消息时间戳。
    def on_detection(self, msg):
        self.detection = stamp_seconds(msg)

    # 保存深度图时间戳。
    def on_depth(self, msg):
        self.depth = stamp_seconds(msg)

    # 从真实里程计反馈跟踪转角/转动状态。
    def on_odom(self, msg):
        t = stamp_seconds(msg)
        twist = msg.twist.twist
        v, w = twist.linear.x, twist.angular.z
        if not math.isfinite(v) or not math.isfinite(w):
            self.failure = 'Invalid wheel feedback'
            return
        if self.odom and t > self.odom:
            dt = t - self.odom
            self.rotation += abs(w) * dt
            self.distance += abs(v) * dt
            # Compare detections in the moving base frame, including on a retry.
            # This prediction is never a target for forward motion.
            if self.locked:
                x, y, z = self.last_point
                c, s = math.cos(w * dt), math.sin(w * dt)
                x -= v * dt
                self.last_point = (c * x + s * y, c * y - s * x, z)
        self.odom = t

    # 状态变化时才输出日志，避免刷屏。
    def state_change(self, name):
        if name != self.state:
            self.log.info(name)
            self.state = name

    # 按距离逐渐缩小横向偏置，处理抬起机械臂遮挡视野的问题。
    def lateral_goal(self, x, target_x):
        # At range, the raised arm obscures the upper centre of the RGB-D view.
        # Keep the box on its acquired side until it is visible below the arm.
        centre_at = max(0.62, target_x + 0.05)
        offset = 0.85 * (x - centre_at)
        slope = self.side * 0.85 if 0 < offset < 0.24 else 0.0
        return self.side * clamp(offset, 0.0, 0.24), slope

    # 丢失目标后进入受限恢复搜索。
    def recover(self, now):
        x, y, _ = self.last_point
        if not self.side or x <= 0.70 or now - self.last_seen < 0.6:
            return 0.0
        if self.recovery_start is None:
            if self.retries >= 2:
                return 0.0
            self.retries += 1
            self.recovery_start = self.rotation
            # Turn away from the centre occlusion, or back from the image edge.
            sign = -self.side if abs(y) < 0.25 else self.side
            self.recovery_turn = 0.15 * sign
        if self.rotation - self.recovery_start >= 0.22:
            return 0.0
        return self.recovery_turn

    # 根据新鲜定位、传感器时效和互锁决定搜索转速或交给视觉跟踪。
    def step(self, now, sample, blocked):
        # Return a turn rate with zero translation, or None to run visual servoing.
        if self.start is None:
            self.start = now
        if self.previous is not None and now < self.previous:
            self.failure = 'Simulation clock reset'
        self.previous = now
        elapsed = now - self.start
        if elapsed >= 55:
            self.failure = 'Alignment timed out (55 s)'
        elif self.distance >= 1.0:
            self.failure = 'Wheel travel limit reached (1 m)'
        elif self.rotation >= 2 * math.pi:
            self.failure = 'Wheel rotation limit reached (360 deg)'
        elif self.locked and now - self.last_seen > 3.0:
            self.failure = 'Lost target after lock'
        if self.failure:
            return 0.0

        for name, t in (('detection', self.detection), ('depth', self.depth), ('odom', self.odom)):
            if t <= 0 or not -0.05 <= now - t <= 0.3:
                blocked = f'waiting for {name}'
                break
        if blocked:
            self.hits = 0
            self.state_change(f'STOP: {blocked}')
            return 0.0

        if sample is None:
            self.hits = 0
            if self.locked or elapsed < 0.6:
                turn = self.recover(now) if self.locked else 0.0
                self.state_change('RECOVER: turning in place' if turn else 'STOP: waiting for target')
                return turn
            self.state_change('SEARCH: turning in place')
            return self.turn

        x, y, z, fresh = sample
        if fresh:
            if self.last_point and math.dist((x, y, z), self.last_point) > 0.18:
                self.hits = 0
                if self.locked:
                    self.state_change('STOP: inconsistent target')
                    return 0.0
            self.last_point = (x, y, z)
            self.last_seen = now
            self.hits += 1
        if self.hits < 3:
            self.state_change('STOP: confirming target')
            return 0.0
        if not self.locked and (x > 0.85 or (x > 0.70 and abs(y) > 0.06)):
            self.side = 1 if y >= 0 else -1
        self.locked = True
        self.recovery_start = None
        self.state_change('TRACK: visual alignment')
        return None


# ROS 基础对准节点，保存目标、稳定帧计数和速度发布器。
class CargoAligner(Node):

    # 声明参数、创建目标订阅和速度发布者、启动控制定时器。
    def __init__(self):
        super().__init__('cargo_aligner')

        self.declare_parameter('target_x', 0.466)
        search = self.declare_parameter('search', False).value
        turn_left = self.declare_parameter('search_left', False).value
        self.search = TargetSearch(self, turn_left) if search else None
        self.failed = False

        self.target = None
        self.received_at = 0.0
        self.stable_count = 0
        self.last_stamp = None
        self.finished = False

        self.sub = self.create_subscription(
            PointStamped,
            '/vision/target_point',
            self.target_callback,
            10,
        )

        self.pub = self.create_publisher(
            TwistStamped,
            '/diff_drive_controller/cmd_vel',
            10,
        )

        self.timer = self.create_timer(0.1, self.control)

        self.get_logger().info('Visual alignment started')

    # 收到三维点时更新目标以及墙钟接收时间。
    def target_callback(self, msg):
        self.target = msg
        self.received_at = time.monotonic()

    # 构造带仿真时间戳的 TwistStamped；默认零速度用于停车。
    def command(self, linear=0.0, angular=0.0):

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_footprint'

        msg.twist.linear.x = float(linear)
        msg.twist.angular.z = float(angular)

        self.pub.publish(msg)

    # 检查消息年龄、坐标系、时间倒退、数值及目标范围，返回三维点和新帧标志。
    def sample(self, now):
        if self.target is None or time.monotonic() - self.received_at > 0.7:
            return None
        if self.target.header.stamp.sec < 0:
            return None
        stamp = Time.from_msg(self.target.header.stamp)
        age = (now - stamp).nanoseconds / 1e9
        if (self.target.header.frame_id != 'base_footprint' or stamp.nanoseconds <= 0
                or not -0.05 <= age <= 0.3
                or (self.last_stamp is not None and stamp.nanoseconds < self.last_stamp)):
            return None
        fresh = stamp.nanoseconds != self.last_stamp
        self.last_stamp = stamp.nanoseconds
        p = self.target.point
        x, y, z = p.x, p.y, p.z
        if not all(math.isfinite(v) for v in (x, y, z)):
            return None
        if not (x > 0.30 and 0.0 <= z < 0.25):
            return None
        return x, y, z, fresh

    # 每 0.1 s 检查目标，先处理失效/搜索，再按前后和横向误差给出受限速度；连续新帧合格后结束。
    def control(self):
        if self.finished:
            self.command()
            return

        target_x = self.get_parameter('target_x').value
        if not math.isfinite(target_x) or not 0.30 < target_x < 1.20:
            self.command()
            self.stable_count = 0
            return

        now = self.get_clock().now()
        sample = self.sample(now)
        if self.search:
            blocked = None
            if self.count_publishers('/vision/target_point') != 1:
                blocked = 'expected one target locator'
            # Malformed or delayed points arriving continuously are a sensor fault.
            if (sample is None and self.target is not None
                    and time.monotonic() - self.received_at < 0.3):
                blocked = 'invalid or delayed target point'
            if sample is not None:
                x, _, z, _ = sample
                # Scan past distant boxes and ground hits at the image edge.
                if x >= 1.20 or (x > 0.80 and z <= 0.08):
                    if self.search.locked:
                        blocked = 'target outside tracking range'
                    sample = None
                elif z <= (0.08 if x > 0.55 else 0.15):
                    blocked = 'target below tracking height'
            if self.count_publishers('/diff_drive_controller/cmd_vel') > 1:
                self.search.failure = 'Another velocity publisher is active'
            turn = self.search.step(now.nanoseconds / 1e9, sample, blocked)
            if turn is not None:
                self.stable_count = 0
                self.command(0.0, turn)
                if self.search.failure:
                    self.get_logger().error(f'ALIGNMENT STOPPED: {self.search.failure}')
                    self.failed = self.finished = True
                return
        elif sample is None or sample[0] >= 1.20 or sample[2] <= 0.15:
            self.command()
            self.stable_count = 0
            self.get_logger().warn('Target unavailable: STOP', throttle_duration_sec=2.0)
            return
        x, y, z, fresh = sample
        dx = x - target_x
        dy = y

        # 合格窗口为前后 1.5 cm、横向 1.2 cm；必须使用不同时间戳的 6 帧，而不是同一帧重复计数。
        if abs(dx) < 0.015 and abs(dy) < 0.012 and z > 0.15:

            self.command()

            if fresh:
                self.stable_count += 1

            if self.stable_count >= 6:
                self.finished = True
                self.get_logger().info(
                    f'ALIGNMENT SUCCEEDED: dx={dx:.4f} m, dy={dy:.4f} m, '
                    f'stable={self.stable_count}'
                )
            return

        self.stable_count = 0

        goal_y, slope = self.search.lateral_goal(x, target_x) if self.search else (0.0, 0.0)
        steering_error = y - goal_y
        angle = math.atan2(steering_error, x)

        # 按 atan2 横向偏角生成角速度，按距离误差生成线速度；两者都限幅。
        angular = clamp(1.5 * angle, -0.35, 0.35)
        linear = clamp(0.9 * dx, -0.10, 0.10)

        # During acquisition, face the box first and approach low points slowly.
        lateral_limit = 0.04 if self.search else 0.06
        if abs(steering_error) > lateral_limit or abs(dx) < 0.015:
            linear = 0.0
        elif self.search and (z <= 0.15 or goal_y):
            linear = clamp(linear, -0.06, 0.06)

        if abs(steering_error) < 0.012:
            angular = 0.0
        # As we approach, steer into the narrowing lateral offset.
        if linear and slope:
            angular = clamp(angular + linear * slope / (x + slope * y), -0.35, 0.35)

        self.command(linear, angular)

        detail = f', goal_y={goal_y:.3f}, z={z:.3f}' if self.search else ''
        self.get_logger().info(
            f'dx={dx:.3f}, dy={dy:.3f}, '
            f'v={linear:.3f}, w={angular:.3f}{detail}',
            throttle_duration_sec=0.5,
        )


# 初始化、spin_once 处理回调，退出前发布零速度并销毁节点。
def main():
    rclpy.init()
    node = CargoAligner()

    try:
        while rclpy.ok() and not node.finished:
            rclpy.spin_once(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            if rclpy.ok():
                node.command()
        finally:
            node.destroy_node()
            rclpy.try_shutdown()

    return 0 if node.finished and not node.failed else 1


if __name__ == '__main__':
    raise SystemExit(main())
