#!/usr/bin/env python3
# 【文件职责】交互驾驶、返程和自主接近公共 ROS 节点；维护实测位姿、地图、传感器互锁和停车状态机。
# 【调用时机】独立 return_home 节点用于复位；正式 B1 的 FineAlign 继承 ReturnHome，调用 drive/tick 执行按键与选面。
# 【输入与输出】订阅关节、里程计、吸盘、深度、雷达；发布底盘 TwistStamped。空载且机械臂归位、反馈新鲜、唯一速度发布者才运动。
"""Record a stationary pose, drive manually, then press r to navigate back."""

from collections import deque
from contextlib import contextmanager
import math
import os
import re
import select
import sys
import termios
import time
import tty

from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from vision_runner import sensor_subscription
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy
from std_msgs.msg import Bool

from local_navigation import LocalMap, ReturnController, TurnCentre, WallTracker, lidar_points, wrap


MAX_SKEW = .15
MAX_AGE = .38
SENSOR_PAUSE = 1.5
SENSOR_GAPS = {f'等待有效的{name}': name for name in ('雷达定位', '深度图')}
DEPTH_TOPIC = '/training/camera/depth_image'
LIDAR_TOPIC = '/training/lidar/points'
CMD = '/diff_drive_controller/cmd_vel'
ARROWS = {'A': '↑', 'B': '↓', 'C': '→', 'D': '←'}
KEYS = {'↑': (1, 0), '↓': (-1, 0), '←': (0, 1), '→': (0, -1),
        'i': (1, 0), ',': (-1, 0), 'j': (0, 1), 'l': (0, -1),
        'u': (1, 1), 'o': (1, -1), 'm': (-1, -1), '.': (-1, 1)}
MANUAL_HELP = ('按住 ↑ ↓ ← → 快速移动。低速微调用 i 前进 / , 后退 / j 左转 / l 右转。'
               'k 或空格停车，q 退出。')
HELP = MANUAL_HELP + 'r 自主复位。'


# 统一 ROS 消息的仿真时间戳（秒）。
def stamp(msg):
    t = msg.header.stamp
    return t.sec + 1e-9 * t.nanosec


# 检查传感器、吸附、机械臂归位与发布者数量；返回拦截运动的原因或 None。
def interlock(now, times, sealed, home_arm, publishers):
    """运动前确认唯一速度发布者、空载、机械臂归位和反馈时效。"""
    if publishers > 1:
        return '请先退出其他底盘控制节点'
    if sealed is None:
        return '等待 /suction/sealed'
    if sealed:
        return '请先放下货物并关闭吸盘'
    for name in ('里程计', '关节', '雷达定位', '深度图'):
        if name not in times or not -.05 <= now - times[name] <= MAX_AGE:
            return f'等待有效的{name}'
        if name == '关节' and not home_arm:
            return '请先将空载机械臂移至 home'
    return ''


# 短时统计有效深度帧及间断，仅用来诊断数据流。
class DepthReport:
    """One short, in-process measurement, with no second subscriber to the images."""

    # 初始化统计起始时间与计数。
    def __init__(self, start):
        self.start = start
        self.frames = self.valid = self.gaps = 0
        self.peak = 0.
        self.stale = False

    # 每次控制周期采样有效深度时效，按窗口生成简报。
    def sample(self, now, last_valid):
        age = now - last_valid
        self.peak = max(self.peak, age)
        if age > MAX_AGE and not self.stale:
            self.gaps += 1
        self.stale = age > MAX_AGE
        elapsed = now - self.start
        if elapsed >= 10.:
            return (f'深度图统计（{elapsed:.1f} 仿真秒）收到 {self.frames} 帧，'
                    f'有效 {self.valid} 帧，最久未更新 {self.peak:.2f} s，'
                    f'超时 {self.gaps} 次')


# 缓存时间戳相近的雷达位姿和深度图，避免 ROS 乱序导致错误投图。
class DepthSync:
    """Match depth to measured poses even when ROS delivers the streams out of order."""

    # 创建两个短队列和状态。
    def __init__(self):
        self.poses = deque(maxlen=6)
        self.pending = deque(maxlen=6)
        self.last_image = None
        self.problem = '尚未收到深度图'

    # 记录雷达定位的时刻和位姿。
    def add_pose(self, t, pose):
        self.poses.append((t, pose))

    # 只缓存时间戳更新的图像。
    def add_image(self, msg):
        t = stamp(msg)
        if self.last_image is None or t > self.last_image:
            self.last_image = t
            self.pending.append(msg)

    # 寻找与深度帧时刻相近的已测位姿，配对后交给地图更新。
    def pairs(self):
        while self.pending and self.poses:
            msg = self.pending[0]
            t = stamp(msg)
            nearest, pose = min(self.poses, key=lambda sample: abs(sample[0] - t))
            if t - nearest > MAX_SKEW:
                self.problem = '等待时间匹配的雷达定位'
                break
            self.pending.popleft()
            if nearest - t > MAX_SKEW:
                self.problem = '深度图与雷达时间不匹配'
                continue
            yield msg, pose

    # 返回深度图未到、超时、时钟或同步问题的诊断文字。
    def status(self, now):
        if self.last_image is None:
            return '尚未收到深度图'
        if now - self.last_image > MAX_AGE:
            return '深度图已超时'
        if self.last_image - now > .05:
            return '深度图时间领先仿真时钟'
        return self.problem or '等待新一帧有效深度图'


# ROS 交互控制节点；以传感器回调和 tick 状态机连接导航算法库。
class ReturnHome(Node):
    help_text = HELP

    # 创建定位器、地图、转心估计、互锁变量和 ROS 订阅/发布者。
    def __init__(self, name='return_home', map_type=LocalMap):
        super().__init__(name)
        self.map_type = map_type
        self.bridge = CvBridge()
        self.sync = DepthSync()
        self.depth_report = None
        self.depth_sub = None
        self.depth_policy = None
        self.lidar_sub = None
        self.lidar_policy = None
        self.waiting = False
        self.pause_since = None
        self.times = {}
        self.sealed = self.k = None
        self.stationary = self.arm_home = False
        self.tracker = WallTracker()
        self.pivot = TurnCentre()
        self.turning = False
        self.map = self.map_type()
        self.controller = None
        self.mode = '初始化'
        self.last_message = ''
        self.motion = (0., 0.)
        self.deadline = self.last_tick = self.last_log = 0.
        self.started = self.settled = None
        self.clock_update = time.monotonic()
        self.cmd = self.create_publisher(TwistStamped, CMD, 1)
        for kind, topic, callback in (
            (Odometry, '/diff_drive_controller/odom', self.odom),
            (JointState, '/joint_states', self.joints),
            (CameraInfo, '/training/camera/camera_info', self.info),
        ):
            self.create_subscription(kind, topic, callback, qos_profile_sensor_data)
        self.create_timer(.5, self.configure_depth)
        self.create_timer(.5, self.configure_lidar)
        self.create_subscription(Bool, '/suction/sealed', self.seal,
                                 QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    # 按实际发布端 QoS 建立/更新深度订阅。
    def configure_depth(self):
        self.depth_sub, self.depth_policy = sensor_subscription(
            self, DEPTH_TOPIC, Image, self.depth, self.depth_sub, self.depth_policy, '深度图')

    # 按实际发布端 QoS 建立/更新雷达订阅。
    def configure_lidar(self):
        self.lidar_sub, self.lidar_policy = sensor_subscription(
            self, LIDAR_TOPIC, PointCloud2, self.cloud, self.lidar_sub, self.lidar_policy, '雷达点云')

    # 里程计回调：读取线/角速度、消息时间戳，判断底盘是否停稳。
    def odom(self, msg):
        twist = msg.twist.twist
        v, w = twist.linear.x, twist.angular.z
        if math.isfinite(v) and math.isfinite(w):
            self.times['里程计'] = stamp(msg)
            self.turning = abs(v) < .005 and abs(w) > .04
            self.stationary = abs(v) < .005 and abs(w) < .015

    # 关节反馈回调：检查四个关节是否在 home 容差内并停稳。
    def joints(self, msg):
        states = dict(zip(msg.name, zip(msg.position, msg.velocity)))
        self.arm_home = all(name in states and abs(states[name][0]) < .02
                            and abs(states[name][1]) < .02
                            for name in (f'arm_{i}_joint' for i in range(1, 5)))
        self.times['关节'] = stamp(msg)

    # 保存当前密封反馈，密封时不得自主移动底盘。
    def seal(self, msg):
        self.sealed = msg.data

    # 保存合法相机内参。
    def info(self, msg):
        if msg.k[0] > 0 and msg.k[4] > 0:
            self.k = msg.k

    # 雷达回调：点云过滤、墙面定位、转心估计、地图更新，保存实测位姿供深度同步。
    def cloud(self, msg):
        if self.mode == '初始化' and not (self.stationary and self.arm_home
                                       and self.sealed is False):
            self.tracker = WallTracker()
            self.map = self.map_type()
            self.sync = DepthSync()
            self.times.pop('雷达定位', None)
            self.times.pop('深度图', None)
            return
        points = lidar_points(read_points_numpy(msg, field_names=['x', 'y', 'z']))
        pose = self.tracker.update(points)
        if pose is not None:
            synced = abs(stamp(msg) - self.times.get('里程计', -1.)) < MAX_SKEW
            self.pivot.observe(pose, self.turning and synced)
            self.map.lidar(pose, points)
            self.times['雷达定位'] = stamp(msg)
            self.sync.add_pose(stamp(msg), pose)
            self.update_depth()

    # 深度图回调：暂存并尝试与位姿配对。
    def depth(self, msg):
        if self.depth_report is not None:
            self.depth_report.frames += 1
        self.sync.add_image(msg)
        self.update_depth()

    # 逐对更新相机占据图和深度有效反馈时间。
    def update_depth(self):
        if self.k is None:
            self.sync.problem = '等待相机内参'
            return
        for msg, pose in self.sync.pairs():
            if msg.encoding not in ('32FC1', '16UC1'):
                self.sync.problem = f'不支持的深度编码 {msg.encoding}'
                continue
            d = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
            if msg.encoding == '16UC1':
                d = d * .001
            if self.map.camera(pose, d, self.k):
                if self.depth_report is not None:
                    self.depth_report.valid += 1
                self.times['深度图'] = stamp(msg)
                self.sync.problem = ''
            else:
                self.sync.problem = '深度图有效像素不足'

    # 输出状态发生变化的提示，避免重复日志。
    def report(self, message):
        if message != self.last_message:
            self.get_logger().info(message)
            self.last_message = message

    # 唯一底盘速度输出函数，带仿真时间戳；不传参数即停车。
    def publish(self, v=0., w=0.):
        msg = TwistStamped()
        msg.header.frame_id = 'base_footprint'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.cmd.publish(msg)

    # 重置当前控制状态、清空手动速度、发送零速并报告原因。
    def stop(self, message):
        self.mode = '手动'
        self.pause_since = None
        self.motion = (0., 0.)
        self.settled = None
        self.publish()
        retry = '。原车位已保留，可按 r 重试。' if self.map_type is LocalMap else '。可按 r 重试。'
        self.report(message + retry)

    # 核心周期：初始化原位/箱顶，手动按键、制动、导航、受阻停车；只有到位并停稳才返回 True。
    def tick(self, key, *, approach=None):
        """Return True once, only after the requested manoeuvre has settled."""
        controller = approach or ReturnController
        task = '选面接近' if approach else '复位'
        anchor = '目标箱跟踪已保留' if approach else '原车位已保留'
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self.last_tick:
            raise RuntimeError('仿真时钟回退，原车位失效，请重新启动')
        if now > self.last_tick:
            self.clock_update = time.monotonic()
        self.last_tick = now
        if self.depth_report is not None:
            summary = self.depth_report.sample(now, self.times['深度图'])
            if summary:
                self.get_logger().info(summary)
                self.depth_report = None
        reason = interlock(now, self.times, self.sealed, self.arm_home,
                           self.count_publishers(CMD))
        if time.monotonic() - self.clock_update > .65:
            reason = '仿真时钟已停止'
        # 互锁未通过时先发送零速度；可短时等待传感器恢复，不能忽视故障继续运行。
        if reason:
            idle = (self.mode == '手动' and self.stationary and not key and not self.waiting
                    and (now >= self.deadline or self.motion == (0., 0.)))
            self.motion = (0., 0.)
            self.settled = None
            if self.mode != '初始化':
                self.publish()
                # Suppress only repeated idle notices. A keypress, any motion or
                # an active return still hits the original 380 ms interlock.
                if (idle and reason in SENSOR_GAPS
                        and MAX_AGE < now - self.times.get(SENSOR_GAPS[reason], -math.inf) < .80):
                    return
                self.waiting = True
                # B1 can recheck a partially travelled retreat after braking.
                # Keep one deadline even when lidar and depth fail in turn.
                if reason == '等待有效的深度图' or (approach and reason in SENSOR_GAPS):
                    if reason == '等待有效的深度图':
                        reason = self.sync.status(now)
                    if self.mode in ('制动', '复位') and not key:
                        if self.pause_since is None:
                            self.pause_since = now
                        if now - self.pause_since < SENSOR_PAUSE:
                            self.report(f'{task}已暂停。{reason}，短时恢复后将停稳复核，k 取消')
                            return
                self.mode = '手动'
                self.pause_since = None
                reason += '，恢复后请重新按键'
            self.report('停车等待。' + reason)
            return
        if self.waiting:
            self.waiting = False
            if self.pause_since is not None and now - self.pause_since < SENSOR_PAUSE and not key:
                # Recreating FaceController here loses the verified forward
                # trace. Its next command checks the remaining sweep at the
                # measured pose against the updated map before any motion.
                if not approach:
                    self.controller = controller(self.tracker.home[2])
                self.mode = '制动'
                self.report('传感器已恢复，停稳后复核剩余路线')
            else:
                self.mode = '手动'
                self.report(f'数据已恢复，{anchor}。{self.help_text}')
            self.pause_since = None
        # 必须先停稳并记住参考位姿；若为 B1，还需确认车前箱顶，再允许手动驾驶。
        if self.mode == '初始化':
            if not self.stationary or self.tracker.pose is None:
                self.settled = None
                return
            self.settled = self.settled or now
            if now - self.settled >= .5:
                if approach and self.map.box.center is None:
                    self.report('等待识别车前的箱顶，请先保持静止')
                    return
                self.mode = '手动'
                self.depth_report = DepthReport(now)
                ready = '已记录车前箱顶位置' if approach else '已记住原车位和朝向'
                self.report(f'{ready}。{self.help_text}')
            return

        if key and key != 'r':
            if self.mode != '手动':
                self.stop(f'{task}已取消')
                return
            if key in ('k', ' '):
                x, y, yaw = self.tracker.pose
                angle = math.degrees(wrap(self.tracker.home[2] - yaw))
                self.report(f'已停车，{anchor}。x={x:+.3f} y={y:+.3f} '
                            f'朝向误差 {angle:+.1f}°。{self.help_text}')
            elif key not in KEYS:
                self.report('未识别按键，已发停车指令。请切换英文输入法或使用方向键。')
            v, w = KEYS.get(key, (0, 0))
            linear, angular = (.10, .50) if key in ARROWS.values() else (.05, .25)
            motion = (linear * v, angular * w)
            if key in KEYS and (now >= self.deadline or motion != self.motion
                                or now - self.last_log >= .75):
                action = {1: '前进', -1: '后退', 0: ''}[v] + {1: '左转', -1: '右转', 0: ''}[w]
                x, y, yaw = self.tracker.pose
                self.get_logger().info(
                    f'收到{action}指令。定位 x={x:+.3f} y={y:+.3f} 朝向={math.degrees(yaw):+.1f}°')
                self.last_log = now
            self.motion = motion
            self.deadline = now + .32
        # 手动运动有短时间期限；按 r 不直接移动，先切换到制动并新建路径控制器。
        if self.mode == '手动':
            if key != 'r':
                self.publish(*(self.motion if now < self.deadline else (0., 0.)))
                return
            self.mode = '制动'
            self.motion = (0., 0.)
            self.settled = None
            self.controller = controller(self.tracker.home[2])
            self.started = now
            self.report(f'正在停车，准备{task}')
        if now - self.started > 120:
            self.stop(f'{task}超时')
            return
        # 在制动阶段持续发送零速度，只有里程计确认停稳才进入自动规划。
        if self.mode == '制动':
            self.publish()
            self.settled = (self.settled or now) if self.stationary else None
            if self.settled and now - self.settled > .45:
                self.mode = '复位'
                self.settled = None
            return

        pose = self.tracker.pose
        # 控制器仅依赖现场障碍地图、实际位姿和转心，返回底盘线速度与角速度。
        v, w = self.controller.command(self.map, pose, self.pivot.offset)
        state = self.controller.state
        if approach and self.controller.needs_brake:
            self.publish()
            self.mode = '制动'
            self.settled = None
            self.report(state)
            return
        goal = ((*self.controller.goal_xy, self.controller.home_yaw)
                if approach else self.tracker.home)
        distance = math.dist(pose[:2], goal[:2])
        angle = math.degrees(wrap(goal[2] - pose[2]))
        errors = f'位置误差 {distance * 100:.1f} cm，朝向误差 {angle:+.1f}°'
        # 发送零速并用实际里程计确认 0.5 s 停稳后再返回成功。
        if state == '到位':
            self.publish()
            self.settled = (self.settled or now) if self.stationary else None
            if self.settled and now - self.settled >= .5:
                self.mode = '手动'
                self.report(f'{task}成功。' + errors + '。')
                return True
            return
        self.settled = None
        if self.controller.blocked:
            self.stop(f'{state}。{self.map.clearance(pose)}')
            return
        self.publish(v, w)
        if state != self.last_message or now - self.last_log > 1.:
            self.get_logger().info(f'{state}。{errors}，x={pose[0]:+.3f} y={pose[1]:+.3f} '
                                   f'转心偏移={self.pivot.offset:.3f} m，v={v:.3f} w={w:.3f}')
            self.last_message, self.last_log = state, now


# 非阻塞读取键盘，清空重复字符，支持方向键和停车键。
def read_key():
    # Drain autorepeat at once so an old forward key cannot delay braking.
    if not select.select([sys.stdin], [], [], 0)[0]:
        return ''
    data = os.read(sys.stdin.fileno(), 4096)
    if not data:
        raise RuntimeError('控制终端已断开')
    # Decode normal and application-mode cursor keys before folding case.
    keys = re.sub(r'\x1b(?:\[|O)([ABCD])', lambda m: ARROWS[m[1]], data.decode(errors='replace'))
    keys = keys.translate(str.maketrans('IJKLQ，', 'ijklq,'))
    # Partial or unknown escape sequence: never interpret its tail as motion.
    last = '\x1b' if '\x1b' in keys else keys[-1:]
    return next((k for k in 'qk ' if k in keys), last)


# 上下文管理器；临时启用逐字符键盘输入，退出时恢复终端。
@contextmanager
def keyboard():
    settings = termios.tcgetattr(sys.stdin)
    try:
        tty.setcbreak(sys.stdin)
        yield
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


# 循环读取按键、spin_once 和 tick；stop_on_return 时在自动接近完成后退出到微调。
def drive(node, *, stop_on_return=False):
    next_tick = 0.
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.01)
        if time.monotonic() < next_tick:
            continue
        key = read_key()
        if key == 'q':
            return False
        if node.tick(key):
            if stop_on_return:
                return True
            node.report(node.help_text)
        next_tick = time.monotonic() + .05
    return False


# 独立返程节点入口；异常或退出时清理并停车。
def main():
    if not sys.stdin.isatty():
        sys.exit('请在交互式终端直接运行')
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = ReturnHome()
    try:
        with keyboard():
            drive(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish()
            node.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
