# 【文件职责】A2 实时监控面板：四轮反馈、里程计、速度命令和超时停车判据。
# 【调用时机】demo.py a2 按 d 或手动执行；--drive 模式另外启动官方 teleop_twist_keyboard。
# 【输入与输出】监控本身只订阅 cmd_vel、joint_states、odom；键盘子进程负责发布控制命令。
"""Read-only A2 dashboard for the keyboard command, wheel states and feedback odometry."""
import argparse
import math
import subprocess
import sys
import termios
import time
from pathlib import Path

from ament_index_python.packages import get_package_prefix
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from sensor_msgs.msg import JointState

from check_stop import StopCheck, stamp
from demo_steps import show_stage


BASE = '/diff_drive_controller/'
WHEELS = (
    ('左前', 'front_left_wheel_joint'),
    ('右前', 'front_right_wheel_joint'),
    ('左后', 'rear_left_wheel_joint'),
    ('右后', 'rear_right_wheel_joint'),
)
REFRESH = .1
STALE = .6


# 把合法数值格式化，缺失或非法值显示占位。
def number(value, digits=3):
    return f'{value:+.{digits}f}' if value is not None and math.isfinite(value) else '—'


# 按关节名字索引位置/速度；不假定 ROS 数组顺序或长度。
def joint_values(msg):
    """JointState arrays may be empty and joint order is not guaranteed."""
    if msg is None:
        return {}
    return {
        name: (msg.position[i] if i < len(msg.position) else None,
               msg.velocity[i] if i < len(msg.velocity) else None)
        for i, name in enumerate(msg.name)
    }


# 归一化四元数并转航向角度。
def yaw_degrees(q):
    norm = math.sqrt(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w)
    if not math.isfinite(norm) or norm < 1e-9:
        return None
    x, y, z, w = (v / norm for v in (q.x, q.y, q.z, q.w))
    return math.degrees(math.atan2(2*(w*z + x*y), 1-2*(y*y + z*z)))


# 根据实际 v、w 速度阈值输出前进、后退、转向、停车等文字。
def motion_label(v, w):
    if not (math.isfinite(v) and math.isfinite(w)):
        return '反馈无效'
    linear = '前进' if v >= .01 else '后退' if v <= -.01 else ''
    angular = '左转' if w >= .02 else '右转' if w <= -.02 else ''
    return ' / '.join(part for part in (linear, angular) if part) or '停止'


# 缓存各类反馈，委托 StopCheck 完成超时停车测量。
class DriveMonitor:
    # 初始化缓存、消息接收时间和停车测量器。
    def __init__(self):
        self.cmd = None
        self.joints = None
        self.odom = None
        self.joint_received = self.odom_received = None
        self.publishers = 0
        self.stop = StopCheck(verbose=False)

    # 记录速度发布者数量，如果现有测试与多个发布者混杂则标记无效。
    def set_publishers(self, count):
        self.publishers = count
        if count != 1 and self.pending:
            self.stop.result = (False, '速度发布者数量变化，重新测试')

    # 是否正在等待一轮超时停车结果。
    @property
    def pending(self):
        return self.stop.start is not None and self.stop.result is None

    # 速度命令回调，记录最近指令，只对单一发布者启动测量。
    def command(self, msg):
        self.cmd = msg
        if self.publishers != 1:
            return
        v, w = msg.twist.linear.x, msg.twist.angular.z
        forward = math.isfinite(v) and v >= .05 and w == 0 and stamp(msg) > 0
        if forward and self.stop.result is not None:
            self.stop = StopCheck(verbose=False)
        self.stop.command(msg)

    # 关节状态回调，记录反馈及时性。
    def receive_joints(self, msg):
        self.joints = msg
        self.joint_received = time.monotonic()

    # 里程计回调，处理仿真时间倒退和停车测量。
    def receive_odom(self, msg):
        if self.odom is not None and stamp(msg) < stamp(self.odom):
            # A new simulation invalidates the old timestamps and test.
            self.cmd = None
            self.stop = StopCheck(verbose=False)
        self.odom = msg
        self.odom_received = time.monotonic()
        if self.publishers == 1:
            self.stop.odom(msg)

    # 根据指令年龄、反馈时效和结果生成超时测试状态。
    def stop_status(self, age, odom_fresh):
        if self.publishers != 1:
            return f'等待唯一速度发布者（当前 {self.publishers} 个）'
        if self.stop.result is not None:
            ok, message = self.stop.result
            if ok:
                return f'PASS  停车时间 {self.stop.still_since:.3f} s（仿真时间，上次有效测试）'
            if message.startswith('Zero velocity command'):
                return '收到主动停车指令，本轮超时停车未验收'
            return 'CHECK  ' + message
        if not odom_fresh:
            return '等待里程计有效更新'
        if self.stop.start is None:
            return 'READY  轻点 i 后松手，等待自动停车'
        if age is not None and age >= .5:
            return '指令超时，等待反馈速度稳定归零'
        return '正在观测前进及最后一条指令后的停车'

    # 从缓存组织当前速度、四轮位置与速度、里程计和停车状态。
    def render(self, now):
        joint_fresh = self.joint_received is not None and now-self.joint_received <= STALE
        odom_fresh = self.odom_received is not None and now-self.odom_received <= STALE
        cmd_v = cmd_w = age = None
        if self.cmd is not None:
            cmd_v, cmd_w = self.cmd.twist.linear.x, self.cmd.twist.angular.z
            if odom_fresh:
                delta = stamp(self.odom) - stamp(self.cmd)
                if delta >= 0 and stamp(self.cmd) > 0:
                    age = delta

        since = f'{age:.3f} s' if age is not None else '—'
        joint_status = '实时' if joint_fresh else '等待 / 更新中断'
        lines = [
            f'底盘指令  v {number(cmd_v)} m/s   ω {number(cmd_w)} rad/s   指令年龄 {since}',
            f'四轮反馈（{joint_status}）    角度 rad    转速 rad/s',
        ]
        values = joint_values(self.joints if joint_fresh else None)
        for label, name in WHEELS:
            position, velocity = values.get(name, (None, None))
            lines.append(f'  {label}             {number(position):>8}    {number(velocity):>8}')
        if odom_fresh:
            pose = self.odom.pose.pose
            twist = self.odom.twist.twist
            lines.extend([
                f'里程计  X {number(pose.position.x)} m   Y {number(pose.position.y)} m   '
                f'航向 {number(yaw_degrees(pose.orientation), 2)}°',
                f'反馈    v {number(twist.linear.x)} m/s   ω {number(twist.angular.z)} rad/s   '
                f'{motion_label(twist.linear.x, twist.angular.z)}',
            ])
        else:
            lines.append('里程计  等待 / 更新中断')
        lines.append('超时停车  ' + self.stop_status(age, odom_fresh))
        return '\n'.join(lines) + '\n'


# 解析 --drive，创建只读订阅和终端面板，可启动 teleop 子进程，退出时清理。
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guide', action='store_true', help='通过 A2 验收后显示 A3 命令')
    parser.add_argument('--drive', action='store_true', help='在本窗口使用官方键盘遥控')
    args = parser.parse_args(argv)
    if not sys.stdout.isatty() or (args.drive and not sys.stdin.isatty()):
        raise SystemExit('请在交互式终端运行实时监控面板。')
    rclpy.init()
    node = rclpy.create_node('a2_drive_monitor')
    monitor = DriveMonitor()
    # Keep sufficient samples for the stopping check at the odometry's 50 Hz.
    node.create_subscription(TwistStamped, BASE + 'cmd_vel', monitor.command, 50)
    node.create_subscription(Odometry, BASE + 'odom', monitor.receive_odom, 20)
    node.create_subscription(JointState, '/joint_states', monitor.receive_joints, 10)
    sys.stdout.write('\033[?1049h\033[?25l')
    keyboard = None
    tty_state = None
    pass_time = None
    try:
        if args.drive:
            tty_state = termios.tcgetattr(sys.stdin)
            teleop = Path(get_package_prefix('teleop_twist_keyboard')) / 'lib/teleop_twist_keyboard/teleop_twist_keyboard'
            keyboard = subprocess.Popen([str(teleop), '--ros-args', '-p', 'stamped:=true',
                                         '-p', 'use_sim_time:=true', '-p', 'speed:=0.2', '-p', 'turn:=0.8',
                                         '-r', 'cmd_vel:=/diff_drive_controller/cmd_vel'],
                                        stdout=subprocess.DEVNULL)
        next_refresh = time.monotonic()
        while rclpy.ok() and (keyboard is None or keyboard.poll() is None):
            now = time.monotonic()
            if now >= next_refresh:
                monitor.set_publishers(node.count_publishers(BASE + 'cmd_vel'))
                # 一次有效 PASS 即完成 A2 停车验收；后续仍可自由遥控和复测。
                if monitor.stop.result and monitor.stop.result[0]:
                    pass_time = monitor.stop.still_since
                panel = monitor.render(now)
                if args.drive:
                    panel = 'A2  i 前进 / , 后退 / j 左转 / l 右转 / k 停车 / Ctrl+C 退出\n' + panel
                panel = panel.replace('\n', '\033[K\r\n')
                sys.stdout.write('\033[H' + panel + '\033[J')
                sys.stdout.flush()
                next_refresh = now + REFRESH
            rclpy.spin_once(node, timeout_sec=max(0., next_refresh-time.monotonic()))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if keyboard is not None and keyboard.poll() is None:
            keyboard.terminate()
            try:
                keyboard.wait(timeout=3)
            except subprocess.TimeoutExpired:
                keyboard.kill()
                keyboard.wait()
        if tty_state is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, tty_state)
        sys.stdout.write('\033[?25h\033[?1049l')
        sys.stdout.flush()
        node.destroy_node()
        rclpy.try_shutdown()
    if pass_time is not None:
        print(f'A2 超时停车 PASS  {pass_time:.3f} s')
        if args.guide:
            show_stage('a3')
    elif args.drive or args.guide:
        print('A2 超时停车尚未通过。')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
