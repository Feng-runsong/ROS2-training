# 【文件职责】A2 超时停车独立验收脚本，用实际轮式里程计判断控制器是否在不再收到速度时停车。
# 【调用时机】A2 面板复用 StopCheck，或启动仿真、遥控后直接执行本脚本；只轻点一次 i 后松手。
# 【输入与输出】订阅 /diff_drive_controller/cmd_vel 和 odom，使用仿真时间输出 PASS/CHECK；不发布运动指令。
"""Measure the stop after the last forward command. Never publish commands."""
import math
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


# 统一仿真时间戳为浮点秒。
def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


# 单轮超时停车状态机，记录最后一次前进指令、运动证据和停车区间。
class StopCheck:
    # 初始化未开始状态，清空上一轮信息。
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.start = None
        self.forward = None
        self.count = 0
        self.last = None
        self.moving = False
        self.still_since = None
        self.result = None

    # 仅接受同一前进指令；显式零速、变向或乱序使测试无效，重发前进时重新计时。
    def command(self, msg):
        if self.result:
            return
        t = stamp(msg)
        v, w = msg.twist.linear.x, msg.twist.angular.z
        if self.start is not None:
            detail = f't={t:.3f} s, v={v:.3f} m/s, w={w:.3f} rad/s'
            if v == 0 and w == 0:
                self.result = (False, f'Zero velocity command ({detail}). Retry without pressing k or Enter.')
                return
            if v != self.forward or w != 0 or t < self.start:
                self.result = (False, f'Changed or out-of-order command ({detail}). Retry.')
                return
        if t <= 0 or not math.isfinite(v) or v < 0.05 or w != 0:
            return
        # Each repeated i refreshes the controller timeout. Require new motion
        # evidence after that command, even if a previous stop was pending.
        self.start = t
        self.forward = v
        self.count += 1
        self.moving = False
        self.still_since = None
        if self.verbose:
            print(f'cmd_vel #{self.count}: t={t:.3f} s, forward={v:.3f} m/s. '
                  'Release i and wait.', flush=True)

    # 收到里程计后验证先实际运动、再持续 0.15 s 停稳；首个稳定停车点须在 0.45~0.90 s。
    def odom(self, msg):
        if self.result or self.start is None:
            return
        t = stamp(msg)
        dt = t - self.start
        if dt < 0 or (self.last is not None and t <= self.last):
            return
        twist = msg.twist.twist
        v, w = twist.linear.x, twist.angular.z
        if not (math.isfinite(v) and math.isfinite(w)):
            self.result = (False, 'Invalid odometry.')
            return
        if (self.last is not None and t - self.last > 0.10) or (self.last is None and dt > 0.20):
            self.result = (False, 'Missing odometry samples. Retry after discovery.')
            return
        self.last = t
        if not self.moving and v > 0.02 and dt < 0.45:
            self.moving = True
            if self.verbose:
                print(f'odom: moving at {v:.3f} m/s, dt={dt:.3f} s', flush=True)
        if dt > 1.2:
            self.result = (False, 'No complete motion / timeout / stop sequence.')
        elif self.moving and abs(v) < 0.01 and abs(w) < 0.02:
            if self.still_since is None:
                self.still_since = dt
            if dt - self.still_since >= 0.15:
                ok = 0.45 <= self.still_since <= 0.90
                self.result = (ok, f'odom: first stable stop at {self.still_since:.3f} s '
                               f'after command #{self.count}, '
                               f'v={v:.4f} m/s, w={w:.4f} rad/s (simulation time)')
        else:
            self.still_since = None


# 监听两个话题及发布者数，等待一次有效停车测量并返回验收退出码。
def main():
    rclpy.init()
    node = rclpy.create_node('check_teleop_stop')
    test = StopCheck()
    base = '/diff_drive_controller/'
    node.create_subscription(TwistStamped, base + 'cmd_vel', test.command, 50)
    node.create_subscription(Odometry, base + 'odom', test.odom, qos_profile_sensor_data)
    try:
        ready = False
        end = time.monotonic() + 60
        while rclpy.ok() and time.monotonic() < end and not test.result:
            rclpy.spin_once(node, timeout_sec=0.1)
            n = node.count_publishers(base + 'cmd_vel')
            if n > 1:
                test.result = (False, 'Multiple command publishers. Stop other controllers.')
            if not ready and n == 1 and node.count_publishers(base + 'odom'):
                ready = True
                print('READY: tap i ONCE in the teleop terminal, then release.', flush=True)
        ok, message = test.result or (False, 'Timed out. Check teleop, simulation and topics.')
        print('PASS' if ok else 'CHECK', message)
        return 0 if ok else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
