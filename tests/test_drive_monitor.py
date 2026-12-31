# 【文件职责】测试四轮反馈按名字匹配、重复超时停车、显式停车/多发布者及时间回退。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Exercise the read-only dashboard with synthetic ROS messages."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from drive_monitor import DriveMonitor, joint_values


def command(ms, linear=.2, angular=0.):
    msg = TwistStamped()
    msg.header.stamp.sec, remainder = divmod(ms, 1000)
    msg.header.stamp.nanosec = remainder * 1_000_000
    msg.twist.linear.x = linear
    msg.twist.angular.z = angular
    return msg


def odometry(ms, linear):
    msg = Odometry()
    msg.header.stamp = command(ms).header.stamp
    msg.twist.twist.linear.x = linear
    msg.pose.pose.orientation.w = 1.
    msg.pose.pose.position.x = 1.25
    return msg


class DriveMonitorTests(unittest.TestCase):
    def setUp(self):
        self.monitor = DriveMonitor()
        self.monitor.set_publishers(1)

    def test_joint_order_and_missing_velocity(self):
        msg = JointState(name=['rear_right_wheel_joint', 'front_left_wheel_joint'],
                         position=[4., 2.], velocity=[3.])
        self.assertEqual(joint_values(msg)['rear_right_wheel_joint'], (4., 3.))
        self.assertEqual(joint_values(msg)['front_left_wheel_joint'], (2., None))
        with patch('drive_monitor.time.monotonic', return_value=1.):
            self.monitor.receive_joints(msg)
        self.assertIn('+4.000', self.monitor.render(1.1))
        self.assertIn('+3.000', self.monitor.render(1.1))
        self.assertNotIn('+4.000', self.monitor.render(2.))
        self.assertIn('更新中断', self.monitor.render(2.))

    def test_multiple_timeout_attempts(self):
        for start in (1000, 5000):
            self.monitor.command(command(start))
            with patch('drive_monitor.time.monotonic', return_value=10.):
                for dt in range(0, 800, 20):
                    self.monitor.receive_odom(odometry(start + dt, .2 if dt < 520 else 0.))
            self.assertTrue(self.monitor.stop.result[0])
            panel = self.monitor.render(10.1)
            self.assertIn('PASS  停车时间 0.520 s', panel)
            self.assertIn('+1.250', panel)

    def test_explicit_stop_and_publisher_conflict(self):
        self.monitor.command(command(1000))
        self.monitor.command(command(1400, 0.))
        self.assertIn('主动停车', self.monitor.stop_status(.4, True))
        self.monitor.command(command(2000))
        self.monitor.set_publishers(2)
        self.assertFalse(self.monitor.stop.result[0])
        self.assertIn('2 个', self.monitor.stop_status(.1, True))

    def test_clock_reset_invalidates_measurement(self):
        self.monitor.command(command(1000))
        self.monitor.receive_odom(odometry(1500, .2))
        self.monitor.receive_odom(odometry(100, 0.))
        self.assertIsNone(self.monitor.cmd)
        self.assertIsNone(self.monitor.stop.start)


if __name__ == '__main__':
    unittest.main()
