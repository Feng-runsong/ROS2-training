# 【文件职责】以构造的仿真位姿验证箱顶间隙诊断的合法几何、歧义和超时行为。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline geometry checks for the read-only A4 diagnostic."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from gz.math7 import Pose3d
from gz.msgs10.pose_v_pb2 import Pose_V

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import suction_gap
from suction_gap import display, measure


def add_pose(frame, name, transform):
    msg = frame.pose.add(name=name)
    p, q = transform.pos(), transform.rot()
    msg.position.x, msg.position.y, msg.position.z = p.x(), p.y(), p.z()
    msg.orientation.w, msg.orientation.x = q.w(), q.x()
    msg.orientation.y, msg.orientation.z = q.y(), q.z()


def scene(z=.100, gap=.007, tilt=0.0):
    frame = Pose_V()
    robot = Pose3d(.855, .5, 0, 0, 0, 0)
    box = Pose3d(1.3, .5, z, 0, tilt, 0)
    tip = box * Pose3d(0, 0, .100 + gap, 0, math.pi/2, 0)
    add_pose(frame, 'training_robot', robot)
    add_pose(frame, 'cargo_1', box)
    add_pose(frame, 'suction_tip', robot.inverse() * tip)
    return frame


class GapTests(unittest.TestCase):
    def test_pickup_and_lift(self):
        for z in (.100, .193):
            self.assertIn('7.00 mm', display(scene(z), 'cargo_1'))
        self.assertIn('范围外', display(scene(gap=.050), 'cargo_1'))

    def test_tilt_and_actual_capture_offset(self):
        self.assertAlmostEqual(measure(scene(.188, .012, .5), 'cargo_1'), .012)

    def test_missing_misaligned_or_off_center(self):
        frame = scene()
        with self.assertRaises(ValueError):
            measure(frame, 'cargo_0')
        frame.pose[-1].position.y = .08
        with self.assertRaisesRegex(ValueError, '超出'):
            measure(frame, 'cargo_1')
        frame.pose[-1].position.y = 0
        frame.pose[-1].orientation.y = 0
        frame.pose[-1].orientation.w = 1
        with self.assertRaisesRegex(ValueError, '未正对'):
            measure(frame, 'cargo_1')

    def test_auto_finds_actual_box_after_lift(self):
        for z, gap in [(.100, .00702), (.193, .00761)]:
            frame = scene(z, gap, .15)
            frame.pose[1].name = 'cargo_5'
            add_pose(frame, 'cargo_1', Pose3d(1.3, -.5, .1, 0, 0, 0))
            message = display(frame, 'auto')
            self.assertIn('cargo_5', message)
            self.assertIn(f'{gap*1000:.2f} mm', message)
        self.assertIn('范围外', display(scene(gap=.093), 'auto'))

    def test_auto_rejects_missing_and_ambiguous_boxes(self):
        frame = scene()
        add_pose(frame, 'cargo_2', Pose3d(1.3, .5, .3, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, '多个箱顶'):
            display(frame, 'auto')
        frame.pose[2].position.y = .3
        with self.assertRaisesRegex(ValueError, '没有找到'):
            display(frame, 'auto')

    def test_once_uses_new_subscription_and_handles_timeout(self):
        with patch.object(sys, 'argv', ['suction_gap.py', '--once', '--cargo', 'auto']), \
                patch('suction_gap.Node') as node, patch('suction_gap.print') as output:
            node.return_value.subscribe.side_effect = lambda kind, topic, cb: cb(scene(gap=.00702))
            self.assertEqual(suction_gap.main(), 0)
            self.assertIn('7.02 mm', output.call_args.args[0])
            node.return_value.subscribe.side_effect = None
            with patch('suction_gap.queue.Queue') as queue:
                queue.return_value.get.side_effect = suction_gap.queue.Empty
                self.assertEqual(suction_gap.main(), 1)
            self.assertIn('未收到位姿', output.call_args.args[0])
            self.assertEqual(node.return_value.unsubscribe.call_count, 2)
