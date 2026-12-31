# 【文件职责】测试视觉微调的箱顶净空、三维点时效与身份、唯一新帧、传感器暂停和障碍互锁。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline RGB-D and control checks for the post-return approach."""
import math
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock

import numpy as np
from geometry_msgs.msg import PointStamped

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from realign_tool import FineAlign, PickupMap
from pickup_faces import FaceController
from local_navigation import TurnCentre, forward, wrap


def depth_frame(x, y):
    # Ray intersections with the floor and a 20 cm square top.
    v, u = np.indices((360, 640))
    f = 320 / math.tan(.6)
    c, s = math.cos(.75), math.sin(.75)
    down = s + c * (v - 180) / f
    d = .33 / down
    top = ((abs(.245 + (c - s * (v - 180) / f) * d - x) < .1)
           & (abs((320 - u) * d / f - y) < .1))
    return np.where(top, d, .53 / down), [f, 0., 320., 0., f, 180.]


class RealignTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock(hits=0, stable=0, previous=None, last_log=0., last_tick=0.,
                         mode='初始化', pause_since=None, point=None, map=PickupMap(), arm_home=True,
                         sealed=False, stationary=True, clock_update=time.monotonic(),
                         pivot=TurnCentre(), last_point_time=None)
        self.node.correction = FineAlign.correction.__get__(self.node)
        self.node.count_publishers.return_value = 1
        self.node.tracker.pose = self.node.tracker.home = (0., 0., 0.)
        self.node.map.seen[:] = 1
        self.ms = 1000

    def step(self, x=.466, y=0., z=.201, fresh=True, check_only=False):
        if fresh:
            msg = PointStamped()
            msg.header.frame_id = 'base_footprint'
            msg.header.stamp.sec = self.ms // 1000
            msg.header.stamp.nanosec = self.ms % 1000 * 1000000
            msg.point.x, msg.point.y, msg.point.z = x, y, z
            self.node.point = msg
        self.node.times = dict.fromkeys(['关节', '里程计', '深度图', '雷达定位'], self.ms / 1000)
        self.node.get_clock.return_value.now.return_value.nanoseconds = self.ms * 1000000
        self.ms += 50
        FineAlign.step(self.node, check_only=check_only)
        return self.node.publish.call_args.args

    def test_pad_area_and_unique_readings(self):
        m = self.node.map
        for x, y, expected in ((.645, 0., False), (.445, .09, False), (.445, 0., True)):
            self.assertTrue(m.camera((0, 0, 0), *depth_frame(x, y)))
            self.assertEqual(m.pad_clear, expected)
        m.pad_clear = False
        for _ in range(10):
            self.assertEqual(self.step(), (0., 0.))
        self.assertEqual(self.node.stable, 0)
        m.pad_clear = True
        self.node.stationary = False
        self.step()
        self.assertEqual(self.node.stable, 0)
        self.node.stationary = True
        self.step()
        self.step(fresh=False)
        self.assertEqual(self.node.stable, 1)
        for _ in range(5):
            self.step()
        self.assertEqual(self.node.stable, 6)

    def test_displaced_tool_after_return(self):
        pose = self.node.tracker.pose
        box = np.array([.645, -.048])
        for i in range(200):
            a = pose[2]
            delta = box - pose[:2]
            x, y = delta @ forward(a), delta @ forward(a + math.pi / 2)
            if i % 5 == 0 or x < .49:
                self.node.map.camera(pose, *depth_frame(x, y))
            v, w = self.step(x + .021, y)
            self.node.stationary = v == w == 0.
            b = wrap(a + .05 * w * .91)
            shift = .05 * v * forward(a) + .185 * (forward(a) - forward(b))
            pose = self.node.tracker.pose = (*(pose[:2] + shift), b)
            if self.node.stable >= 6:
                break
        self.assertEqual(self.node.stable, 6)
        self.assertEqual((v, w), (0., 0.))
        self.assertLess(math.hypot(x - .445, y), .02)

    def test_b1_lidar_pause_discards_partial_confirmation(self):
        n = self.node
        n.map.pad_clear = True
        n.map.box.center = np.array([.445, 0.])
        n.controller = FaceController(0.)
        n.controller.command(n.map, n.tracker.pose, .185)
        for _ in range(5):
            self.step()
        self.assertEqual(n.stable, 5)
        n.times['雷达定位'] -= .5
        FineAlign.step(n)
        n.publish.assert_called_with()
        self.assertEqual((n.hits, n.stable, n.point), (0, 0, None))
        self.step()
        self.assertEqual(n.stable, 0)
        for _ in range(6):
            self.step()
        self.assertEqual(n.stable, 6)

    def test_reject_distant_same_class_at_new_face(self):
        n = self.node
        n.tracker.pose = (.445, -.445, math.pi / 2)
        n.map.box.center = np.array([.445, 0.])
        n.controller = FaceController(0.)
        n.controller.command(n.map, n.tracker.pose, .185)
        with self.assertRaisesRegex(RuntimeError, '偏离已跟踪箱位'):
            self.step(.82, .02)
        self.assertEqual(n.stable, 0)

    def test_stale_far_jumping_or_blocked_target(self):
        for _ in range(5):
            self.assertEqual(self.step(1.45), (0., 0.))
        for _ in range(3):
            v, w = self.step(.65)
        self.assertGreater(v, 0)
        for _ in range(8):
            motion = self.step(fresh=False)
        self.assertEqual(motion, (0., 0.))
        with self.assertRaisesRegex(RuntimeError, '跳变'):
            self.step(.46)

    def test_obstacle_or_other_publisher_prevents_motion(self):
        self.node.map.low[216, 200] = 4
        self.step(.65)
        self.step(.65)
        with self.assertRaisesRegex(RuntimeError, '净空'):
            self.step(.65)
        self.node.count_publishers.return_value = 2
        with self.assertRaises(RuntimeError):
            self.step(.65)

    def test_recheck_logged_pose_and_never_drive(self):
        self.node.map.pad_clear = True
        for _ in range(8):
            self.assertEqual(self.step(.480, .005, check_only=True), (0., 0.))
        self.assertEqual(self.node.stable, 6)
        with self.assertRaisesRegex(RuntimeError, '仍需调整'):
            self.step(.515, .005, check_only=True)
        self.assertTrue(all(c.args == (0., 0.) for c in self.node.publish.call_args_list))

    def test_sparse_instrument_points_while_stopped(self):
        self.node.target_label = '仪器箱'
        self.node.map.pad_clear = True
        for i in range(6):
            if i:
                for _ in range(9):
                    self.assertEqual(self.step(fresh=False), (0., 0.))
                self.assertEqual(self.node.stable, i)
            self.assertEqual(self.step(.470, .006), (0., 0.))
        self.assertEqual(self.node.stable, 6)
        self.assertIn('6/6', self.node.report.call_args.args[0])

    def test_stopped_evidence_expires_or_breaks_on_change(self):
        n = self.node
        n.map.pad_clear = True
        for reason in ('timeout', 'rolling', 'depth', 'offset', 'height', 'frame'):
            with self.subTest(reason=reason):
                for _ in range(4):
                    self.step()
                self.assertGreater(n.stable, 0)
                for _ in range(7):
                    self.step(fresh=False)
                if reason == 'timeout':
                    self.ms += 1000
                elif reason == 'rolling':
                    n.stationary = False
                elif reason == 'depth':
                    n.map.pad_clear = False
                elif reason == 'frame':
                    n.point.header.frame_id = 'map'
                if reason == 'offset':
                    cmd = self.step(x=.51)
                elif reason == 'height':
                    cmd = self.step(z=.13)
                else:
                    cmd = self.step(fresh=False)
                self.assertEqual(cmd, (0., 0.))
                self.assertEqual(n.stable, 0)
                n.stationary = n.map.pad_clear = True

    def test_sparse_points_never_authorize_motion(self):
        self.node.map.pad_clear = True
        for _ in range(8):
            self.assertEqual(self.step(.52), (0., 0.))
            self.ms += 450
        self.assertEqual(self.node.stable, 0)
        for _ in range(2):
            self.assertEqual(self.step(.52), (0., 0.))
        self.assertGreater(self.step(.52)[0], 0.)
