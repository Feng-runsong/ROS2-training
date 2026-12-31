# 【文件职责】测试基础视觉搜索的转向取得目标、目标丢失、重新确认及停止条件。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline closed-loop scenarios for the opt-in Gazebo target search."""
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
from rclpy.clock import ClockType
from rclpy.time import Time
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/training_vision/scripts'))
from align_cargo import CargoAligner, TargetSearch


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock(target=None, finished=False, failed=False, stable_count=0, last_stamp=None)
        self.node.sample = CargoAligner.sample.__get__(self.node)
        self.node.get_parameter.return_value.value = .466
        self.node.count_publishers.return_value = 1
        self.node.search = TargetSearch(self.node, False)
        self.t = 100
        self.v = self.w = 0.

    def tick(self, point=None, missing=(), same_stamp=False):
        self.t += 1
        now = Time(nanoseconds=self.t * 100_000_000, clock_type=ClockType.ROS_TIME)
        self.node.get_clock.return_value.now.return_value = now
        for name, msg in [('detection', Detection2DArray()), ('depth', Image()), ('odom', Odometry())]:
            if name in missing:
                continue
            if name == 'odom':
                msg.twist.twist.linear.x, msg.twist.twist.angular.z = self.v, self.w
            msg.header.stamp = now.to_msg()
            getattr(self.node.search, 'on_' + name)(msg)
        if point is not None:
            msg = PointStamped()
            msg.header.frame_id = 'base_footprint'
            msg.header.stamp = self.node.target.header.stamp if same_stamp else now.to_msg()
            msg.point.x, msg.point.y, msg.point.z = point
            CargoAligner.target_callback(self.node, msg)
            self.node.received_at = self.t / 10
        self.node.command.reset_mock()
        with patch('align_cargo.time.monotonic', return_value=self.t / 10):
            CargoAligner.control(self.node)
        self.node.command.assert_called_once()
        self.v, self.w = self.node.command.call_args.args or (0., 0.)
        return self.v, self.w

    def test_logged_side_points_turn_before_approach(self):
        for _ in range(9):
            self.tick()
        self.assertEqual((self.v, self.w), (0., -.25))
        point = (.823, -.381, .147)
        self.assertEqual(self.tick(point), (0., 0.))
        self.assertEqual(self.tick(point, same_stamp=True), (0., 0.))
        self.assertEqual(self.tick(point), (0., 0.))
        self.assertEqual(self.tick(point), (0., -.35))
        for y in (-.265, -.24):
            self.tick((.950, y, .131))
        self.assertEqual(self.v, .06)
        for y in (-.15, -.093, -.020):
            self.tick((.950, y, .131))
            self.assertEqual(self.v, 0.)
            self.assertGreater(self.w, 0.)
        self.assertFalse(self.node.finished)

    def test_acquire_then_align_from_outside_view(self):
        # Synthetic differential drive with a narrow view and a two-frame delay.
        for initial, left in [(-1.45, False), (1.45, True), (.85, False)]:
            with self.subTest(initial=initial):
                self.setUp()
                self.node.search = TargetSearch(self.node, left)
                x, y = .96 * math.cos(initial), .96 * math.sin(initial)
                history = [None, None]
                for _ in range(550):
                    visible = abs(math.atan2(y, x)) < .43
                    history.append((x, y, .131 if x > .68 else .201) if visible else None)
                    v, w = self.tick(history.pop(0))
                    if not self.node.search.locked:
                        self.assertEqual(v, 0.)
                    if self.node.finished:
                        break
                    c, s = math.cos(.1*w), math.sin(.1*w)
                    x, y = (x-.1*v)*c + y*s, y*c - (x-.1*v)*s
                self.assertTrue(self.node.finished)
                self.assertFalse(self.node.failed)
                self.assertEqual((v, w), (0., 0.))
                self.assertLess(abs(x-.466), .015)
                self.assertLess(abs(y), .012)

    def test_centre_occlusion_from_log_and_restart(self):
        # Simulated blind strip in the upper centre of the camera view.
        for initial_x, initial_y in [(1.021, -.504), (1.10, -.06), (1.10, .06)]:
            with self.subTest(y=initial_y):
                self.setUp()
                x, y = initial_x, initial_y
                history = [None, None]
                moved_off_centre = False
                for _ in range(550):
                    visible = abs(math.atan2(y, x)) < .50
                    hidden = x > .75 and abs(y) < .15 * (x - .20)
                    z = .099 if x > .85 else (.164 if x > .60 else .201)
                    history.append((x, y, z) if visible and not hidden else None)
                    v, w = self.tick(history.pop(0))
                    if x > .90 and v > 0.:
                        self.assertGreater(abs(y), .14)
                        self.assertLessEqual(v, .06)
                        moved_off_centre = True
                    if self.node.finished:
                        break
                    c, s = math.cos(.1*w), math.sin(.1*w)
                    x, y = (x-.1*v)*c + y*s, y*c - (x-.1*v)*s
                self.assertTrue(moved_off_centre)
                self.assertTrue(self.node.finished)
                self.assertFalse(self.node.failed, self.node.search.failure)
                self.assertLess(abs(x-.466), .015)
                self.assertLess(abs(y), .012)

    def test_far_loss_recovery_requires_three_points(self):
        for _ in range(3):
            self.tick((1.099, -.153, .099))
        for _ in range(9):
            self.assertEqual(self.tick()[0], 0.)
        self.assertGreater(self.w, 0.)
        for _ in range(2):
            self.assertEqual(self.tick((1.08, -.24, .105)), (0., 0.))
        self.assertGreater(self.tick((1.08, -.24, .105))[0], 0.)

    def test_retry_is_bounded_and_requires_live_inputs(self):
        for missing in [(), ('depth',), ('detection',), ('odom',)]:
            with self.subTest(missing=missing):
                self.setUp()
                for _ in range(3):
                    self.tick((1.099, .153, .099))
                start = self.node.search.rotation
                for i in range(34):
                    v, w = self.tick(missing=missing)
                    self.assertEqual(v, 0.)
                    if i >= 4 and missing:
                        self.assertEqual(w, 0.)
                self.assertTrue(self.node.failed)
                self.assertLess(self.node.search.rotation - start, .32)
                self.assertEqual(self.node.search.retries, 0 if missing else 1)

    def test_ground_hit_at_frame_edge_does_not_lock(self):
        for x, y, z in [(1.126, -.657, .002), (1.017, -.531, .076)]:
            for _ in range(12):
                self.assertEqual(self.tick((x, y, z))[0], 0.)
            self.assertEqual(self.w, -.25)
            self.assertFalse(self.node.search.locked)

    def test_unavailable_sensor_or_locator_stops_rotation(self):
        for missing in ('depth', 'detection', 'odom'):
            for _ in range(10):
                self.tick()
            self.assertLess(self.w, 0.)
            for _ in range(5):
                self.tick(missing=(missing,))
            self.assertEqual((self.v, self.w), (0., 0.))
        self.node.count_publishers.return_value = 0
        self.assertEqual(self.tick(), (0., 0.))
        self.node.count_publishers.return_value = 2
        self.assertEqual(self.tick(), (0., 0.))
        self.assertTrue(self.node.failed)

    def test_locked_target_loss_stops_and_aborts(self):
        for _ in range(4):
            self.tick((.8, .001, .17))
        self.assertGreater(self.v, 0.)
        for _ in range(4):
            self.tick()
        for _ in range(30):
            self.assertEqual(self.tick(), (0., 0.))
        self.assertTrue(self.node.failed)
        self.assertTrue(self.node.finished)

    def test_reconfirm_after_jump_or_short_loss(self):
        p = (.75, 0., .19)
        for _ in range(3):
            self.tick(p)
        self.assertGreater(self.v, 0.)
        self.assertEqual(self.tick((1.02, .35, .16)), (0., 0.))
        for _ in range(2):
            self.assertEqual(self.tick(p), (0., 0.))
        self.assertGreater(self.tick(p)[0], 0.)
        for _ in range(6):
            self.tick()
        self.assertEqual(self.tick(p), (0., 0.))
        self.assertEqual(self.tick(p), (0., 0.))
        self.assertGreater(self.tick(p)[0], 0.)

    def test_bad_points_stop_but_distant_boxes_allow_scanning(self):
        for _ in range(10):
            self.tick((1.45, .05, .14))
        self.assertEqual((self.v, self.w), (0., -.25))
        for p in [(.7, math.nan, .17), (.25, .05, .19), (.466, .01, .12)]:
            for _ in range(5):
                self.assertEqual(self.tick(p), (0., 0.))
        self.assertFalse(self.node.search.locked)
        self.w = math.inf
        self.assertEqual(self.tick(), (0., 0.))
        self.assertTrue(self.node.failed)

    def test_near_low_points_cannot_finish(self):
        for _ in range(10):
            self.assertEqual(self.tick((.466, .001, .201 if self.t < 103 else .131)), (0., 0.))
        self.assertFalse(self.node.finished)

    def test_limits(self):
        for _ in range(300):
            self.tick()
            if self.node.finished:
                break
        self.assertTrue(self.node.failed)
        self.assertEqual((self.v, self.w), (0., 0.))
        for attr, value in [('distance', 1.), ('start', -50.), ('previous', 60.)]:
            self.setUp()
            setattr(self.node.search, attr, value)
            self.assertEqual(self.tick(), (0., 0.))
            self.assertTrue(self.node.failed)
