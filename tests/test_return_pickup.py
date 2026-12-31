# 【文件职责】测试正式 B1 的完整对准交接、倒车恢复、暂停和取消；对准不触发自动抓取。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Check that returning and aligning never trigger a grasp without ROS discovery or actuation."""
from contextlib import nullcontext
from math import pi
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import return_pickup as demo
from return_home import DepthSync, ReturnHome
from realign_tool import FineAlign, PickupMap
from pickup_faces import FaceController, recent_straight_distance
from local_navigation import forward
from test_return_home import drive_step, mapped_box
from geometry_msgs.msg import PointStamped


class ReturnPickupTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock(last_tick=1., stationary=True, stable=6, deadline=0.,
                         pause_since=None, sync=DepthSync(),
                         times={'里程计': 1., '关节': 1.})
        self.node.get_clock.return_value.now.return_value.nanoseconds = 10**9
        self.node.count_publishers.side_effect = lambda topic: int(
            not topic.startswith('/vision/') or self.node.mode == '微调')
        self.node.clock_update = time.monotonic()
        self.key = self.enterContext(patch('return_pickup.read_key', return_value=''))
        self.enterContext(patch('rclpy.ok', return_value=True))
        self.arm = self.enterContext(patch('pickup.ActionClient'))

    def tearDown(self):
        self.node.create_client.assert_not_called()
        self.arm.assert_not_called()

    def tick(self, t, key='', stale=None):
        n = self.node
        n.get_clock.return_value.now.return_value.nanoseconds = round(t * 1e9)
        n.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], t)
        if stale:
            n.times[stale] -= .5
        return ReturnHome.tick(n, key, approach=FaceController)

    def interrupted_retreat(self):
        # Logged entry between 6 and 7. Approximate the observed map and
        # 0.83 m forward leg, then interrupt the first reverse after 0.9 s.
        from test_pickup_faces import FaceTests
        n = self.node
        n.mode, n.waiting, n.depth_report = '手动', False, None
        n.sealed, n.arm_home, n.settled = False, True, None
        n.tracker.home = (0., 0., 0.)
        n.map = FaceTests.food_at_left_wall()
        n.pivot.offset = .184
        yaw = np.deg2rad(-4.1)
        pos = np.array([1.273, -1.483])
        n.tracker.pose = (*pos, yaw)
        for d in np.linspace(.83, 0, 70):
            n.map.trail.append((*(pos - d * forward(yaw)), yaw))
        self.tick(1.1, 'r')
        self.tick(1.6)
        self.tick(1.7)
        # The rounded wheel-corner clearance admits a checked approach
        # after 40 cm. The former rectangular sweep needed 44 cm here.
        origin, distance = n.controller.retreat
        self.assertEqual(origin, n.tracker.pose)
        self.assertAlmostEqual(distance, .40)
        available = recent_straight_distance(n.map.trail, origin)
        self.assertAlmostEqual(available, .83)
        self.assertLessEqual(distance + .02, available)
        self.assertTrue(n.map.straight_retreat_clear(origin, origin, distance + .02))
        self.tick(1.8)
        n.publish.assert_called_with(-.03, 0.)
        for _ in range(9):
            n.tracker.pose = drive_step(n.tracker.pose, -.03, 0., .184)
            n.map.lidar(n.tracker.pose, np.empty((0, 3)))
        self.tick(2.7, stale='雷达定位')
        n.publish.assert_called_with()
        return n

    # 短时雷达断流应停车，恢复并停稳后重新检查当前退路，最后到达可行面。
    def test_one_r_resumes_after_short_lidar_gap_and_reaches_face(self):
        n = self.interrupted_retreat()
        plan = n.controller
        self.tick(2.752)
        self.assertEqual(n.mode, '制动')
        n.publish.assert_called_with()
        self.tick(3.25)
        self.assertIs(n.controller, plan)
        for i in range(800):
            if self.tick(3.35 + .1 * i):
                break
            n.stop.assert_not_called()
            v, w = n.publish.call_args.args or (0., 0.)
            if i == 0:
                self.assertEqual((v, w), (-.03, 0.))
            n.tracker.pose = drive_step(n.tracker.pose, v, w, .184)
            n.map.lidar(n.tracker.pose, np.empty((0, 3)))
            n.stationary = not (v or w)
        else:
            self.fail(plan.state)
        self.assertEqual(plan.state, '到位')

    # 已经实际退过的距离不能再计入剩余来路；关注传给重规划的可用距离，而非强制 4 cm 离散候选减少。
    def test_retry_after_partial_reverse_only_counts_remaining_forward_leg(self):
        n = self.interrupted_retreat()
        old_plan = n.controller
        self.tick(2.72, 'k', '雷达定位')
        self.tick(2.8)
        self.assertEqual(n.mode, '手动')
        n.publish.assert_called_with(0., 0.)
        pose = n.tracker.pose
        remaining = recent_straight_distance(n.map.trail, pose)
        self.assertAlmostEqual(remaining, .83 - .027)
        # Candidate distances use a 4 cm sampling interval, so a 2.7 cm
        # partial reverse need not shorten the newly selected distance.
        # Instead verify the remaining measured trail actually reaches the
        # replanner and the new sweep starts at the measured current pose.
        with patch.object(FaceController, 'retreat_stops',
                          wraps=FaceController.retreat_stops) as stops:
            self.tick(3., 'r')
            self.tick(3.5)
            self.tick(3.6)
        self.assertIsNot(n.controller, old_plan)
        stops.assert_called_once()
        self.assertEqual(stops.call_args.args[2], pose)
        self.assertAlmostEqual(stops.call_args.args[3], remaining)
        origin, distance = n.controller.retreat
        self.assertEqual(origin, pose)
        self.assertGreater(distance, 0.)
        self.assertLessEqual(distance, .60)
        self.assertLessEqual(distance + .02, remaining)
        self.assertTrue(n.map.straight_retreat_clear(origin, origin, distance + .02))

    # 传感器恢复后必须重新检查后方障碍，而不是继续使用旧的可行判断。
    def test_recovery_rechecks_rear_before_motion(self):
        n = self.interrupted_retreat()
        mapped_box(n.map, .65, -1.44)
        self.tick(2.8)
        self.tick(3.3)
        self.tick(3.4)
        n.stop.assert_called_once()
        self.assertTrue(n.controller.blocked)
        n.publish.assert_called_with()

    # 多个传感器轮流故障不能延长暂停时间，也不能恢复过期手动命令。
    def test_sensor_switch_does_not_extend_pause_or_resume_manual_motion(self):
        n = self.interrupted_retreat()
        self.tick(3.7, stale='深度图')
        self.assertEqual(n.pause_since, 2.7)
        self.tick(4.21, stale='深度图')
        self.tick(4.3)
        self.assertEqual(n.mode, '手动')
        n.publish.assert_called_with(0., 0.)
        self.tick(4.4, '↑')
        n.publish.assert_called_with(.1, 0.)
        self.tick(4.5, stale='雷达定位')
        self.tick(4.6)
        n.publish.assert_called_with(0., 0.)

    def test_reverse_cannot_bridge_a_gap_or_a_turn(self):
        pose = (0., 0., 0.)
        behind = [(-.20, 0., 0.), (-.17, 0., 0.)]
        ahead = [(.03, 0., 0.), (.02, 0., 0.), pose]
        for trail in (ahead, behind + ahead, [(-.03, 0., 0.), (0., 0., .2)] + ahead,
                      [(-.03, 0., 0.), (0., .03, 0.)] + ahead):
            self.assertEqual(recent_straight_distance(trail, pose), 0.)

    def test_one_r_stops_after_six_frames_without_grasp(self):
        n = self.node
        n.mode, n.waiting, n.depth_report = '手动', False, None
        n.sealed, n.arm_home, n.settled = False, True, None
        n.tracker.home = (0., 0., 0.)
        n.tracker.pose = (.445, -.445, pi / 2)
        n.map = PickupMap()
        n.map.seen[:] = 1
        n.map.box.center = np.array([.445, 0.])
        n.pivot.offset = .185
        n.map.pad_clear = True
        n.hits = n.stable = n.last_log = 0
        n.previous = n.last_point_time = None
        n.tick = lambda key: ReturnHome.tick(n, key, approach=FaceController)
        n.step = FineAlign.step.__get__(n)
        n.correction = FineAlign.correction.__get__(n)
        clock = 1000

        def advance(*args, **kwargs):
            nonlocal clock
            clock += 100
            self.assertLess(clock, 6000)
            n.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], clock / 1000.)
            n.get_clock.return_value.now.return_value.nanoseconds = clock * 10**6
            if n.mode == '微调':
                n.point = PointStamped()
                n.point.header.frame_id = 'base_footprint'
                n.point.header.stamp.sec, n.point.header.stamp.nanosec = divmod(clock * 10**6, 10**9)
                n.point.point.x, n.point.point.z = .480, .201

        with (
            patch('rclpy.spin_once', side_effect=advance),
            patch('return_home.read_key', side_effect=lambda: 'r' if clock == 1100 else ''),
            patch('return_home.time.monotonic', side_effect=lambda: clock / 1000.),
            patch('return_pickup.vision_workers', return_value=nullcontext([])),
        ):
            self.assertTrue(demo.run(n))
        self.assertEqual(n.controller.side, 1)
        self.assertEqual(n.stable, 6)
        n.publish.assert_called_with()
        self.assertIn('抓取需单独执行', n.help_text)

    def test_cancel_or_failed_alignment_never_starts_arm(self):
        with patch('return_pickup.drive', return_value=False) as drive, \
                patch('return_pickup.vision_workers', return_value=nullcontext([])) as workers, \
                patch('return_pickup.align', side_effect=RuntimeError('目标丢失')):
            self.assertFalse(demo.run(self.node))
            workers.assert_not_called()
            drive.return_value = True
            with self.assertRaisesRegex(RuntimeError, '目标丢失'):
                demo.run(self.node)

    def test_blocked_or_unsettled_return_never_signals_success(self):
        n = self.node
        n.mode, n.started, n.waiting, n.depth_report = '复位', 1., False, None
        n.sealed, n.arm_home, n.settled = False, True, None
        n.times.update({'雷达定位': 1., '深度图': 1.})
        n.tracker.pose = n.tracker.home = (0., 0., 0.)
        n.controller.command.return_value = (0., 0.)
        n.controller.state, n.controller.blocked = '受阻', True
        self.assertFalse(ReturnHome.tick(n, ''))
        n.stop.assert_called_once()
        n.controller.state, n.controller.blocked = '到位', False
        self.assertFalse(ReturnHome.tick(n, ''))
        n.settled = .49
        self.assertTrue(ReturnHome.tick(n, ''))
        self.assertFalse(ReturnHome.tick(n, ''))

    def test_duplicate_vision_rejected_before_workers(self):
        self.node.count_publishers.side_effect = None
        self.node.count_publishers.return_value = 1
        with patch('return_pickup.drive', return_value=True), patch('return_pickup.vision_workers') as workers:
            with self.assertRaisesRegex(RuntimeError, '其他视觉'):
                demo.run(self.node)
        workers.assert_not_called()

    def test_incomplete_alignment_cannot_report_ready(self):
        with (
            patch('return_pickup.drive', return_value=True),
            patch('return_pickup.vision_workers', return_value=nullcontext([])),
            patch('return_pickup.align'),
        ):
            for frames, stopped, clear in [(5, True, True), (6, False, True), (6, True, False)]:
                self.node.mode = '手动'
                self.node.stable = frames
                self.node.stationary = stopped
                self.node.map.pad_clear = clear
                with self.assertRaisesRegex(RuntimeError, '未确认对准'):
                    demo.run(self.node)

    def test_keyboard_cancel_brakes_during_alignment(self):
        self.node.stable = 0
        with (
            patch('return_pickup.drive', return_value=True),
            patch('return_pickup.vision_workers', return_value=nullcontext([])),
            patch('rclpy.spin_once'),
        ):
            for key in ('k', ' ', 'q'):
                self.node.mode = '手动'
                self.key.return_value = key
                self.node.publish.reset_mock()
                with self.assertRaisesRegex(RuntimeError, '取消'):
                    demo.run(self.node)
                self.node.publish.assert_called_once_with()

    def test_success_prints_separate_pickup_command_and_exits(self):
        with (
            patch('return_pickup.sys.stdin.isatty', return_value=True),
            patch('return_pickup.rclpy.init'),
            patch('return_pickup.rclpy.try_shutdown'),
            patch('return_pickup.FineAlign', return_value=self.node),
            patch('return_pickup.keyboard', return_value=nullcontext()),
            patch('return_pickup.run', return_value=True),
        ):
            self.assertEqual(demo.main([]), 0)
        self.node.publish.assert_called_once_with()
        self.node.destroy_node.assert_called_once_with()
        message = self.node.report.call_args.args[0]
        self.assertIn('未执行抓取', message)
        self.assertIn('python3 tools/pickup.py', message)

    def test_timeout_is_logged_and_brakes(self):
        with (
            patch('return_pickup.sys.stdin.isatty', return_value=True),
            patch('return_pickup.rclpy.init'),
            patch('return_pickup.rclpy.try_shutdown'),
            patch('return_pickup.FineAlign', return_value=self.node),
            patch('return_pickup.keyboard', return_value=nullcontext()),
            patch('return_pickup.run', side_effect=RuntimeError('仪器箱对准超时')),
        ):
            self.assertEqual(demo.main(['--target', 'instrument']), 1)
        self.node.publish.assert_called_once_with()
        result = self.node.get_logger.return_value.error.call_args.args[0]
        self.assertIn('仪器箱对准超时', result)
        self.assertIn('勿抓取', result)
