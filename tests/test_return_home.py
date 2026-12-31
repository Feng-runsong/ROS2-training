# 【文件职责】测试墙面定位、实测转心、深度地图、A*、路径复核、传感器同步及返程状态机。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/training_vision/scripts'))
from local_navigation import (GOAL, LocalMap, ReturnController, TurnCentre, WallTracker, cells,
                              clear_line, forward, lidar_points, plan, turn_sweep, wrap, xy)
from return_home import DepthReport, DepthSync, ReturnHome, interlock


def room(x, y, yaw):
    """Analytic returns for a rectangular room. No field coordinates in navigation."""
    a, b = np.meshgrid(np.linspace(-math.pi, math.pi, 360),
                       np.linspace(-.35, .60, 16))
    c, s = np.cos(a + yaw), np.sin(a + yaw)
    sx, sy = x - .06 * math.cos(yaw), y - .06 * math.sin(yaw)
    with np.errstate(divide='ignore'):
        r = np.minimum((np.where(c > 0, 4., -1.) - sx) / c,
                       (np.where(s > 0, 1.5, -2.5) - sy) / s)
        r = np.minimum(r, np.where(b < 0, -.4 / np.tan(b), np.inf))
    z = r * np.tan(b)
    p = np.stack([r * np.cos(a), r * np.sin(a), z], axis=-1)
    p[z > .20] = np.inf
    return lidar_points(p)


def mapped_box(grid, x, y):
    box = np.mgrid[-.10:.105:.01, -.10:.105:.01].reshape(2, -1).T + (x, y)
    grid.observe((0, 0, 0), box, np.empty((0, 2)))


def drive_step(pose, v, w, offset):
    """Integrate one 100 ms tick about the physical axle, with 9% yaw slip."""
    x, y, yaw = pose
    end = wrap(yaw + .091 * w)
    shift = .1 * v * forward(yaw) + offset * (forward(yaw) - forward(end))
    return (x + shift[0], y + shift[1], end)


class NavigationTest(unittest.TestCase):
    def test_learn_turn_centre_only_during_pure_rotation(self):
        tracker = TurnCentre()
        for offset in (0., .14, .185):
            for angle in np.arange(2.8, 5.4, .13):
                position = np.array([.2, -.1]) - offset * forward(angle)
                tracker.observe((*position, wrap(angle)), True)
            self.assertAlmostEqual(tracker.offset, offset, places=6)
            tracker.observe((0., 0., 0.), False)
        count = list(tracker.samples)
        tracker.observe((0., 0., 0.), True)
        tracker.observe((.15, .10, .40), True)
        self.assertEqual(list(tracker.samples), count)

    def test_small_manual_offset_at_each_front_row_station(self):
        # Reproduce 20 cm reverse, 0.5 rad rotation and a box shifted 8 cm.
        for home_y in (1.5, .5, -.5, -1.5):
            with self.subTest(home_y=home_y):
                world = LocalMap()
                world.seen[:] = 1
                for side in (-2., 2.):
                    world.walls[:, cells((0., side - home_y))[1]] = 1
                for y in (1.5, .5, -.5, -1.5):
                    mapped_box(world, .525 if y == home_y else .445, y - home_y)
                pose = (*(np.array([-.015, 0.]) - .185 * forward(.5)), .5)
                ctrl = ReturnController(0.)
                for _ in range(180):
                    v, w = ctrl.command(world, pose, .185)
                    self.assertFalse(ctrl.blocked, ctrl.state)
                    if ctrl.state == '到位':
                        break
                    pose = drive_step(pose, v, w, .185)
                    self.assertTrue(world.swept_clear(np.array([pose])))
                self.assertEqual(ctrl.state, '到位')

    def test_return_from_offset_turn_near_pickup_box(self):
        world = LocalMap()
        world.seen[:] = 1
        mapped_box(world, .445, 0.)
        world.walls[157, 200:] = 1
        # Reconstruct the observed turn from 14.0 to 22.6 cm off home.
        def on_arc(degrees):
            angle = math.radians(degrees)
            return (*(np.array([.029, .041]) - .185 * forward(angle)), angle)

        for pose in (on_arc(34.1), on_arc(-85.2), (-.232, -.28, 1.15)):
            with self.subTest(start=pose):
                ctrl = ReturnController(0.)
                for _ in range(220):
                    v, w = ctrl.command(world, pose, .185)
                    self.assertFalse(ctrl.blocked, ctrl.state)
                    if ctrl.state == '到位':
                        break
                    pose = drive_step(pose, v, w, .185)
                    self.assertTrue(world.swept_clear(np.array([pose])))
                self.assertEqual(ctrl.state, '到位')
                self.assertLessEqual(math.hypot(*pose[:2]), .025)
                self.assertLessEqual(abs(pose[2]), .035)
                self.assertEqual((v, w), (0., 0.))

    def test_side_approach_survives_pivot_drift_and_centre_swing(self):
        world = LocalMap()
        world.seen[:] = 1
        mapped_box(world, .445, 0.)
        mapped_box(world, .445, -1.)
        ctrl = ReturnController(0.)
        # Logged poses with sub-millimetre jitter near the 63.4 cm stop.
        for x, y, deg in ((-.077, -.444, -25.), (-.076, -.595, 24.),
                          (-.0536, -.631, 36.8), (-.054, -.631, 36.8),
                          (-.037, -.651, 45.7), (.009, -.683, 64.6)):
            pose = x, y, math.radians(deg)
            v, w = ctrl.command(world, pose, .181)
            self.assertEqual(v, 0.)
            self.assertGreater(w, 0.)
            self.assertEqual(ctrl.state, '转向入位')
        for _ in range(260):
            v, w = ctrl.command(world, pose, .181)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .185)
        self.assertEqual(ctrl.state, '到位')
        self.assertLessEqual(math.hypot(*pose[:2]), .025)
        self.assertLessEqual(abs(pose[2]), .035)

    def corner_map(self, side=1):
        world = LocalMap()
        world.seen[:] = 1
        mapped_box(world, .455, .005 * side)
        mapped_box(world, .455, 1.005 * side)
        world.walls[157, :] = 1
        world.walls[:, GOAL[1] + 75 * side] = 1
        return world

    def test_return_near_box_takes_clear_long_turn(self):
        # Before and after the original short turn stopped, plus a mirror
        # to ensure that the direction comes from the map.
        for x, y, angle, side in ((-.028, .808, 120.7, 1), (.011, .842, 137.9, 1),
                                  (.011, .842, 137.9, -1)):
            with self.subTest(angle=angle, side=side):
                world = self.corner_map(side)
                home = .028 * side
                pose = (x, y * side, home + math.radians(angle) * side)
                ctrl = ReturnController(home)
                for i in range(420):
                    v, w = ctrl.command(world, pose, .185)
                    if i == 0:
                        self.assertEqual(v, 0.)
                        self.assertLess(w * side, 0.)
                        self.assertIn('反向绕转', ctrl.state)
                    self.assertFalse(ctrl.blocked, ctrl.state)
                    if ctrl.state == '到位':
                        break
                    pose = drive_step(pose, v, w, .185)
                    self.assertTrue(world.swept_clear(np.array([pose])))
                self.assertEqual(ctrl.state, '到位')
                self.assertLessEqual(math.hypot(*pose[:2]), .025)
                self.assertLessEqual(abs(wrap(pose[2] - home)), .035)

    def test_both_turns_blocked_stop_before_swing(self):
        world = self.corner_map()
        ctrl = ReturnController(.028)
        pose = (-.028, .808, .028 + math.radians(120.7))
        v, w = ctrl.command(world, pose, .185)
        self.assertLess(w, 0.)
        pose = drive_step(pose, v, w, .185)
        # A second box now obstructs the far side of the long turn.
        mapped_box(world, -.60, .96)
        self.assertTrue(world.swept_clear(np.array([pose])))
        for _ in range(3):
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            if ctrl.blocked:
                break
        self.assertTrue(ctrl.blocked)
        self.assertIn('净空不足', ctrl.state)

    def test_new_obstacle_overrides_staging_preference(self):
        world = LocalMap()
        world.seen[:] = 1
        mapped_box(world, .445, 0.)
        ctrl = ReturnController(0.)
        pose = (-.054, -.631, math.radians(36.8))
        self.assertGreater(ctrl.command(world, pose, .181)[1], 0.)
        mapped_box(world, 0., 0.)
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertTrue(ctrl.blocked)

    def test_sweep_checks_tail_arm_and_occupied_home(self):
        world = LocalMap()
        turn = turn_sweep((.185, 0.), .185, 0., math.pi / 2)
        self.assertFalse(world.swept_clear(turn))  # Unknown floor.
        world.seen[:] = 1
        world.low[tuple(cells((-.14, -.34)))] = 1
        self.assertTrue(world.swept_clear(turn[[0, -1]]))
        self.assertFalse(world.swept_clear(turn))
        world.low[:] = 0
        world.low[tuple(cells((.48, 0.)))] = 1
        self.assertTrue(world.swept_clear(turn))
        world.walls[tuple(cells((.48, 0.)))] = 1
        self.assertFalse(world.swept_clear(turn))
        world.walls[:] = 0
        mapped_box(world, .12, 0.)
        ctrl = ReturnController(0.)
        self.assertEqual(ctrl.command(world, (-.55, 0., 0.), .185), (0., 0.))
        self.assertTrue(ctrl.blocked)
        self.assertIn('被占用', ctrl.state)

    def test_localisation_while_turning_and_crossing_pi(self):
        tracker = WallTracker()
        for i in range(90):
            truth = (.01 * i, -.006 * i, -.38 + i * .085)
            pose = tracker.update(room(*truth))
            self.assertIsNotNone(pose)
            np.testing.assert_allclose(pose[:2], truth[:2], atol=.004)
            self.assertLess(abs(wrap(pose[2] - truth[2])), .004)
        self.assertIsNone(tracker.update(np.empty((0, 3))))

    def test_depth_clears_old_box_only_when_visible(self):
        grid = LocalMap()
        k = [470., 0., 320., 0., 470., 180.]
        rays = math.sin(.75) + math.cos(.75) * (np.arange(360)[:, None] - 180.) / 470.
        floor = np.repeat(.53 / rays, 640, axis=1)
        box = floor.copy()
        box[70:200, 260:380] *= .33 / .53
        grid.camera((0., 0., 0.), box, k)
        self.assertGreater(grid.low.sum(), 0)
        original = grid.low.copy()
        for _ in range(5):
            grid.camera((0., 0., math.pi), floor, k)
        np.testing.assert_array_equal(grid.low, original)
        for _ in range(5):
            grid.camera((0., 0., 0.), floor, k)
        self.assertLess(grid.low.sum(), original.sum() * .1)
        self.assertFalse(grid.camera((0, 0, 0), np.full_like(floor, np.nan), k))

    def test_displaced_box_replan_and_heading(self):
        for offset in (0., .185):
            with self.subTest(offset=offset):
                self.check_detour(offset)

    def check_detour(self, offset):
        grid = LocalMap()
        grid.seen[:] = 1
        pose = [1.65, 0., -3.1]
        ctrl = ReturnController(3.1)
        minimum = 2.
        max_offset = 0.
        for i in range(900):
            if i == 12:
                mapped_box(grid, .82, 0.)
            v, w = ctrl.command(grid, pose, offset)
            if i == 12:
                self.assertEqual((v, w), (0., 0.))
            if i == 13:
                self.assertGreaterEqual(ctrl.replans, 2)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, offset)
            minimum = min(minimum, math.hypot(max(abs(pose[0] - .82) - .1, 0),
                                               max(abs(pose[1]) - .1, 0)))
            max_offset = max(max_offset, abs(pose[1]))
        self.assertEqual(ctrl.state, '到位', (pose, ctrl.path))
        self.assertGreater(minimum, .32)
        self.assertGreater(max_offset, .42)
        self.assertLess(math.hypot(*pose[:2]), .024)
        self.assertLess(abs(wrap(pose[2] - 3.1)), .036)

    def test_stationary_obstacles_and_closed_route(self):
        grid = LocalMap()
        grid.seen[:] = 1
        ctrl = ReturnController(0.)
        mapped_box(grid, 0., 0.)
        self.assertEqual(ctrl.command(grid, (1., 0., 0.)), (0., 0.))
        self.assertIn('被占用', ctrl.state)
        grid.low[:] = 0
        grid.walls[GOAL[0] + 31, :] = 1
        self.assertEqual(ctrl.command(grid, (1.4, 0., 0.)), (0., 0.))
        self.assertIn('未找到', ctrl.state)
        grid.walls[:] = 0
        mapped_box(grid, 1.25, 0.)
        self.assertEqual(ctrl.command(grid, (1., 0., 0.)), (0., 0.))
        self.assertIn('车身', ctrl.state)

    def test_axle_can_pass_a_bend_before_centre_but_cannot_cut_it(self):
        grid = np.ones((401, 401), dtype=bool)
        ctrl = ReturnController(0.)
        pose = (.27, -1.26, .483)
        pivot = np.array(pose[:2]) + .185 * forward(pose[2])
        start, axle = tuple(cells(pose[:2])), tuple(cells(pivot))
        bend, following = (223, 142), (246, 184)
        grid[219, 144] = False
        self.assertFalse(clear_line(grid, start, following))
        self.assertTrue(clear_line(grid, start, axle))
        self.assertTrue(clear_line(grid, axle, following))
        ctrl.path = [bend, following, GOAL]
        ctrl.follow(grid, pose, pivot)
        self.assertEqual(ctrl.path, [following, GOAL])
        self.assertEqual(ctrl.state, '沿路线返程')
        grid[axle] = False
        self.assertEqual(ctrl.follow(grid, pose, pivot), (0., 0.))
        self.assertEqual(ctrl.path, [])

    def test_new_grid_route_rejects_unreachable_corner_at_offset_pivot(self):
        from unittest.mock import patch
        grid = np.ones((401, 401), dtype=bool)
        pose = (0., 0., 0.)
        pivot = np.array([.185, 0.])
        start = tuple(cells(pose[:2]))
        axle = tuple(cells(pivot))
        bend, following = (210, 200), (210, 220)
        grid[205, 210] = False
        grid[209, 208] = False
        self.assertTrue(clear_line(grid, start, bend))
        self.assertTrue(clear_line(grid, bend, following))
        self.assertFalse(clear_line(grid, start, following))
        self.assertFalse(clear_line(grid, axle, following))
        ctrl = ReturnController(0., xy(following))
        with patch('local_navigation.plan', return_value=[bend, following]):
            self.assertEqual(ctrl.follow(grid, pose, pivot), (0., 0.))
        self.assertTrue(ctrl.blocked, ctrl.state)
        self.assertIn('拐点受阻', ctrl.state)
        self.assertEqual(ctrl.path, [])

    def test_repeated_route_invalidation_at_same_pose_is_terminal(self):
        grid = np.ones((401, 401), dtype=bool)
        pose = (1., 0., 0.)
        pivot = np.array([1.185, 0.])
        ctrl = ReturnController(0.)
        invalid = tuple(cells((.5, 0.)))
        grid[invalid] = False
        for attempt in range(2):
            ctrl.path = [invalid, GOAL]
            self.assertEqual(ctrl.follow(grid, pose, pivot), (0., 0.))
            self.assertEqual(ctrl.blocked, attempt == 1, ctrl.state)
            self.assertFalse(ctrl.path)

    def test_nonzero_command_with_frozen_pose_is_bounded(self):
        world = LocalMap()
        world.seen[:] = 1
        ctrl = ReturnController(0.)
        pose = (-1., 0., 0.)
        for _ in range(51):
            motion = ctrl.command(world, pose, .185)
            if ctrl.blocked:
                break
        self.assertTrue(ctrl.blocked, ctrl.state)
        self.assertEqual(motion, (0., 0.))
        self.assertIn('未取得', ctrl.state)

    def test_no_cutting_corners(self):
        grid = np.zeros((9, 9), dtype=bool)
        grid[2, 2] = grid[3, 3] = True
        self.assertFalse(clear_line(grid, (2, 2), (3, 3)))
        self.assertFalse(plan(grid, (2, 2), (3, 3)))

    def test_safety(self):
        times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], 1.)
        self.assertFalse(interlock(1., times, False, True, 1))
        for inputs in [(1.5, times, False, True, 1), (1., times, True, True, 1),
                       (1., times, None, True, 1), (1., times, False, False, 1),
                       (1., times, False, True, 2), (.5, times, False, True, 1)]:
            self.assertTrue(interlock(*inputs))

    def test_final_turn_tolerates_position_jitter(self):
        ctrl = ReturnController(.8)
        grid = LocalMap()
        grid.seen[:] = 1
        for x in (.016, .018, .023, .020):
            v, w = ctrl.command(grid, (x, 0., 0.))
            self.assertEqual(v, 0.)
            self.assertGreater(w, 0.)
        self.assertEqual(ctrl.command(grid, (.02, 0., .79)), (0., 0.))
        self.assertEqual(ctrl.state, '到位')

    def test_low_lidar_hits_remembered_and_cleared(self):
        grid = LocalMap()
        pose = (0., 0., 0.)
        cloud = room(*pose)
        # Simulate a return on a box face on the way to the floor.
        floor = cloud[(abs(cloud[:, 2]) < .005) & (cloud[:, 0] > .9)][0]
        hit = (floor - [-.06, 0, .4]) * .65 + [-.06, 0, .4]
        grid.lidar(pose, hit[None, :])
        key = tuple(cells(hit[:2]))
        self.assertTrue(grid.low[key])
        for _ in range(5):
            grid.lidar(pose, cloud[cloud[:, 0] < 0])
        self.assertTrue(grid.low[key])
        for _ in range(5):
            grid.lidar(pose, cloud)
        self.assertFalse(grid.low[key])

    def test_manual_keys_in_terminal(self):
        import os
        from unittest.mock import Mock, patch
        from return_home import keyboard, read_key

        node = Mock(mode='手动', waiting=False, stationary=True, sealed=False, arm_home=True,
                    depth_report=None, deadline=0., last_tick=0., last_log=0., motion=(0., 0.))
        node.count_publishers.return_value = 1
        node.tracker.home = node.tracker.pose = (0., 0., 0.)
        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        with os.fdopen(slave) as terminal, patch('sys.stdin', terminal), keyboard():
            for i, (keys, expected) in enumerate((
                ('i', (.05, 0.)), (',', (-.05, 0.)), ('j', (0., .25)), ('l', (0., -.25)),
                ('J', (0., .25)), ('L', (0., -.25)), ('，', (-.05, 0.)),
                ('\x1b[A', (.10, 0.)), ('\x1b[B', (-.10, 0.)),
                ('\x1b[C', (0., -.50)), ('\x1bOD', (0., .50)),
                ('\x1b[Ai', (.05, 0.)), ('j\x1b[D', (0., .50)),
                ('\x1b[B \x1b[A', (0., 0.)),
                ('\x1b[A\x1b[Ak\x1b[A', (0., 0.)), ('ii j', (0., 0.)),
                ('\x1bO', (0., 0.)), ('?', (0., 0.)),
            ), 1):
                with self.subTest(keys=keys):
                    os.write(master, keys.encode())
                    node.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], i)
                    node.get_clock.return_value.now.return_value.nanoseconds = i * 10**9
                    ReturnHome.tick(node, read_key())
                    node.publish.assert_called_with(*expected)
            os.write(master, b'iiQj')
            self.assertEqual(read_key(), 'q')
            self.assertEqual(read_key(), '')

    def test_keyboard_stops_and_preserves_home(self):
        from unittest.mock import Mock
        node = Mock(mode='初始化', stationary=True, settled=None, last_tick=0., depth_report=None, waiting=False,
                    sealed=False, arm_home=True, deadline=0.)
        node.count_publishers.return_value = 1
        node.tracker.home = node.tracker.pose = (0., 0., .6)
        node.pivot = Mock(offset=0.)
        node.map = LocalMap()
        node.map.seen[:] = 1
        node.stop = ReturnHome.stop.__get__(node)

        def key(t, press=''):
            node.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], t)
            node.get_clock.return_value.now.return_value.nanoseconds = int(t * 1e9)
            ReturnHome.tick(node, press)

        key(1., 'i')
        node.publish.assert_not_called()
        key(1.6)
        self.assertEqual(node.mode, '手动')
        key(1.7, 'i')
        node.publish.assert_called_with(.05, 0.)
        key(2.1)
        node.publish.assert_called_with(0., 0.)
        node.tracker.pose = (-1., 0., 0.)
        key(2.2, 'r')
        node.publish.assert_called_with()
        key(2.8)
        key(2.9)
        key(3.)
        node.publish.assert_called_with(.10, 0.)
        key(3.1, 'k')
        node.publish.assert_called_with()
        self.assertEqual(node.mode, '手动')
        key(3.15, 'k')
        self.assertIn('x=-1.000 y=+0.000', node.report.call_args.args[0])
        key(3.2, 'r')
        key(3.8)
        node.tracker.pose = (0., 0., 0.)
        key(4.)
        node.publish.assert_called_with(0., .28)
        node.tracker.pose = (0., 0., .6)
        key(4.1)
        key(4.7)
        self.assertEqual(node.mode, '手动')
        self.assertIn('复位成功', node.report.call_args.args[0])

    def test_ros_sensor_callbacks_and_home_clearance(self):
        from unittest.mock import Mock
        from cv_bridge import CvBridge
        from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
        from std_msgs.msg import Header
        node = Mock(mode='初始化', stationary=True, arm_home=True, sealed=False,
                    tracker=WallTracker(), map=LocalMap(), times={}, bridge=CvBridge(),
                    pivot=TurnCentre(), turning=False,
                    sync=DepthSync(), k=None, depth_report=None)
        node.update_depth = ReturnHome.update_depth.__get__(node)
        header = Header(frame_id='lidar_link')
        header.stamp.sec = 7
        raw = room(0., 0., .1) - (-.06, 0, .4)
        cloud = create_cloud_xyz32(header, raw.astype(np.float32))
        ReturnHome.cloud(node, cloud)
        self.assertEqual(node.times['雷达定位'], 7.)
        node.k = [470., 0., 320., 0., 470., 180.]
        rays = math.sin(.75) + math.cos(.75) * (np.arange(360)[:, None] - 180.) / 470.
        depth = np.repeat(.53 / rays, 640, axis=1)
        image = node.bridge.cv2_to_imgmsg((depth * 1000).astype(np.uint16), encoding='16UC1')
        image.header.stamp.sec = 7
        ReturnHome.depth(node, image)
        self.assertEqual(node.times['深度图'], 7.)
        mapped_box(node.map, .445, 0.)
        self.assertTrue(node.map.traversable()[GOAL])

    def test_depth_matching_before_and_after_scan(self):
        from sensor_msgs.msg import Image
        sync = DepthSync()
        sync.add_pose(1., 'first')
        sync.add_pose(1.2, 'second')
        delayed = Image()
        delayed.header.stamp.sec = 1
        sync.add_image(delayed)
        self.assertEqual(list(sync.pairs()), [(delayed, 'first')])
        early = Image()
        early.header.stamp.sec = 1
        early.header.stamp.nanosec = 400000000
        sync.add_image(early)
        self.assertEqual(list(sync.pairs()), [])
        sync.add_pose(1.42, 'third')
        self.assertEqual(list(sync.pairs()), [(early, 'third')])
        sync.add_image(delayed)
        self.assertFalse(list(sync.pairs()))
        self.assertIn('超时', sync.status(2.))

    def test_depth_dropout_recovery_and_cancel(self):
        from unittest.mock import Mock
        node = Mock(mode='手动', stationary=True, settled=None, last_tick=0., depth_report=None,
                    waiting=False, pause_since=None, sealed=False, arm_home=True,
                    sync=DepthSync(), deadline=5., motion=(.05, 0.))
        node.count_publishers.return_value = 1
        node.tracker.home = (0., 0., .4)

        def tick(t, depth=True, key=''):
            node.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], t)
            if not depth:
                node.times['深度图'] -= .5
            node.get_clock.return_value.now.return_value.nanoseconds = int(t * 1e9)
            ReturnHome.tick(node, key)

        tick(1., False)
        node.publish.assert_called_with()
        tick(1.2)
        node.publish.assert_called_with(0., 0.)
        self.assertIn('数据已恢复', node.report.call_args.args[0])
        tick(1.4, key='r')
        tick(2.)
        self.assertEqual(node.mode, '复位')
        previous = node.controller
        tick(2.1, False)
        node.publish.assert_called_with()
        tick(2.35)
        self.assertEqual(node.mode, '制动')
        self.assertIsNot(node.controller, previous)
        self.assertEqual(node.controller.home_yaw, .4)
        tick(2.9)
        tick(3., False)
        tick(3.1, False, 'k')
        tick(3.2)
        self.assertEqual(node.mode, '手动')
        tick(3.3, key='r')
        tick(3.9)
        tick(4., False)
        tick(5.6, False)
        tick(5.7)
        self.assertEqual(node.mode, '手动')
        node.publish.assert_called_with(0., 0.)

    def test_sensor_policy_matches_bridge_and_keeps_latest(self):
        from unittest.mock import Mock
        from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
        for sensor, configure in [('lidar', ReturnHome.configure_lidar),
                                  ('depth', ReturnHome.configure_depth)]:
            with self.subTest(sensor=sensor):
                node = Mock(depth_policy=None, depth_sub=None, lidar_policy=None, lidar_sub=None)
                publishers = node.get_publishers_info_by_topic
                publishers.return_value = []
                configure(node)
                node.create_subscription.assert_not_called()
                publishers.return_value = [Mock(qos_profile=QoSProfile(depth=10))]
                configure(node)
                configure(node)
                node.create_subscription.assert_called_once()
                profile = node.create_subscription.call_args.args[-1]
                self.assertEqual(profile.reliability, ReliabilityPolicy.RELIABLE)
                self.assertEqual(profile.depth, 1)
                publishers.return_value.append(Mock(qos_profile=qos_profile_sensor_data))
                configure(node)
                node.destroy_subscription.assert_called_once()
                self.assertEqual(getattr(node, sensor + '_policy'), ReliabilityPolicy.BEST_EFFORT)

    def test_logged_idle_gaps_do_not_enable_motion(self):
        from unittest.mock import Mock
        node = Mock(mode='手动', stationary=True, last_tick=0., depth_report=None,
                    waiting=False, pause_since=None, sealed=False, arm_home=True,
                    sync=DepthSync(), deadline=0., motion=(0., 0.))
        node.count_publishers.return_value = 1

        def tick(now, age, key=''):
            node.times = dict.fromkeys(['里程计', '关节', '深度图', '雷达定位'], now)
            node.times['深度图'] -= age
            node.get_clock.return_value.now.return_value.nanoseconds = int(now * 1e9)
            ReturnHome.tick(node, key)

        for duration in (.05, .16, .31):
            tick(1., .39)
            tick(1. + duration, .39 + duration)
            node.publish.assert_called_with()
            tick(1.4, .05)
            node.last_tick = 0.
        node.report.assert_not_called()
        tick(2., .41, 'i')
        node.publish.assert_called_with()
        self.assertTrue(node.waiting)
        tick(2.2, .04)
        node.publish.assert_called_with(0., 0.)
        tick(3.1, .9)
        self.assertIn('停车等待', node.report.call_args.args[0])

    def test_depth_report_counts_episodes(self):
        report = DepthReport(1.)
        for now, valid in [(1.4, 1.), (1.5, 1.), (1.6, 1.6), (2.3, 1.6)]:
            self.assertIsNone(report.sample(now, valid))
        self.assertIn('超时 2 次', report.sample(11., 11.))
        self.assertAlmostEqual(report.peak, .7)
