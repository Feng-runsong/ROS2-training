# 【文件职责】以合成深度、地图及轮滑场景验证箱顶跟踪、选面、路径、扫掠、直退和分段脱困。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline approach selection with simulated depth frames and axle slip."""
from math import dist, pi
from pathlib import Path
import unittest

import yaml
from training_sim.field import walls_and_bars

import numpy as np

from test_realign_tool import depth_frame
from test_return_home import drive_step, mapped_box
from local_navigation import ReturnController, cells, forward, transform
from pickup_faces import BoxTrack, FaceController, REACH, recent_straight_distance, straight_segment
from realign_tool import PickupMap


def scene():
    world = PickupMap()
    world.seen[:] = 1
    world.box.center = np.array([REACH, 0.])
    mapped_box(world, REACH, 0.)
    return world


class FaceTests(unittest.TestCase):
    def test_depth_lock_and_moved_box(self):
        world = PickupMap()
        for x, y in ((.445, 0.), (.535, .04)):
            frame = depth_frame(x, y)
            old = world.box.center
            for _ in range(2):
                world.camera((0., 0., 0.), *frame)
                self.assertIs(world.box.center, old)
            world.camera((0., 0., 0.), *frame)
            self.assertLess(dist(world.box.center, (x, y)), .006)
        for _ in range(4):
            world.camera((0., 0., 0.), *depth_frame(1.445, 0.))
        self.assertLess(dist(world.box.center, (.535, .04)), .006)

    def test_clipped_top_does_not_move_the_tracked_box(self):
        world = scene()
        for x, y in ((1.05, 0.), (.60, .30), (.60, -.30)):
            # Camera sees just part of a box displaced by 8 cm.
            pose = (.525 - x, -y, 0.)
            for _ in range(3):
                world.camera(pose, *depth_frame(x, y))
            np.testing.assert_allclose(world.box.center, [REACH, 0.])
        for _ in range(3):
            world.camera((0., 0., 0.), *depth_frame(.525, 0.))
        self.assertLess(dist(world.box.center, (.525, 0.)), .006)

    def test_rotation_and_ambiguous_cluster(self):
        tracker = BoxTrack()
        square = np.mgrid[-.1:.105:.01, -.1:.105:.01].reshape(2, -1).T
        for _ in range(3):
            tracker.observe((0., 0., 0.), transform(square, (.445, 0., .31)))
        self.assertAlmostEqual(tracker.yaw, .31, places=4)
        for _ in range(4):
            tracker.observe((0., 0., 0.), np.vstack([square + (.445, .15), square + (.445, -.15)]))
        self.assertLess(dist(tracker.center, (.445, 0.)), .001)

    def approach(self, world, pose, side):
        ctrl = FaceController(0.)
        for _ in range(260):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .185)
            self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertEqual(ctrl.state, '到位')
        self.assertEqual(ctrl.side, side)
        self.assertLess(dist(pose[:2], ctrl.goal_xy), .12)

    def test_nearest_of_four_faces(self):
        for side in range(4):
            with self.subTest(side=side):
                world = scene()
                yaw = side * pi / 2
                start = world.box.center - .66 * forward(yaw)
                self.approach(world, (*start, yaw), side)

    def test_oblique_approach_between_two_rows(self):
        world = scene()
        for x in (.445, 1.445):
            for y in (-1., 0., 1.):
                mapped_box(world, x, y)
        self.approach(world, (.445, -.50, 1.2), 1)

    @staticmethod
    def food_at_left_wall():
        world = scene()
        for x in (.445, 1.445):
            for y in (0., -1., -2., -3.):
                mapped_box(world, x, y)
        world.walls[cells(-.855), cells(-1.):] = 1
        world.walls[cells(-.855), :cells(-2.) + 1] = 1
        world.walls[:, cells(.5)] = 1
        world.walls[:, cells(-3.5)] = 1
        world.box.center = np.array([.44, .01])
        world.box.yaw = np.deg2rad(2.5)
        return world

    def test_food_near_entrance_survives_one_cell_change(self):
        # Both starts from the station 1 log. A simulated extra edge cell
        # closes the A* goal, but the oriented chassis and wheels still fit.
        for x, y, angle, initial in ((.036, -.687, -132.5, .175), (-.271, -.861, 12.8, .185)):
            with self.subTest(angle=angle):
                world = self.food_at_left_wall()
                pose = (x, y, np.deg2rad(angle))
                ctrl = FaceController(0.)
                for tick in range(310):
                    if tick == 2:
                        goal = tuple(cells(ctrl.goal_xy))
                        self.assertTrue(world.traversable()[goal])
                        world.low[tuple(cells((.46, -.12)))] = 4
                        self.assertFalse(world.traversable()[goal])
                    offset = min(.185, initial + .0004 * tick)
                    v, w = ctrl.command(world, pose, offset)
                    self.assertFalse(ctrl.blocked, ctrl.state)
                    if ctrl.state == '到位':
                        break
                    pose = drive_step(pose, v, w, .185)
                    self.assertTrue(world.swept_clear(np.array([pose])))
                self.assertEqual(ctrl.state, '到位')
                self.assertEqual(ctrl.side, 1)
                self.assertTrue(ctrl.near_face(pose, ctrl.home_yaw))

    def test_recheck_same_face_once_then_switch_after_repeated_blockage(self):
        pose = (-.271, -.861, np.deg2rad(12.8))
        ctrl = FaceController(0.)
        for _ in range(2):
            world = self.food_at_left_wall()
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            self.assertEqual(ctrl.side, 1)
            self.assertNotEqual(ctrl.command(world, pose, .185), (0., 0.))
            mapped_box(world, .13, -.58)
            self.assertTrue(world.swept_clear(np.array([[*ctrl.goal_xy, ctrl.home_yaw]])))
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            self.assertTrue(ctrl.needs_brake)
            self.assertIn('右侧路线受阻', ctrl.state)
            self.assertIn('净空不足', ctrl.state)
        self.assertEqual(ctrl.command(self.food_at_left_wall(), pose, .185), (0., 0.))
        self.assertFalse(ctrl.blocked, ctrl.state)
        self.assertEqual(ctrl.side, 0)

    def check_forward_only(self, ctrl, world, pose, offset):
        # Missing reverse evidence forbids reversing. A forward-only detour is
        # admissible if every actual pose is clear and no reverse is issued.
        for _ in range(1000):
            self.assertIsNone(ctrl.retreat)
            if ctrl.blocked or ctrl.state == '到位':
                return
            searching = ctrl.search is not None
            v, w = ctrl.command(world, pose, offset)
            if searching:
                self.assertEqual((v, w), (0., 0.))
            self.assertGreaterEqual(v, 0.)
            pose = drive_step(pose, v, w, offset)
            self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
        self.fail(ctrl.state)

    def test_no_crossing_unseen_strip_or_new_barrier_on_long_entry(self):
        for unknown in (False, True):
            world = self.food_at_left_wall()
            pose = (-.271, -.861, np.deg2rad(12.8))
            ctrl = FaceController(0.)
            ctrl.command(world, pose, .185)
            self.assertNotEqual(ctrl.command(world, pose, .185), (0., 0.))
            if unknown:
                world.seen[cells(-.21):cells(-.03), :] = 0
            else:
                world.walls[cells(.10), :] = 1
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            self.assertTrue(ctrl.needs_brake)
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            for _ in range(250):
                if ctrl.blocked:
                    break
                self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            self.assertTrue(ctrl.blocked, ctrl.state)
            self.assertIsNone(ctrl.retreat)

    @staticmethod
    def narrow_start():
        world = scene()
        for x in (.445, 1.445):
            for y in (-2., -1., 0., 1.):
                mapped_box(world, x, y)
        world.walls[cells((-.85, 0))[0], :] = 1
        yaw = -np.deg2rad(2.5)
        start = np.array([.464, -.703])
        for d in np.linspace(.62, 0., 52):
            world.lidar((*(start - d * forward(yaw)), yaw), np.empty((0, 3)))
        return world, (*start, yaw)

    def test_logged_start_retraces_then_approaches_right_face(self):
        world, pose = self.narrow_start()
        self.assertFalse(world.swept_clear(np.array([pose])))
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
        self.assertIsNotNone(ctrl.retreat)
        origin, distance = ctrl.retreat
        self.assertTrue(.4 <= distance <= .60)
        for _ in range(300):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.needs_brake:
                self.assertEqual((v, w), (0., 0.))
                break
            self.assertTrue(-.03 <= v < 0.)
            self.assertEqual(w, 0.)
            pose = drive_step(pose, v, w, .185)
        self.assertTrue(ctrl.needs_brake)
        self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertAlmostEqual(dist(origin[:2], pose[:2]), distance, delta=.006)
        for _ in range(240):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .185)
            self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertEqual(ctrl.state, '到位')
        self.assertEqual(ctrl.side, 1)

    def test_do_not_start_blocked_first_turn_on_grid_route(self):
        # The original 12 cm retreat led to a valid A* route. The spin
        # toward its first waypoint swept the rear into the next cargo.
        world, _ = self.narrow_start()
        pose = (.222, -.544, -np.deg2rad(25.2))
        ctrl = ReturnController(.01, (.001, -.00445))
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertGreater(len(ctrl.path), 1)
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertTrue(ctrl.blocked)

    def test_logged_oblique_retreat_checks_whole_approach(self):
        for heading, dx, dy, offset in ((-25.2, .001, 0., .179), (-25.2, .005, -.01, .175),
                                       (-23., .005, 0., .185), (-27., 0., .005, .181)):
            with self.subTest(heading=heading, offset=offset):
                world, _ = self.narrow_start()
                world.box.center += (dx, dy)
                world.box.yaw = .01
                yaw = np.deg2rad(heading)
                start = np.array([.326, -.594])
                world.trail.clear()
                for d in np.linspace(.36, 0., 28):
                    world.lidar((*(start - d * forward(yaw)), yaw), np.empty((0, 3)))
                pose = (*start, yaw)
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                self.assertIsNotNone(ctrl.retreat)
                self.assertGreater(ctrl.retreat[1], .12)
                self.check_retreat_and_entry(ctrl, world, pose, .181, offset, 1)

    def check_retreat_and_entry(self, ctrl, world, pose, initial_offset, turn_offset, side):
        origin = pose
        stopped = False
        for _ in range(360):
            v, w = ctrl.command(world, pose, turn_offset if stopped else initial_offset)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.needs_brake:
                self.assertEqual((v, w), (0., 0.))
                stopped = True
            if not stopped:
                self.assertTrue(-.03 <= v < 0.)
                self.assertEqual(w, 0.)
                self.assertTrue(world.straight_retreat_clear(origin, pose, -.5 * v))
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .181)
            if stopped:
                self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertTrue(stopped)
        self.assertEqual(ctrl.state, '到位')
        self.assertEqual(ctrl.side, side)

    @staticmethod
    def short_entry(length, mirror=1):
        world, _ = FaceTests.narrow_start()
        # Last turn ended at x=.062 y=-.612. Earlier travel was at -17°.
        yaw = np.deg2rad(-3. * mirror)
        start = np.array([.323, -.625 * mirror])
        world.trail.clear()
        world.trail.append((.066, -.582 * mirror, np.deg2rad(-12.9 * mirror)))
        for d in np.linspace(length, 0., 20):
            world.lidar((*(start - d * forward(yaw)), yaw), np.empty((0, 3)))
        return world, (*start, yaw)

    def test_short_straight_entry_uses_angled_approach_on_either_side(self):
        for length, mirror, offset in ((.261, 1, .181), (.25, 1, .185), (.25, -1, .181)):
            with self.subTest(length=length, mirror=mirror):
                world, pose = self.short_entry(length, mirror)
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
                self.assertIsNotNone(ctrl.retreat, ctrl.state)
                self.assertTrue(ctrl.oblique)
                self.assertLessEqual(ctrl.retreat[1] + .02, length + 1e-8)
                side = 1 if mirror == 1 else 3
                self.check_retreat_and_entry(ctrl, world, pose, offset, offset, side)

    def test_angled_approach_needs_clear_and_recorded_reverse(self):
        for length, blocked in ((.21, False), (.261, True)):
            with self.subTest(length=length, blocked=blocked):
                world, pose = self.short_entry(length)
                if blocked:
                    mapped_box(world, -.16, -.61)
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                self.check_forward_only(ctrl, world, pose, .181)
                self.assertIsNone(ctrl.retreat)

    @staticmethod
    def cross_column_entry():
        # Station 1 to the gap between stations 3 and 4, with a measured
        # in-place turn from -29.2 to +8.2 degrees before the last 27 cm.
        world = scene()
        for x in (.445, 1.445):
            for y in (0., -1., -2., -3.):
                mapped_box(world, x, y)
        world.walls[cells((-.85, 0))[0], :] = 1
        world.walls[:, cells((0, .5))[1]] = 1
        world.walls[:, cells((0, -3.5))[1]] = 1
        start = np.array([.296, -2.404])
        before, after = np.deg2rad([-29.2, 8.2])
        pivot = start + (.181 - .27) * forward(after)
        for d in np.linspace(.34, 0., 28):
            world.trail.append((*(pivot - (.181 + d) * forward(before)), before))
        for yaw in np.linspace(before, after, 15):
            world.trail.append((*(pivot - .181 * forward(yaw)), yaw))
        for d in np.linspace(.27, 0., 22):
            world.trail.append((*(start - d * forward(after)), after))
        return world, (*start, after)

    def test_cross_column_retraces_two_legs_then_returns_to_food(self):
        world, pose = self.cross_column_entry()
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertIsNotNone(ctrl.bend, ctrl.state)
        self.assertLessEqual(ctrl.retreat[1] + ctrl.bend.distance, .60)
        brakes = 0
        for _ in range(950):
            v, w = ctrl.command(world, pose, .181)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.needs_brake:
                self.assertEqual((v, w), (0., 0.))
                brakes += 1
            if v < 0:
                self.assertIn(brakes, (0, 2))
                self.assertGreaterEqual(v, -.03)
                self.assertEqual(w, 0.)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .181)
            world.lidar(pose, np.empty((0, 3)))
            self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertEqual(brakes, 3)
        self.assertEqual(ctrl.state, '到位')
        self.assertLess(dist(pose[:2], world.box.center), .55)
        self.assertEqual(ctrl.side, 0)

    def test_cross_column_requires_continuous_turn_and_clear_second_leg(self):
        for case in ('gap', 'drift', 'obstacle', 'during_turn', 'after_turn'):
            with self.subTest(case=case):
                world, pose = self.cross_column_entry()
                if case == 'gap':
                    for _ in range(7):
                        del world.trail[32]
                elif case == 'drift':
                    x, y, yaw = world.trail[35]
                    world.trail[35] = (x + .06, y, yaw)
                elif case == 'obstacle':
                    mapped_box(world, -.46, -2.13)
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                if case in ('during_turn', 'after_turn'):
                    self.assertIsNotNone(ctrl.bend)
                    for _ in range(170):
                        v, w = ctrl.command(world, pose, .181)
                        if ctrl.needs_brake and (case == 'during_turn' or ctrl.bend.braking):
                            break
                        pose = drive_step(pose, v, w, .181)
                    self.assertTrue(ctrl.needs_brake)
                    if case == 'during_turn':
                        mapped_box(world, -.25, -2.15)
                    else:
                        mapped_box(world, -.46, -2.13)
                    self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                if case in ('gap', 'drift', 'obstacle'):
                    self.check_forward_only(ctrl, world, pose, .181)
                else:
                    self.assertTrue(ctrl.blocked, ctrl.state)
                self.assertIsNone(ctrl.retreat)

    @staticmethod
    def long_straight_entry():
        # Approximate stopped pose from the -22.4° run and 39.3 cm
        # reported clearance. Only four legacy stops pass the grid check.
        world = FaceTests.food_at_left_wall()
        world.box.center = np.array([REACH, 0.])
        world.box.yaw = 0.
        yaw = np.deg2rad(-22.4)
        start = np.array([.56, -2.492])
        for d in np.linspace(1.02, 0., 86):
            world.trail.append((*(start - d * forward(yaw)), yaw))
        return world, (*start, yaw)

    def test_long_entry_between_3_and_4_rechecks_then_approaches_food(self):
        world, pose = self.long_straight_entry()
        ctrl = FaceController(0.)
        stops = ctrl.retreat_stops(world, world.traversable(), pose, .65)
        self.assertEqual([cm for cm, _ in stops], [12, 16, 56, 60])
        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
        self.assertIsNotNone(ctrl.straight_tail, ctrl.state)
        self.assertLessEqual(ctrl.retreat[1] + ctrl.straight_tail[2], .90)
        brakes = 0
        for _ in range(950):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.needs_brake:
                brakes += 1
                self.assertEqual((v, w), (0., 0.))
            if brakes < 2:
                self.assertTrue(-.03 <= v <= 0.)
                self.assertEqual(w, 0.)
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .185)
            world.lidar(pose, np.empty((0, 3)))
            self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertEqual(brakes, 2)
        self.assertEqual(ctrl.state, '到位')
        self.assertEqual(ctrl.side, 0)
        self.assertTrue(ctrl.near_face(pose, ctrl.home_yaw))

    def test_long_entry_refuses_missing_trail_drift_and_new_obstacles(self):
        for case in ('gap', 'short', 'drift', 'behind', 'approach'):
            with self.subTest(case=case):
                world, pose = self.long_straight_entry()
                ctrl = FaceController(0.)
                if case == 'gap':
                    for _ in range(6):
                        del world.trail[27]
                elif case == 'short':
                    while len(world.trail) > 52:
                        world.trail.popleft()
                self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
                if case in ('drift', 'behind', 'approach'):
                    checkpoint = ctrl.straight_tail[0]
                    self.assertEqual(ctrl.command(world, checkpoint, .185), (0., 0.))
                    self.assertTrue(ctrl.needs_brake)
                    if case == 'drift':
                        checkpoint = (*checkpoint[:2], checkpoint[2] + .025)
                    elif case == 'behind':
                        mapped_box(world, -.36, -2.12)
                    else:
                        world.walls[:, cells(-1.5)] = 1
                    self.assertEqual(ctrl.command(world, checkpoint, .185), (0., 0.))
                if case in ('gap', 'short'):
                    # A missing earlier trace forbids a second reverse beyond
                    # the gap. The continuous tail can still support a shorter
                    # reverse that joins a fully checked global grid route.
                    while ctrl.grid_retreat_candidates and ctrl.search is not None:
                        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
                    if ctrl.retreat is None:
                        self.check_forward_only(ctrl, world, pose, .185)
                    else:
                        available = recent_straight_distance(world.trail, pose)
                        origin, distance = ctrl.retreat
                        self.assertLessEqual(distance + .02, available + 1e-8)
                        self.assertIsNone(ctrl.straight_tail)
                        self.assertTrue(world.straight_retreat_clear(origin, pose, distance + .02))
                        for _ in range(1300):
                            if ctrl.blocked or ctrl.state == '到位':
                                break
                            v, w = ctrl.command(world, pose, .185)
                            if v < 0:
                                self.assertIsNotNone(ctrl.retreat)
                                self.assertEqual(ctrl.retreat[0], origin)
                                self.assertTrue(world.straight_retreat_clear(origin, pose, -.5*v))
                            pose = drive_step(pose, v, w, .185)
                            self.assertTrue(world.swept_clear(np.array([pose])))
                        else:
                            self.fail(ctrl.state)
                else:
                    self.assertTrue(ctrl.blocked, ctrl.state)
                self.assertIsNone(ctrl.retreat)

    @staticmethod
    def station_three_map():
        # Fixed field coordinates are only used to reconstruct offline fixtures.
        config_path = Path(__file__).resolve().parents[1] / 'src/training_sim/config/field.yaml'
        config = yaml.safe_load(config_path.read_text())
        origin = np.array([.855, -.5])
        world = scene()
        for x in config['storage_rows']:
            for y in config['storage_columns']:
                mapped_box(world, *(np.array([x, y]) - origin))
        for name, position, size, _ in walls_and_bars(config, 1.):
            centre = np.array(position) - origin
            lo = np.maximum(cells(centre - np.array(size)/2), 0)
            hi = np.minimum(cells(centre + np.array(size)/2), np.array(world.low.shape)-1)
            if np.any(lo > hi):
                continue
            layer = world.low if name.startswith('bar_') else world.walls
            layer[lo[0]:hi[0]+1, lo[1]:hi[1]+1] = 4 if layer is world.low else 1
        return world

    def test_far_wall_reverse_hands_off_to_global_grid(self):
        # Offline reconstruction of the station-3 failure at (1.905, 1.820, 73.6°).
        for dx, dy, degrees in ((0., 0., 73.6), (.02, -.025, 68.), (-.025, .015, 78.)):
            with self.subTest(dx=dx, dy=dy, heading=degrees):
                world = self.station_three_map()

                pose = (1.905 + dx, 1.820 + dy, np.deg2rad(degrees))
                for d in np.linspace(.35, 0., 36):
                    world.trail.append((*(np.array(pose[:2]) - d * forward(pose[2])), pose[2]))
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                for _ in range(20):
                    if ctrl.retreat is not None or ctrl.blocked:
                        break
                    self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
                self.assertIsNotNone(ctrl.retreat, ctrl.state)
                self.assertTrue(ctrl.allow_grid_after_escape)
                self.assertLessEqual(ctrl.retreat[1] + .02, .35 + 1e-8)
                for _ in range(1300):
                    v, w = ctrl.command(world, pose, .181)
                    self.assertFalse(ctrl.blocked, ctrl.state)
                    if ctrl.state == '到位':
                        break
                    if v < 0.:
                        self.assertTrue(world.straight_retreat_clear(ctrl.retreat[0], pose, -.5*v))
                    pose = drive_step(pose, v, w, .181)
                    self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
                self.assertEqual(ctrl.state, '到位')
                self.assertTrue(ctrl.near_face(pose, ctrl.home_yaw))

    def test_station_three_blocked_corner_changes_face(self):
        # Approximate the 18:52 live pose and already rejected faces.
        world = self.station_three_map()
        pose = (1.231, 1.444, np.deg2rad(-132.5))
        ctrl = FaceController(0.)
        ctrl.tried_retreat = True
        ctrl.allow_grid_after_escape = True
        ctrl.center = world.box.center.copy()
        ctrl.angle = world.box.yaw
        ctrl.failures = {0: 2, 2: 1}
        ctrl.retries = 3
        ctrl.side = 1
        ctrl.home_yaw = pi / 2
        ctrl.goal_xy = ctrl.center - REACH * forward(ctrl.home_yaw)
        ctrl.active = ReturnController(ctrl.home_yaw, ctrl.goal_xy)
        saw_brake = False
        for _ in range(600):
            v, w = ctrl.command(world, pose, .186)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.needs_brake:
                saw_brake = True
                self.assertEqual((v, w), (0., 0.))
            if ctrl.state == '到位':
                break
            self.assertGreaterEqual(v, 0.)
            pose = drive_step(pose, v, w, .186)
            self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
        self.assertTrue(saw_brake)
        self.assertEqual(ctrl.state, '到位')
        self.assertEqual(ctrl.side, 3)

    def test_exhausted_faces_can_be_reconsidered_after_escape(self):
        world = scene()
        pose = (-.75, .8, 0.)
        ctrl = FaceController(0.)
        ctrl.tried_retreat = True
        ctrl.failures = {side: 2 for side in range(4)}
        ctrl.retries = 8
        for _ in range(800):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            self.assertGreaterEqual(v, 0.)
            pose = drive_step(pose, v, w, .185)
            self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
        self.assertGreaterEqual(ctrl.search_count, 1)
        self.assertEqual(ctrl.state, '到位')

    @staticmethod
    def observed_snapshot(filename):
        # Actual ROS occupancy map and trajectory, no simulated obstacle layout.
        path = (Path(__file__).resolve().parents[1] / 'training_records/b1_escape'
                / filename)
        with np.load(path, allow_pickle=False) as data:
            world = PickupMap()
            for layer in ('low', 'walls', 'seen'):
                setattr(world, layer, data[layer].copy())
            world.trail.extend(map(tuple, data['trail']))
            world.box.center = data['center'].copy()
            world.box.yaw = float(data['box_yaw'])
            return world, tuple(data['pose']), float(data['offset'])

    @staticmethod
    def short_leg_snapshot():
        return FaceTests.observed_snapshot('gazebo_short_leg_map.npz')

    def test_gazebo_short_straight_replays_real_observed_map(self):
        world, pose, offset = self.short_leg_snapshot()
        recorded = recent_straight_distance(world.trail, pose)
        self.assertGreater(recorded, .025)
        self.assertLess(recorded, .14)
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertIsNotNone(ctrl.bend, ctrl.state)
        self.assertIsNotNone(ctrl.retreat, ctrl.state)
        self.assertLessEqual(ctrl.retreat[1] + .02, recorded + 1e-8)
        for _ in range(1100):
            v, w = ctrl.command(world, pose, offset)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            if v < 0:
                self.assertIsNotNone(ctrl.retreat)
                self.assertTrue(world.straight_retreat_clear(ctrl.retreat[0], pose, -.5*v))
            pose = drive_step(pose, v, w, offset)
            self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
        self.assertEqual(ctrl.state, '到位')
        self.assertTrue(ctrl.near_face(pose, ctrl.home_yaw))

    def test_short_reverse_rejects_gap_in_previous_turn_history(self):
        world, pose, offset = self.short_leg_snapshot()
        trail = tuple(world.trail)
        _, first = straight_segment(trail, pose)
        world.trail.clear()
        world.trail.extend(trail[:first-6] + trail[first:])
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertIsNone(ctrl.bend)
        self.assertIsNone(ctrl.retreat)

    def test_short_reverse_rechecks_obstacle_before_motion(self):
        world, pose, offset = self.short_leg_snapshot()
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertIsNotNone(ctrl.retreat, ctrl.state)
        # A new low hit enters the short reverse sweep but is outside the
        # current footprint. No relaxation of the collision check is needed.
        point = np.array(pose[:2]) - .35 * forward(pose[2])
        world.low[tuple(cells(point))] = 4
        self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertTrue(ctrl.blocked, ctrl.state)

    @staticmethod
    def margin_snapshot():
        return FaceTests.observed_snapshot('gazebo_front_margin_map.npz')

    def test_actual_front_margin_recovery_then_reaches_box(self):
        world, pose, offset = self.margin_snapshot()
        self.assertFalse(world.swept_clear(np.array([pose])))
        self.assertFalse(world.straight_retreat_clear(pose, pose, .09))
        self.assertTrue(world.straight_retreat_clear(pose, pose, .09, release_front=True))
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertTrue(ctrl.margin_retreat, ctrl.state)
        self.assertLessEqual(ctrl.retreat[1] + .02,
                             recent_straight_distance(world.trail, pose) + 1e-8)
        restored = False
        for _ in range(1300):
            v, w = ctrl.command(world, pose, offset)
            self.assertFalse(ctrl.blocked, ctrl.state)
            if ctrl.state == '到位':
                break
            if ctrl.margin_retreat:
                self.assertTrue(-.02 <= v <= 0.)
                self.assertEqual(w, 0.)
            if v < 0:
                self.assertIsNotNone(ctrl.retreat)
                self.assertTrue(world.straight_retreat_clear(
                    ctrl.retreat[0], pose, -.5*v, release_front=ctrl.margin_retreat))
            pose = drive_step(pose, v, w, offset)
            # Match PickupMap.lidar's sampling of actual pose history.
            if (dist(world.trail[-1][:2], pose[:2]) >= .01
                    or abs(world.trail[-1][2] - pose[2]) >= .04):
                world.trail.append(pose)
            if not ctrl.margin_retreat:
                restored = True
                self.assertTrue(world.swept_clear(np.array([pose])), ctrl.state)
        self.assertTrue(restored)
        self.assertEqual(ctrl.state, '到位')
        self.assertTrue(ctrl.near_face(pose, ctrl.home_yaw))

    def test_margin_recovery_requires_known_reverse_and_clear_body(self):
        for case in ('no_history', 'rear_obstacle', 'body_obstacle', 'unknown'):
            with self.subTest(case=case):
                world, pose, offset = self.margin_snapshot()
                if case == 'no_history':
                    world.trail.clear()
                elif case == 'rear_obstacle':
                    point = np.array(pose[:2]) - .35 * forward(pose[2])
                    world.low[tuple(cells(point))] = 4
                elif case == 'body_obstacle':
                    world.low[tuple(cells(pose[:2]))] = 4
                else:
                    world.seen[:] = 0
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
                self.assertTrue(ctrl.blocked, ctrl.state)
                self.assertIsNone(ctrl.retreat)

    def test_margin_withdrawal_with_frozen_feedback_stops(self):
        world, pose, offset = self.margin_snapshot()
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, offset), (0., 0.))
        self.assertTrue(ctrl.margin_retreat)
        for _ in range(65):
            motion = ctrl.command(world, pose, offset)
            if ctrl.blocked:
                break
        self.assertTrue(ctrl.blocked)
        self.assertEqual(motion, (0., 0.))
        self.assertIn('未取得实际位移', ctrl.state)

    def test_margin_release_can_never_permit_forward_or_rotation(self):
        world, pose, _ = self.margin_snapshot()
        ahead = (*(np.array(pose[:2]) + .01 * forward(pose[2])), pose[2])
        turn = (*pose[:2], pose[2] + .10)
        self.assertFalse(world._swept_clear(np.array([pose, ahead]), None, release_front=True))
        self.assertFalse(world._swept_clear(np.array([pose, turn]), None, release_front=True))

    def test_pivot_only_rechecks_before_reversing(self):
        world, pose = self.short_entry(.31)
        pivot = pose[:2] + .181 * forward(pose[2])
        for yaw in np.linspace(pose[2], pose[2] + np.deg2rad(15), 20):
            pose = (*(pivot - .181 * forward(yaw)), yaw)
            world.trail.append(pose)
        ctrl = FaceController(0.)
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertIsNotNone(ctrl.bend)
        self.assertIsNone(ctrl.retreat)
        for _ in range(80):
            v, w = ctrl.command(world, pose, .181)
            self.assertEqual(v, 0.)
            if ctrl.needs_brake:
                break
            pose = drive_step(pose, v, w, .181)
        self.assertTrue(ctrl.needs_brake)
        self.assertEqual(ctrl.command(world, pose, .181), (0., 0.))
        self.assertLess(ctrl.command(world, pose, .181)[0], 0.)

    def final_pivot(self):
        # Approximate station 3 log, with an 8 degree final pivot after x=.790.
        world, _ = self.narrow_start()
        world.trail.clear()
        heading = np.deg2rad(42)
        start = np.array([.790, 1.715])
        for d in np.linspace(.17, 0., 15):
            world.trail.append((*(start - d * forward(heading)), heading))
        for x in (1.445, .445):
            mapped_box(world, x, 2.)
        world.walls[:, cells(2.5)] = 1
        pivot = start + .185 * forward(heading)
        for yaw in np.linspace(heading, heading + np.deg2rad(8), 22):
            pose = (*(pivot - .185 * forward(yaw)), yaw)
            world.lidar(pose, np.empty((0, 3)))
        ctrl = FaceController(0.)
        for _ in range(250):
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            if ctrl.exit_step is not None:
                break
        self.assertIsNotNone(ctrl.exit_step, ctrl.state)
        return ctrl, world, pose

    def test_final_pivot_stages_then_reaches_target(self):
        ctrl, world, pose = self.final_pivot()
        braked = False
        for _ in range(550):
            v, w = ctrl.command(world, pose, .185)
            self.assertFalse(ctrl.blocked, ctrl.state)
            self.assertGreaterEqual(v, 0.)
            if ctrl.needs_brake:
                self.assertEqual((v, w), (0., 0.))
                braked = True
            if ctrl.state == '到位':
                break
            pose = drive_step(pose, v, w, .185)
            self.assertTrue(world.swept_clear(np.array([pose])))
        self.assertTrue(braked)
        self.assertEqual(ctrl.state, '到位')

    def test_final_pivot_brakes_on_new_box(self):
        ctrl, world, pose = self.final_pivot()
        mapped_box(world, *ctrl.goal_xy)
        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
        self.assertTrue(ctrl.needs_brake)
        self.assertIsNone(ctrl.exit_step)

    def test_no_blind_reverse_or_reverse_through_box(self):
        for case in ('missing', 'turn', 'unknown', 'behind', 'too_close'):
            with self.subTest(case=case):
                world, pose = self.narrow_start()
                if case == 'missing':
                    world.trail.clear()
                elif case == 'turn':
                    world.trail[-4] = (*world.trail[-4][:2], .4)
                elif case == 'unknown':
                    world.seen[:cells((.25, 0.))[0], :] = 0
                elif case == 'behind':
                    mapped_box(world, -.12, -.69)
                else:
                    mapped_box(world, .445, -.98)
                ctrl = FaceController(0.)
                self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
                self.assertTrue(ctrl.blocked, ctrl.state)

    def test_retreat_stops_if_heading_changes_or_new_obstacle_appears(self):
        for obstruction in (False, True):
            world, pose = self.narrow_start()
            ctrl = FaceController(0.)
            ctrl.command(world, pose, .185)
            self.assertLess(ctrl.command(world, pose, .185)[0], 0.)
            if obstruction:
                mapped_box(world, -.12, -.69)
            else:
                pose = (*pose[:2], pose[2] + .04)
            self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
            self.assertTrue(ctrl.blocked)

    def test_origin_blocked_and_adjacent_cargo(self):
        world = scene()
        mapped_box(world, 0., 0.)
        mapped_box(world, .445, -1.)
        self.approach(world, (.15, -.44, 0.), 1)

    def test_stop_to_reselect_after_target_moves_or_goal_blocked(self):
        world = scene()
        pose = (-.6, 0., 0.)
        ctrl = FaceController(0.)
        for _ in range(2):
            ctrl.command(world, pose, .185)
        world.box.center[0] += .09
        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
        self.assertIsNone(ctrl.active)
        world.low[:] = 0
        mapped_box(world, *world.box.center)
        ctrl.command(world, pose, .185)
        self.assertAlmostEqual(ctrl.goal_xy[0], .09)
        mapped_box(world, *ctrl.goal_xy)
        self.assertEqual(ctrl.command(world, pose, .185), (0., 0.))
        self.assertIsNone(ctrl.active)
        ctrl.command(world, pose, .185)
        self.assertFalse(ctrl.blocked)
        self.assertNotEqual(ctrl.side, 0)

    def test_missing_or_unobserved_goal_stays_stopped(self):
        for center in (None, np.array([.445, 0.])):
            world = PickupMap()
            world.box.center = center
            ctrl = FaceController(0.)
            self.assertEqual(ctrl.command(world, (0., 0., 0.), .185), (0., 0.))
            self.assertTrue(ctrl.blocked)
