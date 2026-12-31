# 【文件职责】加载真实受阻时保存的 npz 栅格及位姿扰动，离线回放脱困与入位过程。
# 【调用时机】加载 ROS 与视觉环境后用 python tests/check_recorded_maps.py 执行独立检查。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Replay real observed planning-failure maps and measured-pose perturbations offline."""
import math

import numpy as np

from test_pickup_faces import FaceController, FaceTests, drive_step
from local_navigation import wrap


PERTURBATIONS = (
    (0., 0., 0., 0.),
    (.003, 0., 0., 0.),
    (-.004, .002, 1.5, 0.),
    (0., -.005, -1.5, 0.),
    (.003, .005, 1., .003),
    (0., -.003, -.8, -.003),
)
MAPS = ('gazebo_short_leg_map.npz', 'gazebo_front_margin_map.npz')


def run_case(filename, perturbation):
    dx, dy, degrees, delta_offset = perturbation
    world, pose, offset = FaceTests.observed_snapshot(filename)
    pose = (pose[0] + dx, pose[1] + dy, pose[2] + math.radians(degrees))
    offset += delta_offset
    ctrl = FaceController(0.)
    print(filename, perturbation, flush=True)
    for tick in range(1300):
        v, w = ctrl.command(world, pose, offset)
        if tick == 0:
            print(' ', ctrl.state, flush=True)
        if ctrl.blocked or ctrl.state == '到位':
            break
        if v < 0:
            assert ctrl.retreat is not None
            assert world.straight_retreat_clear(ctrl.retreat[0], pose, -.5*v,
                                                release_front=ctrl.margin_retreat)
        if ctrl.margin_retreat:
            assert -.02 <= v <= 0. and w == 0.
        pose = drive_step(pose, v, w, offset)
        # Mirror the live pose history while leaving the measured obstacle
        # layers frozen. This is a kinematic regression, not a Gazebo run.
        if (math.dist(world.trail[-1][:2], pose[:2]) >= .01
                or abs(wrap(world.trail[-1][2] - pose[2])) >= .04):
            world.trail.append(pose)
        if not ctrl.margin_retreat:
            assert world.swept_clear(np.array([pose])), (tick, pose, ctrl.state)
    print(' ', tick, ctrl.state, flush=True)
    return ctrl.state == '到位' and ctrl.near_face(pose, ctrl.home_yaw)


if __name__ == '__main__':
    outcomes = [run_case(filename, perturbation)
                for filename in MAPS for perturbation in PERTURBATIONS]
    print(sum(outcomes), '/', len(outcomes))
    raise SystemExit(int(not all(outcomes)))
