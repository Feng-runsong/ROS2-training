# 【文件职责】以合成局部地图扫描 3 号工位脱困灵敏度，不使用 Gazebo 真值控制。
# 【调用时机】加载 ROS 与视觉环境后用 python tests/check_escape.py 执行独立检查。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline station-3 sensitivity sweep, without reverse history or Gazebo truth in control."""
import numpy as np

from test_pickup_faces import FaceTests, mapped_box, forward, cells, drive_step, FaceController


def run(index):
    world, _ = FaceTests.narrow_start()
    world.trail.clear()
    for x in (1.445, .445):
        mapped_box(world, x, 2.)
    world.walls[:, cells(2.5)] = 1
    pivot = np.array([.790, 1.715]) + .185 * forward(np.deg2rad(42))
    pivot += (.012 * (index % 3 - 1), .014 * (index // 3 - 1))
    yaw = np.deg2rad(42 + 5 * index)
    pose = (*(pivot - .185 * forward(yaw)), yaw)
    world.trail.append(pose)
    ctrl = FaceController(0.)
    for tick in range(900):
        v, w = ctrl.command(world, pose, .185)
        if ctrl.blocked or ctrl.state == '到位':
            break
        if v < 0:
            raise AssertionError('Unverified reverse')
        pose = drive_step(pose, v, w, .185)
        if not world.swept_clear(np.array([pose])):
            raise AssertionError((index, tick, pose))
    print(index, tick, ctrl.state, flush=True)
    return ctrl.state == '到位' and ctrl.near_face(pose, ctrl.home_yaw)


if __name__ == '__main__':
    results = [run(index) for index in range(12)]
    print(sum(results), '/', len(results))
    raise SystemExit(int(not all(results)))
