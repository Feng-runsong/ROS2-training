# 【文件职责】B1 视觉精调与安全确认模块。FineAlign 继承 ReturnHome，扩展目标跟踪、局部安全检查和视觉闭环。
# 【调用时机】return_pickup.py 的最后靠近阶段调用；也可独立运行近距离微调/检查。
# 【输入与输出】输入目标类别、三维点、雷达位置、深度图和互锁反馈；输出受限 v/w，停稳后 6 个有效定位并核验箱顶。
"""Reacquire a nearby, possibly displaced cargo box by its visual class."""
import argparse
from collections import deque
from contextlib import contextmanager
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

SCRIPTS = Path(__file__).resolve().parents[1] / 'src/training_vision/scripts'
sys.path.insert(0, str(SCRIPTS))
from local_navigation import LocalMap, command_sweep, forward, transform, wrap
from pickup_faces import BoxTrack, FaceController
from demo_steps import next_step
from return_home import CMD, SENSOR_GAPS, SENSOR_PAUSE, ReturnHome, interlock, stamp


TARGETS = {'food': '食品箱', 'tool': '工具箱', 'instrument': '仪器箱', 'medicine': '药品箱'}
POINT_MAX_AGE = .30
STOPPED_MAX_GAP = .80


# 为独立微调和 B1 定义共同目标类别、预览及共享检测参数。
def add_target_argument(parser):
    parser.add_argument('--target', choices=TARGETS, default='tool',
                        help='近处目标类别，food 食品、tool 工具（默认）、instrument 仪器、medicine 药品')
    parser.add_argument('--no-preview', action='store_true', help='不在当前终端启动相机预览')
    parser.add_argument('--shared-yolo', action='store_true', help='等待并复用 b1.py 启动的 YOLO')


# 根据参数和图形环境决定是否显示预览。
def preview_enabled(args):
    if args.no_preview:
        return False
    if not (os.getenv('DISPLAY') or os.getenv('WAYLAND_DISPLAY')):
        print('没有图形桌面，跳过相机预览。', flush=True)
        return False
    return True


# 在 LocalMap 基础上增加箱顶跟踪、实测来路及吸盘覆盖区域检查。
class PickupMap(LocalMap):
    """Check a patch around the actual pickup preset, independently of the YOLO centre."""
    pad_clear = False

    # 初始化父类地图、BoxTrack 与历史真实轨迹。
    def __init__(self):
        super().__init__()
        self.box = BoxTrack()
        # 仅保存雷达估计的实际轨迹，用于验证退路和恢复历史转向。
        self.trail = deque(maxlen=512)

    # 更新占据图；位置或朝向变化超过阈值才追加历史位姿。
    def lidar(self, pose, cloud):
        super().lidar(pose, cloud)
        if (not self.trail or math.dist(self.trail[-1][:2], pose[:2]) >= .01
                or abs(wrap(self.trail[-1][2] - pose[2])) >= .04):
            self.trail.append(tuple(pose))

    # 把深度图提取的箱顶点交给 BoxTrack 更新目标。
    def observe_tops(self, pose, points, edge):
        self.box.observe(pose, points, edge)

    # 先更新地图，再验证固定抓取位下方 60 mm 区域有深度一致的箱顶。
    def camera(self, pose, depth, k):
        self.pad_clear = False
        if not super().camera(pose, depth, k):
            return False
        # Project a 60 mm square on the nominal 200 mm top into the RGB-D image.
        # The fixed pickup pose reaches x=.445. The .466 servo reference is a
        # visible surface point and does not itself guarantee room for the cup.
        c, s = math.cos(.75), math.sin(.75)
        for x in (.415, .445, .475):
            d = c * (x - .245) + s * .33
            v = round(k[5] + k[4] * (.33 * c - (x - .245) * s) / d)
            for y in (-.03, 0., .03):
                u = round(k[2] - k[0] * y / d)
                if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]
                        and abs(float(depth[v, u]) - d) < .006):
                    return True
        self.pad_clear = True
        return True


# 继承公共 ROS 控制节点，通过 FaceController 做选面，使用视觉点执行局部精调。
class FineAlign(ReturnHome):
    # 创建 PickupMap、三维目标点订阅与连续帧/发布者身份状态。
    def __init__(self, name='realign_tool', target='tool'):
        super().__init__(name, PickupMap)
        self.target_label = TARGETS[target]
        self.point = None
        self.create_subscription(PointStamped, '/vision/target_point', self.receive, 1)
        self.previous = None
        self.hits = self.stable = 0
        self.last_point_time = None
        self.shared_gid = None

    # 执行父类停车；选面失败、超时和取消时保存真实障碍栅格、历史轨迹与位姿供离线回放。
    def stop(self, message):
        super().stop(message)
        # Save a failure or cancellation snapshot after the zero-velocity command.
        # Exact observed occupancy and the recorded trace allow offline replay.
        if (isinstance(self.controller, FaceController)
                and (self.controller.blocked or '超时' in message or '已取消' in message)
                and self.tracker.pose is not None and self.map.box.center is not None):
            directory = SCRIPTS.parents[2] / 'runs' / 'planning_failures'
            try:
                directory.mkdir(parents=True, exist_ok=True)
                path = directory / f'escape_{time.time_ns()}.npz'
                np.savez_compressed(
                    path, low=self.map.low, walls=self.map.walls, seen=self.map.seen,
                    trail=np.asarray(self.map.trail), pose=np.asarray(self.tracker.pose),
                    offset=self.pivot.offset, center=self.map.box.center,
                    box_yaw=self.map.box.yaw, reason=message,
                    target=self.target_label, retries=self.controller.retries,
                    search_count=self.controller.search_count,
                    face_failures=np.asarray(list(self.controller.failures.items()), dtype=int).reshape(-1, 2),
                    active_path=np.asarray(self.controller.active.path if self.controller.active else [],
                                           dtype=int).reshape(-1, 2))
                self.get_logger().info(f'已保存本次规划地图：{path}')
            except OSError as exc:
                self.get_logger().warning(f'规划失败地图保存失败：{exc}')

    # 等待 DDS 发现，并确认发布 /vision/detections 的是唯一专用 B1 节点。
    def connect_detector(self, required):
        """Only borrow the dedicated B1 publisher. Allow time for DDS discovery."""
        start = time.monotonic()
        if required:
            self.report('等待 B1 检测进程')
        while rclpy.ok():
            sources = self.get_publishers_info_by_topic('/vision/detections')
            if self.count_publishers('/vision/target_point') or len(sources) > 1:
                raise RuntimeError('已有其他视觉发布者，请先退出重复的识别和定位节点')
            # DDS can announce the writer before ROS associates it with a node.
            # Never start a second detector while that association is pending.
            if sources and (sources[0].node_name in ('', '_NODE_NAME_UNKNOWN_')
                            or sources[0].node_namespace in ('', '_NODE_NAMESPACE_UNKNOWN_')):
                required = True
                self.report('已发现检测话题，等待 ROS 确认发布节点')
            elif sources:
                source = sources[0]
                if source.node_name != 'b1_cargo_detector' or source.node_namespace != '/':
                    raise RuntimeError(f'检测话题由 {source.node_namespace.rstrip("/")}/{source.node_name} '
                                       '发布，请先退出非 B1 识别节点')
                self.shared_gid = bytes(source.endpoint_gid)
                self.report('YOLO 已连接')
                return True
            # The preview can be discovered before torch finishes loading.
            # Also handle an older terminal command without --shared-yolo.
            if not required and 'b1_camera_view' in self.get_node_names():
                required = True
                self.report('已发现 B1 相机窗口，等待 YOLO 加载')
            if time.monotonic() - start >= (25. if required else .75):
                if sources:
                    raise RuntimeError('检测话题的发布节点身份仍未确认，请检查检测进程和 ROS 通信')
                if required:
                    raise RuntimeError('未收到 B1 检测发布者信息，请检查 YOLO 启动日志')
                return False
            rclpy.spin_once(self, timeout_sec=.05)
        raise RuntimeError('等待检测进程时 ROS 已退出')

    # 检查已连接检测器的 GID 是否变化；失联或重复时终止。
    def check_shared_detector(self):
        if self.shared_gid is not None:
            sources = self.get_publishers_info_by_topic('/vision/detections')
            if len(sources) != 1 or bytes(sources[0].endpoint_gid) != self.shared_gid:
                raise RuntimeError('B1 检测进程已断开或发生变化，请检查 YOLO 启动日志')

    # 缓存最新底盘坐标系目标点。
    def receive(self, msg):
        self.point = msg

    # 手动及自动选面阶段沿用父类状态机，但以 FaceController 作为路径控制器。
    def tick(self, key):
        # Only the combined demo uses manual driving and autonomous approach.
        # Standalone fine alignment calls step() directly.
        return super().tick(key, approach=FaceController)

    # 校验视觉点时效、范围、身份与连续性；计算 x-0.466 和 y，输出 P 控制速度或零速，累计六帧。
    def correction(self, now):
        msg = self.point
        t = stamp(msg) if msg is not None else 0.
        valid = msg is not None and msg.header.frame_id == 'base_footprint' and 0 < t <= now + .05
        # Preserve only evidence collected at rest. A repeated point never
        # authorizes a new confirmation, and a stale one always brakes.
        if not valid or now - t > POINT_MAX_AGE:
            self.hits = 0
            if not (valid and self.previous and t == self.previous[0]
                    and now - t <= STOPPED_MAX_GAP and self.stationary and self.map.pad_clear):
                self.stable = 0
            self.report(f'停车等待近处{self.target_label}的最新定位')
            return 0., 0.
        x, y, z = msg.point.x, msg.point.y, msg.point.z
        if not (.36 < x < .85 and abs(y) < .23 and .10 < z < .24):
            self.hits = self.stable = 0
            self.report(f'{self.target_label}超出近距离微调范围，停车等待')
            return 0., 0.
        if isinstance(self.controller, FaceController):
            measured = transform(np.array([[x, y]]), self.tracker.pose)[0]
            if math.dist(measured, self.controller.center) > .32:
                raise RuntimeError('视觉目标偏离已跟踪箱位，停止以免误抓同类箱')
        # 检查时序以及相邻点的跳变；连续不同帧的证据才能算有效，避免误认另一个同类箱。
        if self.previous is not None:
            last, px, py = self.previous
            if t < last or math.hypot(x - px, y - py) > .10:
                raise RuntimeError('目标跳变或时间倒退')
            if t - last > POINT_MAX_AGE:
                self.hits = 0
            if max(t, now) - last > STOPPED_MAX_GAP:
                self.stable = 0
        fresh = self.previous is None or t > self.previous[0]
        if fresh:
            self.previous = t, x, y
            self.last_point_time = now
            self.hits += 1
        # 目标吸盘中心相对底盘的理想位置为 x=0.466 m、y=0。
        dx = x - .466
        if now - self.last_log > .5:
            self.get_logger().info(f'{self.target_label}前后误差 {dx*100:+.1f} cm，横向误差 {y*100:+.1f} cm')
            self.last_log = now
        # 前后、横向误差合格且车辆停止时，只计入不同时间戳的新观测。
        if abs(dx) < .015 and abs(y) < .012:
            if self.stationary and z > .15 and self.map.pad_clear:
                if fresh:
                    self.stable = min(6, self.stable + 1)
                    self.report(f'停车复核{self.target_label}，有效定位 {self.stable}/6')
            else:
                self.stable = 0
                self.report('等待底盘停稳并确认吸盘口下方的箱顶')
            return 0., 0.
        self.stable = 0
        # 开始微调前至少累计 3 次有效新定位；未确认时保持零速。
        if self.hits < 3:
            return 0., 0.
        # 横向误差优先用角速度修正；偏离过大时停止直行，避免斜着撞向箱子。
        w = 0. if abs(y) < .012 else max(-.25, min(.25, 1.5 * math.atan2(y, x)))
        v = 0. if abs(y) > .04 or abs(dx) < .015 else max(-.04, min(.06, .9 * dx))
        return v, w

    # 每次视觉控制周期执行互锁、时钟/节点/位姿限制，调用 correction，检查整段指令扫掠才发布。
    def step(self, check_only=False):
        now = self.get_clock().now().nanoseconds * 1e-9
        if now < self.last_tick:
            raise RuntimeError('仿真时钟回退')
        if now > self.last_tick:
            self.clock_update = time.monotonic()
        self.last_tick = now
        publishers = self.count_publishers(CMD)
        reason = interlock(now, self.times, self.sealed, self.arm_home, publishers)
        vision = [self.count_publishers(topic)
                  for topic in ('/vision/target_point', '/vision/detections')]
        if max(vision) > 1:
            raise RuntimeError('已有其他视觉节点，请勿重复启动')
        self.check_shared_detector()
        if publishers > 1:
            raise RuntimeError('请先退出 return_home 和其他底盘控制程序')
        if self.mode == '初始化':
            if reason or not self.stationary or not self.tracker.pose:
                self.report(reason or '等待底盘停稳')
                return
            self.mode = '微调'
            self.started = now
        if time.monotonic() - self.clock_update > .65:
            raise RuntimeError('仿真时钟停止')
        if reason and (reason not in SENSOR_GAPS or not isinstance(self.controller, FaceController)):
            raise RuntimeError(reason)
        if now - self.started > 45 or (self.last_point_time and now - self.last_point_time > 3):
            raise RuntimeError(f'对准超时或{self.target_label}丢失')
        if reason or self.pause_since is not None:
            self.publish()
            self.point = None
            self.hits = self.stable = 0
            if self.pause_since is None:
                self.pause_since = now
            if now - self.pause_since >= SENSOR_PAUSE:
                raise RuntimeError('传感器恢复或停车超时，已取消微调')
            if reason or not self.stationary:
                self.report('微调已暂停，' + (reason or '等待底盘停稳'))
            else:
                self.pause_since = None
                self.report('传感器已恢复，重新采集目标定位')
            return
        pose = self.tracker.pose
        reference = self.tracker.home
        if isinstance(self.controller, FaceController):
            reference = (*self.controller.goal_xy, self.controller.home_yaw)
        if math.dist(pose[:2], reference[:2]) > .42 or abs(wrap(pose[2] - reference[2])) > .85:
            raise RuntimeError('超过局部微调范围')
        if min(vision) == 0:
            self.hits = self.stable = 0
            self.publish()
            self.report('等待识别和定位节点')
            return
        v, w = self.correction(now)
        # 任何非零微调前都预测指令 0.5 s 内扫掠，避免控制器超时前的尾摆碰撞。
        if v or w:
            if check_only:
                raise RuntimeError('仍需调整位置，请去掉 --check-only 运行微调')
            offset = self.pivot.offset
            pivot = np.array(pose[:2]) + offset * forward(pose[2])
            if not self.map.swept_clear(command_sweep(pivot, offset, pose[2], v, w)):
                raise RuntimeError('车身、车轮或机械臂净空不足')
        self.publish(v, w)


# 启动所需的检测/定位/预览子进程，退出上下文时只停止自己创建的进程。
@contextmanager
def vision_workers(target, *, detector=True, locator=True, preview=False):
    if target not in TARGETS:
        raise ValueError('不支持的物资类别')
    children = []
    viewer = None
    try:
        if preview:
            cmd = [sys.executable, str(Path(__file__).with_name('camera_view.py')),
                   '--label', f'{TARGETS[target]} · {target}']
            viewer = subprocess.Popen(cmd)
            print('已启动车载相机预览。请在控制终端按键，关闭预览窗口不会停车。', flush=True)
        for script, enabled in (('locate_cargo.py', locator), ('detect_cargo.py', detector)):
            if not enabled:
                continue
            cmd = [sys.executable, str(SCRIPTS / script), '--ros-args', '-p', 'use_sim_time:=true']
            if script == 'locate_cargo.py':
                cmd.extend(['-p', f'target_class:={target}'])
            children.append(subprocess.Popen(cmd))
        yield children
    finally:
        # Closing the viewer must not stop detection or invalidate alignment.
        owned = children + ([viewer] if viewer is not None else [])
        for child in owned:
            child.terminate()
        for child in owned:
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()


# 循环 spin 和 step，支持取消、超时和进程失败；直到 6 帧合格即退出，finally 停车。
def align(node, children, *, check_only=False, check_cancel=None):
    end = time.monotonic() + 75
    next_tick = 0.
    try:
        while rclpy.ok() and node.stable < 6:
            rclpy.spin_once(node, timeout_sec=.01)
            if time.monotonic() >= next_tick:
                if check_cancel:
                    check_cancel()
                if time.monotonic() > end or any(p.poll() is not None for p in children):
                    raise RuntimeError('等待超时或视觉进程已退出')
                node.step(check_only=check_only)
                next_tick = time.monotonic() + .05
        if not rclpy.ok():
            raise RuntimeError('对准中断')
    finally:
        if rclpy.ok() and node.mode == '微调':
            node.publish()


# 独立微调程序入口，建立节点及所需视觉进程，结束前清理。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_target_argument(parser)
    parser.add_argument('--check-only', action='store_true', help='仅复核抓取位置，不移动底盘')
    args = parser.parse_args()
    success = False
    result = '微调未完成，勿抓取。'
    node = None
    rclpy.init(args=['realign_tool', '--ros-args', '-p', 'use_sim_time:=true'],
               signal_handler_options=SignalHandlerOptions.NO)
    try:
        node = FineAlign(target=args.target)
        action = '仅复核抓取位置，不移动底盘' if args.check_only else '将自动微调底盘'
        print(f'【终端 2】请保持{node.target_label}可见。{action}，Ctrl+C 取消。', flush=True)
        shared = node.connect_detector(args.shared_yolo)
        with vision_workers(args.target, detector=not shared,
                            preview=not shared and preview_enabled(args)) as children:
            align(node, children, check_only=args.check_only)
        if node.stable >= 6 and rclpy.ok():
            success = True
            result = f'{node.target_label}已对准，底盘已停稳，吸盘口下方检测到箱顶。连续 6 帧通过，可单独执行抓取。'
    except (RuntimeError, KeyboardInterrupt, ExternalShutdownException) as exc:
        result += str(exc) or '已取消或节点退出。'
    finally:
        # Report after locally owned workers have stopped.
        if node is not None:
            if rclpy.ok():
                node.get_logger().info(result)
            else:
                print(result, flush=True)
            node.destroy_node()
        else:
            print(result, flush=True)
        rclpy.try_shutdown()
    if success:
        next_step(2, '确认目标与车位未变，执行独立抓取。', 'python3 tools/pickup.py --demo b1')
    return 0 if success else 1


if __name__ == '__main__':
    raise SystemExit(main())
