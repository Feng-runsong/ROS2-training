# 【文件职责】B1 自动选面对准的导航策略层：跟踪箱顶、枚举可达面、验证路径、处理受阻脱困。
# 【调用时机】FineAlign.tick 调用 ReturnHome.tick 时将 FaceController 注入；每次自动接近周期调用 command。测试与回放也直接调本模块。
# 【输入与输出】输入 LocalMap/PickupMap、实测位姿和转心、箱顶中心/朝向与已行驶轨迹；输出安全的 (v,w) 或停车重规划，无直接 ROS 发布。
"""Estimate the selected box from measured top surfaces and choose an approach."""
from dataclasses import dataclass
from heapq import heappop, heappush
from time import monotonic
from math import atan2, dist, pi, radians

import cv2
import numpy as np

from local_navigation import (ReturnController, cells, command_sweep, forward,
                              transform, turn_sweep, wrap, xy)

# 吸盘在抓取姿态时的水平可达距离，用于从箱心计算候选车位（米）。
REACH = .445
FACES = ('入口侧', '右侧', '远侧', '左侧')
CHECKPOINT = .50
MAX_SECOND_LEG = .40
STRAIGHT_YAW_TOLERANCE = .08


# 从深度图箱顶点对初始选中的物资箱作持续几何跟踪。
class BoxTrack:
    """在雷达定位坐标系中持续跟踪初始选中的箱顶。"""

    # 初始化箱心、朝向和待确认观测。
    def __init__(self):
        self.center = None
        self.yaw = 0.
        self.pending = None
        self.count = 0

    # 依据实际箱顶点与边缘估计中心和朝向；过滤跳变并连续确认后更新。
    def observe(self, pose, points, edge=None):
        # The RGB-D camera may clip the near edge. Fit a 20 cm square using
        # the opposite, visible edges. Reject thin strips and merged objects.
        # 使用上次箱心作为关联参考，允许物资移动；首次从吸盘前方开始搜索。
        anchor = self.center
        if anchor is None:
            anchor = np.array(pose[:2]) + REACH * forward(pose[2])
        local = transform(points, pose) - anchor
        nearby = np.max(abs(local), axis=1) < .45
        local = local[nearby]
        if len(local) < 40:
            self.pending = None
            self.count = 0
            return
        pixels = np.rint(local * 100).astype(int) + 46
        image = np.zeros((93, 93), np.uint8)
        image[tuple(pixels.T)] = 1
        _, labels = cv2.connectedComponents(cv2.dilate(image, np.ones((3, 3), np.uint8)))
        ids = labels[tuple(pixels.T)]
        # A sliver at the far or side image boundary can look like a rotated
        # square. Retain the last centre until the far and side edges are visible.
        clipped = set(ids[edge[nearby]]) if edge is not None else set()
        fits = []
        for i in np.unique(ids):
            if i in clipped:
                continue
            top = local[ids == i].astype(np.float32)
            if len(top) < 40:
                continue
            _, sizes, degrees = cv2.minAreaRect(top)
            if not (.085 < min(sizes) and .165 < max(sizes) < .225):
                continue
            angle = (np.deg2rad(degrees) + pi / 4) % (pi / 2) - pi / 4
            axes = np.array([forward(angle), forward(angle + pi / 2)])
            projected = top @ axes.T
            lo, hi = projected.min(axis=0), projected.max(axis=0)
            mid = (lo + hi) / 2
            # When the image clips one edge, use the edge away from the camera.
            view = axes @ forward(pose[2])
            for j in range(2):
                if hi[j] - lo[j] < .18 and abs(view[j]) > .70:
                    mid[j] = hi[j] - .10 if view[j] > 0 else lo[j] + .10
            shift = mid @ axes
            if np.linalg.norm(shift) < (.18 if self.center is None else .30):
                fits.append((anchor + shift, angle))
        # 仅接受唯一的几何候选，连续三次稳定观测才更新箱心。
        if len(fits) != 1:
            self.pending = None
            self.count = 0
            return
        center, angle = fits[0]
        if self.pending is None or dist(center, self.pending) > .035:
            self.count = 0
        self.pending = center
        self.count += 1
        if self.count >= 3:
            self.center = center
            self.yaw = angle


# 计算候选路径预计行驶距离和转向代价，作为选面比较指标。
def route_cost(controller, pose, offset):
    """用预计行驶距离和转向角代价衡量候选路线，统一为米。"""
    start = np.array(pose[:2]) + offset * forward(pose[2])
    end = controller.goal_xy + offset * forward(controller.home_yaw)
    waypoints = [xy(cell) for cell in controller.path[:-1]]
    if controller.standoff:
        waypoints.append(end - controller.standoff * forward(controller.home_yaw))
    yaw = pose[2]
    cost = 0.
    for point in [*waypoints, end]:
        length = dist(point, start)
        if length > .015:
            dx, dy = point - start
            heading = atan2(dy, dx)
            turn = abs(wrap(heading - yaw))
            if controller.state == '短转向受阻，反向绕转' and cost == 0.:
                turn = 2 * pi - turn
            cost += length + .20 * turn
            yaw = heading
        start = point
    return cost + .20 * abs(wrap(controller.home_yaw - yaw))


# 沿历史轨迹反查当前朝向下连续、已观测的直行来路及起始索引。
def straight_segment(trail, pose):
    """沿当前朝向向后检查历史采样，得到连续、可验证的直行退路长度。"""
    axis = forward(pose[2])
    lateral = forward(pose[2] + pi / 2)
    length = last = 0.
    first = len(trail)
    for x, y, yaw in reversed(trail):
        delta = np.array(pose[:2]) - (x, y)
        along = float(delta @ axis)
        # A cancelled reverse leaves samples ahead of us. Check continuity
        # through those samples, but never count them as room to back up.
        if (abs(wrap(yaw - pose[2])) > STRAIGHT_YAW_TOLERANCE or abs(delta @ lateral) > .025
                or abs(along - last) > .045 or (length > .015 and along < length - .015)):
            break
        last = along
        length = max(length, along)
        first -= 1
    return length, first


# 只返回连续直线来路长度，供反向脱困判断。
def recent_straight_distance(trail, pose):
    return straight_segment(trail, pose)[0]


# 保存一个已验证历史转向及更早的直线路段、允许后退距离和制动状态。
@dataclass
class BacktrackTurn:
    yaw: float
    trail: tuple
    distance: float
    braking: bool = False


# 验证转向过程的真实转心与轨迹连续性，恢复上一段直行来路。
def previous_leg(trail, first, offset, departure_yaw=None):
    """验证上一次原地转向的转心连续性，并找到转向前的稳定直行轨迹。"""
    if first == 0 or first >= len(trail):
        return None
    corner = trail[first]
    # straight_segment may include a transition sample whose yaw is close
    # to the current heading. Measure the turn against the actual departure
    # direction, while retaining the recorded pivot for continuity checks.
    departure_yaw = corner[2] if departure_yaw is None else departure_yaw
    pivot = np.array(corner[:2]) + offset * forward(corner[2])
    last = corner
    best_leg = None
    best_length = 0.
    for i in range(first - 1, -1, -1):
        sample = trail[i]
        # Reject gaps and rolling turns. The observed axle must stay put.
        if (dist(last[:2], sample[:2]) > .035 or abs(wrap(sample[2] - last[2])) > .12
                or dist(pivot, np.array(sample[:2]) + offset * forward(sample[2])) > .025):
            break
        last = sample
        length, start = straight_segment(trail[:i + 1], sample)
        if length < .14:
            continue
        # Trim transition samples. Use the direction of the recorded
        # straight, not a sample taken in the middle of the turn.
        leg = trail[start:i + 1]
        yaw = leg[len(leg) // 2][2]
        if abs(wrap(yaw - departure_yaw)) < STRAIGHT_YAW_TOLERANCE:
            continue
        while leg and abs(wrap(leg[-1][2] - yaw)) > .02:
            leg = leg[:-1]
        if not leg:
            continue
        length = recent_straight_distance(leg, leg[-1])
        if length >= .14 and length > best_length:
            best_leg, best_length = leg, length
    # Prefer the longest stable line verified through the entire turn.
    return best_leg



# 自动选面和脱困状态机：只在地图与车身扫掠均可行时输出运动。
class FaceController:
    """锁定可达箱面，受阻或观测箱位变化时停车并重新选择。"""

    # 初始化当前候选面、失败次数、后退/转向/搜索及制动状态。
    def __init__(self, initial_yaw):
        self.home_yaw = initial_yaw
        self.goal_xy = np.zeros(2)
        self.state = ''
        self.blocked = False
        self.active = None
        self.failures = {}
        self.retries = 0
        self.retreat = None
        self.margin_retreat = False
        self.margin_recoveries = 0
        self.reverse_progress_key = None
        self.reverse_progress = 0.
        self.reverse_stalled = 0
        self.tried_retreat = False
        self.exit_step = None
        self.search = None
        self.exit_path = []
        self.search_count = 0
        self.allow_grid_after_escape = False
        self.grid_retreat_candidates = []
        self.bend = None
        self.straight_tail = None
        self.oblique = False
        self.needs_brake = False

    # 判断当前已接近候选抓取面，符合窗口时交下一阶段视觉微调。
    def near_face(self, pose, yaw):
        # Hand off to visual servoing instead of turning around for a few cm.
        delta = self.center - pose[:2]
        return (abs(wrap(pose[2] - yaw)) < .16
                and .415 < delta @ forward(pose[2]) < .55
                and abs(delta @ forward(pose[2] + pi / 2)) < .045)

    # 从实测箱朝向枚举四面及可选偏斜接近方向，过滤重复失败的面。
    def headings(self, pose, offset, *, oblique=False, ignore_failures=False):
        # A small oblique approach still reaches the centre of the flat top.
        # Aim directly from the axle when that avoids a detour in a tight aisle.
        pivot = np.array(pose[:2]) + offset * forward(pose[2])
        dx, dy = self.center - pivot
        bearing = atan2(dy, dx)
        for side in range(4):
            if not ignore_failures and self.failures.get(side, 0) >= 2:
                continue
            yaw = wrap(self.angle + side * pi / 2)
            if oblique:
                # Shift the final axle position along the face. This can
                # reduce the initial turn and keep the rear clear of a box.
                yield side, wrap(yaw + radians(12))
                yield side, wrap(yaw - radians(12))
                continue
            yield side, yaw
            if .04 < abs(wrap(bearing - yaw)) < .24:
                yield side, bearing

    # 以箱心和各候选朝向生成目标车位，检查安全与路径代价，选择成本最低可行面。
    def choose(self, world, pose, offset, *, direct_only=False, oblique=False, short=None):
        """从当前实测箱心和朝向生成候选车位，比较安全性及路径代价。"""
        self.center = world.box.center.copy()
        self.angle = world.box.yaw
        best = None
        obstacles = xy(np.argwhere((world.low > 0) | (world.walls > 0)))
        other = obstacles[np.linalg.norm(obstacles - self.center, axis=1) > .17]
        # 不是提前写死工位路线；目标车位由实时箱心和候选朝向计算。
        for side, yaw in self.headings(pose, offset, oblique=oblique):
            axis = forward(yaw)
            goal = self.center - REACH * axis
            if not world.swept_clear(np.array([[*goal, yaw]])):
                continue
            ctrl = ReturnController(yaw, goal)
            if self.near_face(pose, yaw):
                cost = dist(pose[:2], goal)
            else:
                # After backing out, require a checked turn-drive-turn
                # approach, not just a grid route with one safe command.
                ctrl.command(world, pose, offset, direct_only=direct_only, prefer_direct=True)
                if ctrl.path and not ctrl.blocked:
                    ctrl.command(world, pose, offset)
                if ctrl.blocked:
                    continue
                cost = route_cost(ctrl, pose, offset)
            if len(other):
                clearance = np.linalg.norm(other - goal, axis=1).min()
                cost += max(0., .55 - clearance)
            if best is None or cost < best[0]:
                if short is not None:
                    # A second feasible face may tolerate stopping early
                    # even when the cheapest approach cannot.
                    check = ReturnController(yaw, goal)
                    check.command(world, short, offset, direct_only=direct_only, prefer_direct=True)
                    if check.path and not check.blocked:
                        check.command(world, short, offset)
                    if check.blocked:
                        continue
                best = cost, side, ctrl
        # 所有候选都不能通过时不勉强移动，交给脱困或安全停车。
        if best is None:
            self.blocked = True
            self.state = '四面均无已观测的可行路线'
            return
        self.blocked = False
        _, self.side, self.active = best
        self.goal_xy, self.home_yaw = self.active.goal_xy, self.active.home_yaw
        face = FACES[self.side]
        method = '斜向入位' if oblique else '栅格绕行' if self.active.path else '直接入位'
        self.state = (f'选择箱子{face}（{method}），箱心 ({self.center[0]:+.2f}, {self.center[1]:+.2f}) m，'
                      f'目标车位 ({self.goal_xy[0]:+.2f}, {self.goal_xy[1]:+.2f}) m')

    # 仅在已验证直行来路内，搜索能退出前臂规划余量侵入的低速直退终点。
    def plan_front_margin_exit(self, world, pose):
        """沿最近的实测直行来路退出前臂规划余量，恢复正常净空。"""
        if self.margin_recoveries >= 2:
            return False
        available = recent_straight_distance(world.trail, pose)
        # 沿连续观测过的来路后退，并在终点额外保留 2 cm 的制动余量。
        limit = min(.60, available - .02)
        if (limit < .03 or
                not world.straight_retreat_clear(pose, pose, .002, release_front=True)):
            return False
        axis = forward(pose[2])
        for distance in np.arange(.03, limit + 1e-9, .01):
            end = np.array(pose[:2]) - distance * axis
            short = end + .01 * axis
            if not world.swept_clear(np.array([[*short, pose[2]], [*end, pose[2]]])):
                continue
            if not world.straight_retreat_clear(pose, pose, distance + .02, release_front=True):
                continue
            self.margin_recoveries += 1
            self.margin_retreat = True
            self.retreat = (tuple(pose), float(distance))
            self.goal_xy, self.home_yaw = end, pose[2]
            self.blocked = False
            self.state = f'机械臂前方规划余量不足，沿已验证来路低速退离 {distance*100:.0f} cm'
            return True
        return False

    # 当前无法安全入位时，先搜索连续来路退点；必要时分段退回或沿真实上一段转向。
    def plan_retreat(self, world, pose, offset):
        """从已走过的连续来路中搜索可直退、且退后有安全接近路线的停车点。"""
        self.tried_retreat = True
        trail = tuple(world.trail)
        available, first = straight_segment(trail, pose)
        grid = world.traversable()
        start = tuple(cells(pose[:2]))
        if not all(0 <= i < n for i, n in zip(start, grid.shape)):
            self.state = '车位超出局部地图，无法自动直退'
            return
        stops = self.retreat_stops(world, grid, pose, available)
        if self.try_stops(world, pose, offset, stops):
            self.state = f'连续直行来路 {available*100:.1f} cm，可直退候选 {len(stops)} 个。' + self.state
            return
        # A long approach between boxes can require more than 60 cm to
        # clear the rear swing. Keep each sweep short and stop between them.
        # 连续来路足够长时分两次倒车；每段末端停稳、重新检查，而非一次长距离盲退。
        if available >= CHECKPOINT + .14 and world.straight_retreat_clear(
                pose, pose, CHECKPOINT + .02):
            axis = forward(pose[2])
            middle = np.array(pose[:2]) - CHECKPOINT * axis
            # Save only the recorded forward samples beyond the checkpoint.
            # The live trail will roll over and include the reversing robot.
            tail = tuple(s for s in trail[first:] if (middle - s[:2]) @ axis >= 0.)
            checkpoint = (*middle, pose[2])
            if self.try_second_leg(world, grid, checkpoint, offset, tail, MAX_SECOND_LEG):
                second = self.retreat[1]
                self.straight_tail = (checkpoint, tail, second)
                self.retreat = (tuple(pose), CHECKPOINT)
                self.goal_xy, self.home_yaw = middle, pose[2]
                self.state = (f'已检查分段直退和入位路线，先退 {CHECKPOINT*100:.0f} cm，'
                              f'停稳复核后再退最多 {second*100:.0f} cm')
                return
        # 退回直行终点仍可能位于两箱之间，需要检查前一次真实转向及更早的来路。
        # A single straight may end inside the gap between two boxes.
        # Only follow the previous leg if the intervening turn was recorded.
        # Even a short, recorded outgoing straight can lead back to a
        # previous turn. The 14 cm minimum applies to a standalone retreat
        # candidate, not to this first segment of a verified two-leg route.
        # Reserve 2 cm at the corner; only use a turn-first manoeuvre
        # when less than 2.5 cm of straight room remains.
        turn_first = available <= .025
        earlier = previous_leg(trail, first, offset, pose[2])
        if earlier is None and turn_first:
            earlier = previous_leg(trail + (tuple(pose),), len(trail), offset, pose[2])
        if earlier and available <= .48:
            distance = 0. if turn_first else available - .02
            corner = np.array(pose[:2]) - distance * forward(pose[2])
            pivot = corner + offset * forward(pose[2])
            dx, dy = pivot - earlier[0][:2]
            yaw = atan2(dy, dx)
            turn = turn_sweep(pivot, offset, pose[2], yaw)
            if ((turn_first or world.straight_retreat_clear(pose, pose, available))
                    and world.swept_clear(turn)):
                after = tuple(turn[-1])
                # Allow 1 cm of pose variation between the preview and the
                # stopped turn, in addition to the normal braking reserve.
                remaining = min(.60 - distance + .02,
                                recent_straight_distance(earlier, after) - .01)
                extra = self.retreat_stops(world, grid, after, remaining)
                if (self.try_stops(world, after, offset, extra[::-1])
                        or self.try_stops(world, after, offset, extra[::-1], direct_only=False)):
                    second = self.retreat[1]
                    self.bend = BacktrackTurn(yaw, earlier, second)
                    if turn_first:
                        self.retreat = None
                        self.goal_xy, self.home_yaw = np.array(after[:2]), yaw
                        self.state = (f'已核对末次原地转向，先恢复来路朝向，'
                                      f'停稳复核后再退 {second*100:.0f} cm')
                        return
                    self.retreat = (tuple(pose), distance)
                    self.goal_xy, self.home_yaw = corner, pose[2]
                    self.state = (f'已检查两段来路，先直退 {distance*100:.1f} cm，'
                                  f'停稳转向后再退 {second*100:.0f} cm')
                    return
        # Check the grid handoff incrementally on later stationary ticks so
        # expensive A* calls cannot accumulate in one control callback.
        self.grid_retreat_candidates = [cm for cm, _ in stops]
        self.state = f'连续直行来路 {available*100:.1f} cm，未找到可安全倒车入位的位置'

    # 限定次数和长度的最佳优先搜索，在停车期间枚举转向及短距离前移的可行组合。
    def forward_paths(self, world, pose, offset):
        # 按实测转心生成可执行的短距离转向与前移组合，供多段脱困搜索。
        """Bounded best-first search over oriented axle poses, yielding between sweeps."""
        frontier = [(0., 0, 0., tuple(pose), ())]
        visited = set()
        serial = 0
        for _ in range(72):
            if not frontier:
                break
            _, _, cost, current, path = heappop(frontier)
            if path:
                preview = FaceController(current[2])
                short = np.array(current[:2]) - .025 * forward(current[2])
                # An escape can end at an entrance to the global grid route.
                # choose() first checks direct manoeuvres, then grid paths.
                preview.choose(world, current, offset, direct_only=False,
                               short=(*short, current[2]))
                if not preview.blocked:
                    yield path
                yield None
            if len(path) >= 4:
                continue
            pivot = np.array(current[:2]) + offset * forward(current[2])
            angles = range(-175, 181, 5) if not path else range(-165, 181, 15)
            for degrees in angles:
                yield None
                yaw = wrap(current[2] + radians(degrees))
                turn = turn_sweep(pivot, offset, current[2], yaw)
                if not world.swept_clear(turn):
                    continue
                axis = forward(yaw)
                for length in (.15, .20, .30, .45):
                    end = (*(turn[-1, :2] + length * axis), yaw)
                    if not world.swept_clear(np.linspace(turn[-1], end, int(length/.014)+2)):
                        break
                    key = (round(end[0]/.05), round(end[1]/.05), round(yaw / radians(5)) % 72)
                    if key in visited:
                        continue
                    visited.add(key)
                    serial += 1
                    travel = cost + length + .08 * abs(radians(degrees)) + .12
                    # Prefer progress toward the observed box, without fixing a face.
                    score = travel + 1.3 * abs(dist(end[:2], self.center) - REACH)
                    heappush(frontier, (score, serial, travel, end, path + (end,)))

    # 检查当前位置和最终候选车位是否可行，启动有上限的多段搜索。
    def start_search(self, world, pose, offset):
        if self.search_count >= 2:
            self.state = '多段绕行重试次数已达上限，已停车'
            return
        self.center = world.box.center.copy()
        self.angle = world.box.yaw
        if not world.swept_clear(np.array([pose])):
            self.state = '当前车身净空不足或位置未观测，无法安全转向或前移'
            return
        # A new staging pose may open a face that failed at the old pose.
        headings = (yaw for oblique in (False, True)
                    for _, yaw in self.headings(pose, offset, oblique=oblique, ignore_failures=True))
        if not any(world.swept_clear(np.array([[*(self.center - REACH * forward(yaw)), yaw]]))
                   for yaw in headings):
            self.state = '目标箱各候选车位均受阻、未观测或已重试，已停车'
            return
        self.search_count += 1
        self.blocked = False
        self.search = self.forward_paths(world, pose, offset)
        self.state = '停车搜索多段绕行路线'

    # 每个控制周期分批搜索，限制耗时，执行前用最新地图和位姿复核整个候选序列。
    def search_tick(self, world, pose, offset):
        # 分批展开车位与航向状态，搜索期间保持零速度，找到安全入位路线才执行。
        if self.grid_retreat_candidates:
            cm = self.grid_retreat_candidates.pop(0)
            distance = cm / 100
            available = recent_straight_distance(world.trail, pose)
            end = np.array(pose[:2]) - distance * forward(pose[2])
            cell = tuple(cells(end))
            grid = world.traversable()
            if (distance + .02 <= available + 1e-8
                    and all(0 <= i < n for i, n in zip(cell, grid.shape)) and grid[cell]
                    and world.straight_retreat_clear(pose, pose, distance + .02)
                    and self.try_stops(world, pose, offset, [(cm, end)], direct_only=False)):
                self.search = None
                self.grid_retreat_candidates.clear()
                self.state = f'连续直行来路 {available*100:.1f} cm，' + self.state
            else:
                self.state = '停车检查来路倒退与全局绕行衔接'
            return
        deadline = monotonic() + .04
        for path in self.search:
            if path:
                # Recheck the chain from the live pose before committing.
                here = pose
                for end in path:
                    step = ReturnController(end[2], end[:2])
                    step.command(world, here, offset, direct_only=True)
                    if step.blocked:
                        break
                    here = end
                else:
                    self.search = None
                    self.exit_path = list(path)
                    self.allow_grid_after_escape = True
                    self.next_stage()
                    return
            if monotonic() >= deadline:
                return
        self.search = None
        self.blocked = True
        self.state = '已检查可观测区域，搜索范围内未找到安全绕行和入位路线'

    # 从剩余前移脱困路径取下一个阶段，交 ReturnController。
    def next_stage(self):
        end = self.exit_path.pop(0)
        self.exit_step = ReturnController(end[2], end[:2])
        self.goal_xy, self.home_yaw = self.exit_step.goal_xy, end[2]
        self.state = f'已检查多段绕行和入位路线，还需前移 {1 + len(self.exit_path)} 段'

    # 第一段直退后，使用保存的前进轨迹检查第二段退路与可行接近。
    def try_second_leg(self, world, grid, pose, offset, tail, limit):
        available = min(limit + .02, recent_straight_distance(tail, pose))
        stops = self.retreat_stops(world, grid, pose, available)
        return (self.try_stops(world, pose, offset, stops)
                or self.try_stops(world, pose, offset, stops, direct_only=False))

    # 停车复核检查点，当前姿态与地图支持第二段才继续。
    def resume_straight(self, world, pose, offset):
        checkpoint, tail, limit = self.straight_tail
        self.straight_tail = None
        # No turn to correct drift in a narrow gap. Revalidate the trace,
        # reverse sweep and complete approach using the latest obstacle map.
        if (dist(pose[:2], checkpoint[:2]) > .01 or abs(wrap(pose[2] - checkpoint[2])) > .02
                or not self.try_second_leg(world, world.traversable(), pose, offset, tail, limit)):
            self.blocked = True
            self.state = '分段直退复核未通过，车位偏离或后续路线受阻，已停车'
        return 0., 0.

    # 在已观测直线上枚举 4 cm 间隔候选停车点，保留 2 cm 制动余量。
    @staticmethod
    def retreat_stops(world, grid, pose, available):
        # Keep 2 cm in reserve on this measured straight for braking.
        limit = min(60, int(round(available * 100, 8)) - 2)
        stops = []
        if limit < 12:
            return stops
        for cm in (*range(12, limit, 4), limit):
            distance = cm / 100
            end = np.array(pose[:2]) - distance * forward(pose[2])
            cell = tuple(cells(end))
            if not all(0 <= i < n for i, n in zip(cell, grid.shape)) or not grid[cell]:
                continue
            if not world.straight_retreat_clear(pose, pose, distance + .02):
                break
            stops.append((cm, end))
        return stops

    # 模拟各退点的选面路线并复核提前停下的姿态，找到可行退点才记录本次直退。
    def try_stops(self, world, pose, offset, stops, *, direct_only=True):
        for oblique, candidates in ((False, stops), (True, reversed(stops))):
            for cm, end in candidates:
                preview = FaceController(pose[2])
                short = end + .015 * forward(pose[2])
                preview.choose(world, (*end, pose[2]), offset, direct_only=direct_only,
                               oblique=oblique, short=(*short, pose[2]))
                if preview.blocked:
                    continue
                self.retreat = (tuple(pose), cm / 100)
                # The new starting pose was independently checked by preview.
                self.failures.clear()
                self.allow_grid_after_escape = not direct_only
                self.oblique = oblique
                self.goal_xy, self.home_yaw = end, pose[2]
                self.blocked = False
                mode = '栅格绕行与入位' if not direct_only else ('斜向入位' if oblique else '入位')
                self.state = f'已检查直退、转向和{mode}路线，准备沿来路直退 {cm} cm 后重新选面'
                return True
        return False

    # 恢复上一段真实来路朝向并停车复核，再允许直退；转向前检查扫掠。
    def turn_back(self, world, pose, offset):
        bend = self.bend
        error = wrap(bend.yaw - pose[2])
        if abs(error) > .01:
            bend.braking = False
            pivot = np.array(pose[:2]) + offset * forward(pose[2])
            w = float(np.clip(1.6 * error, -.25, .25))
            turn = turn_sweep(pivot, offset, pose[2], bend.yaw)
            command = command_sweep(pivot, offset, pose[2], 0., w)
            if not world.swept_clear(np.vstack((turn, command))):
                self.blocked = True
                self.state = '来路转向受阻，已停车'
                return 0., 0.
            self.state = '原地转向，恢复上一段来路的朝向'
            return 0., w
        if not bend.braking:
            bend.braking = True
            self.needs_brake = True
            self.state = '转向结束，停车复核上一段来路'
            return 0., 0.
        # Recheck against the saved forward trace, not the new reverse samples.
        available = recent_straight_distance(bend.trail, pose)
        if (available < bend.distance + .02
                or not world.straight_retreat_clear(pose, pose, bend.distance + .02)):
            self.blocked = True
            self.state = '上一段来路受阻或车身已偏离，已停车'
            return 0., 0.
        self.bend = None
        self.retreat = (tuple(pose), bend.distance)
        self.goal_xy = np.array(pose[:2]) - bend.distance * forward(pose[2])
        self.home_yaw = pose[2]
        self.state = '已复核，准备沿上一段来路直退'
        return 0., 0.

    # 基于实际位移更新剩余退距，有限速、制动余量、轨迹偏离及无进展检查。
    def reverse(self, world, pose):
        # 由雷达定位的实际位移计算剩余距离，防止车轮空转时一直发倒车指令。
        origin, distance = self.retreat
        progress = (np.array(origin[:2]) - pose[:2]) @ forward(origin[2])
        key = (origin, distance)
        if key != self.reverse_progress_key or progress >= self.reverse_progress + .005:
            self.reverse_progress_key = key
            self.reverse_progress = progress
            self.reverse_stalled = 0
        else:
            self.reverse_stalled += 1
            if self.reverse_stalled >= 60:
                self.blocked = True
                self.state = '低速直退未取得实际位移，已停车'
                return 0., 0.
        remaining = distance - progress
        if remaining <= .005:
            self.retreat = None
            self.needs_brake = True
            if self.margin_retreat:
                self.margin_retreat = False
                self.tried_retreat = False
                self.failures.clear()
                self.retries = 0
                self.state = '退出前方规划余量，停车复核净空并重新规划'
                return 0., 0.
            if self.straight_tail is not None:
                self.state = '第一段直退结束，停车复核后方和入位路线'
            else:
                self.state = '直退结束，停车重新选面' if not self.bend else '第一段直退结束，停车准备转向'
            return 0., 0.
        # Include the 0.5 s velocity timeout at 3 cm/s in the checked segment.
        if (progress < -.01 or not world.straight_retreat_clear(
                origin, pose, remaining + .02, release_front=self.margin_retreat)):
            self.blocked = True
            self.state = '直退路线受阻或车身偏离来路，已停车'
            return 0., 0.
        if self.margin_retreat:
            self.state = '沿已验证来路缓慢退出前方规划余量'
            return -min(.02, remaining), 0.
        self.state = '沿来路低速直退'
        return -min(.03, remaining), 0.

    # 接近/脱困每周期调用：依当前状态执行停车搜索、阶段性前移/直退/转向、重新选面或正常跟踪。
    def command(self, world, pose, offset):
        if self.blocked:
            return 0., 0.
        self.needs_brake = False
        # 无法确认初始箱顶就没有可靠接近目标，直接停车。
        if world.box.center is None:
            self.blocked = True
            self.state = '尚未确认初始箱顶，请让目标箱位于车前'
            return 0., 0.
        if self.search is not None or self.exit_step is not None or self.exit_path:
            # 箱心或朝向发生显著变化时，停车并依据新位置重新规划。
            moved = (dist(self.center, world.box.center) > .045
                     or abs(wrap(4 * (world.box.yaw - self.angle))) > .8)
            if moved:
                self.search = self.exit_step = None
                self.exit_path.clear()
                self.grid_retreat_candidates.clear()
                self.failures.clear()
                self.needs_brake = True
                self.state = '目标移动，停车重新选面'
                return 0., 0.
            if self.search is not None:
                self.search_tick(world, pose, offset)
                return 0., 0.
            if self.exit_step is None:
                self.next_stage()
            step = self.exit_step
            motion = step.command(world, pose, offset, direct_only=True)
            if not step.blocked and step.state != '到位':
                self.state = '前移脱困：' + step.state
                return motion
            self.exit_step = None
            self.needs_brake = True
            if step.blocked:
                self.exit_path.clear()
                self.state = '前移受阻，停车重新规划'
            else:
                if not self.exit_path:
                    self.failures.clear()
                    self.retries = 0
                self.state = '前移结束，停车复核下一段' if self.exit_path else '前移结束，停车重新选面'
            return 0., 0.
        # 优先完成已通过复核的脱困动作；再检查分段直退和历史转向状态。
        if self.retreat is not None:
            return self.reverse(world, pose)
        if self.straight_tail is not None:
            return self.resume_straight(world, pose, offset)
        if self.bend is not None:
            return self.turn_back(world, pose, offset)
        # 按当前状态选择撤离、直接入位、栅格绕行或多段搜索；每一步都重新检查地图。
        if self.active is None:
            if (not world.swept_clear(np.array([pose]))
                    and self.plan_front_margin_exit(world, pose)):
                return 0., 0.
            if self.retries > 5:
                self.blocked = True
                self.start_search(world, pose, offset)
                return 0., 0.
            self.choose(world, pose, offset, direct_only=self.tried_retreat and not self.allow_grid_after_escape,
                        oblique=self.oblique)
            if self.blocked:
                # Try other entry angles; after a validated grid handoff,
                # retain the option to use the global route.
                self.choose(world, pose, offset, direct_only=not self.allow_grid_after_escape,
                            oblique=not self.oblique)
            if self.blocked and not self.tried_retreat:
                self.plan_retreat(world, pose, offset)
            if self.blocked:
                self.start_search(world, pose, offset)
            return 0., 0.
        # 箱位显著变化时旧目标和路线失效，需要停车后重新计算。
        moved = (dist(self.center, world.box.center) > .045
                 or abs(wrap(4 * (world.box.yaw - self.angle))) > .8)
        goal_clear = world.swept_clear(np.array([[*self.goal_xy, self.home_yaw]]))
        if not moved and goal_clear:
            if self.near_face(pose, self.home_yaw):
                self.state = '到位'
                return 0., 0.
            motion = self.active.command(world, pose, offset, direct_only=self.tried_retreat and not self.allow_grid_after_escape)
            if not self.active.blocked:
                self.state = self.active.state.replace('返程', '接近')
                return motion
        self.retries += 1
        if moved:
            self.failures.clear()
            self.retries = 0
            self.state = '箱子位置有变化，停车重新选面'
        else:
            # Stop and let fresh scans settle before giving up a usable face.
            # Never drive toward an occupied or unobserved final footprint.
            count = self.failures.get(self.side, 0) + 1
            self.failures[self.side] = count
            reason = (self.active.state.replace('原车位', '目标车位') if goal_clear
                      else '目标车位净空不足或未观测')
            action = '停稳后重新规划，可重试同一面' if count == 1 else '停车尝试其他面'
            self.state = f'{FACES[self.side]}路线受阻（{reason}），{action}'
        self.active = None
        self.blocked = self.retries > 5 and self.search_count >= 2
        self.needs_brake = not self.blocked
        if self.blocked:
            self.state = '选面和脱困重试次数已达上限，已停车'
        return 0., 0.
