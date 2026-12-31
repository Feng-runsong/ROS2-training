# 【文件职责】导航算法库：雷达墙面定位、局部占据图、A*、带方向车体扫掠与路径跟踪。
# 【调用时机】ReturnHome 和 B1 的 FaceController 在每次导航控制周期调用；离线测试也直接导入本文件，不是独立 ROS 节点。
# 【输入与输出】输入局部实测点云/深度、车位 (x,y,yaw) 与目标；输出栅格、可行路径或 (v,w) 指令。单位 m、rad。
"""Local navigation for the training room. All distances are in metres."""

from collections import deque
from heapq import heappop, heappush
from math import atan2, dist, cos, hypot, pi, sin, sqrt

import cv2
import numpy as np


# 把角度归一到 [-pi,pi]，处理跨越正负 180 度的误差。
def wrap(a):
    return atan2(sin(a), cos(a))


# 二维旋转和平移，把机器人系点变换到起始车位的局部系。
def transform(points, pose):
    """二维刚体变换：将机器人坐标系里的点转换到起始车位坐标系。"""
    x, y, yaw = pose
    c, s = cos(yaw), sin(yaw)
    return points @ np.array([[c, s], [-s, c]]) + (x, y)


# 点云转底盘坐标，过滤非有限点、车体和抬起的机械臂回波。
def lidar_points(raw):
    """Cloud in lidar_link -> base_footprint, excluding the robot itself."""
    p = raw.reshape(-1, 3)
    p = p[np.isfinite(p).all(axis=1)]
    p = p[np.linalg.norm(p, axis=1) >= .17] + (-.06, 0, .40)
    x, y, z = p.T
    body = (abs(x) < .285) & (abs(y) < .185)
    arm = (x > .18) & (x < .51) & (abs(y) < .065) & (z > .26)
    return p[~(body | arm)]


# 取近水平环形点云，用相邻墙点方向估算房间主轴；数据不足或不一致返回 None。
def wall_axes(p):
    """Estimate room orientation modulo 90 degrees using neighbouring wall hits."""
    x, y, z = p.T
    pitch = np.arctan2(z - .40, np.hypot(x + .06, y))
    ring = p[abs(pitch - .03) < .015, :2]
    if len(ring) < 35:
        return None
    ring = ring[np.argsort(np.arctan2(ring[:, 1], ring[:, 0] + .06))]
    dx, dy = (ring[2:] - ring[:-2]).T
    length = np.hypot(dx, dy)
    valid = (length > .012) & (length < .45)
    if valid.sum() < 24:
        return None
    # 四次方把相差 90 度的墙方向映射到同一方向，先求均值再除以 4 恢复主轴。
    axes = ((dx[valid] + 1j * dy[valid]) / length[valid]) ** 4
    mean = axes.mean()
    if abs(mean) < .6:
        return None
    # Perpendicular walls vote for the same orientation. Reject corner pairs.
    return -float(np.angle(axes[(axes * mean.conjugate()).real > 0].sum())) / 4


# 利用墙面进行相对定位，而非直接使用 Gazebo 真值或仅依赖轮式里程计。
class WallTracker:
    """初始停稳车位作为原点，利用雷达墙面观测修正车轮滑移造成的位姿误差。"""

    # 初始尚无原位和墙线，等待第一次有效点云。
    def __init__(self):
        self.pose = self.home = None
        self.lines = []

    # 首次有效扫描建立原点和参考墙面；以后匹配墙线更新位移及航向，拒绝异常跳变。
    def update(self, cloud):
        walls = cloud[(cloud[:, 2] > .265) & (cloud[:, 2] < .625)]
        yaw = wall_axes(walls)
        if yaw is None:
            return None
        # 第一次扫描建立参考墙线；后续定位都在该局部坐标系中计算，不依赖场地世界坐标。
        if self.pose is None:
            aligned = transform(walls[:, :2], (0, 0, yaw))
            lines = []
            for axis in aligned.T:
                centers, votes = np.unique(np.rint(axis / .04), return_counts=True)
                peaks = []
                for i in votes.argsort()[::-1]:
                    if votes[i] < 20:
                        break
                    center = centers[i] * .04
                    if all(abs(center - p) > .25 for p in peaks):
                        peaks.append(np.median(axis[abs(axis - center) < .035]))
                    if len(peaks) == 2:
                        break
                if not peaks:
                    return None
                lines.append(np.array(peaks))
            self.lines = lines
            self.home = self.pose = (0., 0., yaw)
            return self.pose

        px, py, last = self.pose
        delta = (yaw - last + pi / 4) % (pi / 2) - pi / 4
        if abs(delta) > .23:
            return None
        yaw = wrap(last + delta)
        aligned = transform(walls[:, :2], (px, py, yaw))
        position = []
        for current, axis, lines in zip((px, py), aligned.T, self.lines):
            offsets = lines[:, None] - axis
            matches = offsets[abs(offsets) < .14]
            if len(matches) < 20:
                return None
            shift = np.median(matches)
            if abs(shift) > .09 or (abs(matches - shift) < .035).sum() < 18:
                return None
            position.append(float(current + shift))
        self.pose = (*position, yaw)
        return self.pose


# 栅格分辨率为 2 cm，原点在索引 (200,200)，因此地图为 401×401。
RES = .02
ORIGIN = 200
N = 2 * ORIGIN + 1
GOAL = (ORIGIN, ORIGIN)

# platform.xacro：轮轴距车心 0.185 m，轮半径 0.07 m，半轮距 0.15 m，半轮宽 0.02 m。
WHEEL_EXTENT_X = .185 + .07
WHEEL_EXTENT_Y = .15 + .02
SWEEP_MARGIN = .035


# 局部米制坐标 -> 栅格整数下标。
def cells(xy):
    return np.rint(np.asarray(xy) / RES).astype(int) + ORIGIN


# 栅格下标 -> 局部米制坐标。
def xy(index):
    return (np.array(index) - ORIGIN) * RES


# 判断二维栅格索引是否越界。
def inside(indices):
    return ((indices >= 0) & (indices < N)).all(axis=1)


# 由 yaw 得到单位前方向向量。
def forward(yaw):
    return np.array([cos(yaw), sin(yaw)])


# 真实转心估计器：根据原地转向时墙面定位的位移变化修正轴偏移。
class TurnCentre:
    """Estimate the longitudinal pivot from pure turns, using wall-relative displacement."""

    # 初值取前轮轴距车心 0.185 m，短历史中位数用于更新。
    def __init__(self):
        self.anchor = None
        self.samples = deque(maxlen=7)
        # Start with the front axle (platform.xacro), then refine from scans.
        self.offset = .185

    # 仅纯转向时积累样本，以位移与朝向单位向量变化估计转心；拒绝残差过大的样本。
    def observe(self, pose, turning):
        if not turning:
            self.anchor = None
            return
        if self.anchor is None:
            self.anchor = pose
            return
        if abs(wrap(pose[2] - self.anchor[2])) < .24:
            return
        # For a fixed pivot, centre_1 - centre_0 = offset * (axis_0 - axis_1).
        delta = np.subtract(pose[:2], self.anchor[:2])
        change = forward(self.anchor[2]) - forward(pose[2])
        offset = (change @ delta) / (change @ change)
        self.anchor = pose
        if -.04 <= offset <= .225 and np.linalg.norm(delta - offset * change) < .012:
            self.samples.append(float(np.clip(offset, 0., .20)))
            self.offset = float(np.median(self.samples))


# 在转心周围采样最短旋转路径，供车体安全检测。
def turn_sweep(pivot, offset, start, end):
    """Sample the shortest rotation around the measured pivot."""
    return arc_sweep(pivot, offset, start, wrap(end - start))


# 给定带符号角度的旋转轨迹采样，可表示较长的反方向转弯。
def arc_sweep(pivot, offset, start, delta):
    """Keep the signed arc, even across +/- pi. Sample every ~1.7 degrees."""
    yaw = np.linspace(start, start + delta, int(abs(delta) / .03) + 2)
    return np.column_stack((pivot[0] - offset * np.cos(yaw),
                            pivot[1] - offset * np.sin(yaw), yaw))


# 预测当前线/角速度在 0.5 s 指令超时内经过的车位，包含弯道和车尾摆动。
def command_sweep(pivot, offset, yaw, v, w):
    # Check the actual command, including the curved tail swing during
    # steering corrections and the controller's 0.5 s command timeout.
    t = np.linspace(0., .5, 11)
    a = yaw + t * w
    # Arc chord length, also valid for straight driving (w == 0).
    travel = v * t * np.sinc(t * w / (2 * pi))
    mid = yaw + .5 * t * w
    return np.column_stack((pivot[0] + travel * np.cos(mid) - offset * np.cos(a),
                             pivot[1] + travel * np.sin(mid) - offset * np.sin(a), a))


# 局部占据图；区分低障碍、高障碍和已观测区域。
class LocalMap:
    """First array index is local X. Only clear low obstacles with a low sightline."""

    # 创建低障碍、高障碍、已观测三张同尺寸二维栅格。
    def __init__(self):
        self.low = np.zeros((N, N), np.uint8)
        self.walls = np.zeros_like(self.low)
        self.seen = np.zeros_like(self.low)

    # 融合障碍/空闲点；空闲需多次观测才逐步清除之前的低障碍。
    def observe(self, pose, hits, free):
        # 低障碍采用多次空闲观测逐渐清除，避免遮挡导致物资从地图中突然消失。
        for points, occupied in ((free, False), (hits, True)):
            idx = cells(transform(points, pose))
            key = tuple(idx[inside(idx)].T)
            self.seen[key] = 1
            if occupied:
                self.low[key] = 4
            else:
                self.low[key] -= self.low[key] > 0

    # 用雷达更新墙体、高低障碍和可确认空闲的低位射线。
    def lidar(self, pose, cloud):
        high = cloud[cloud[:, 2] > .265, :2]
        idx = cells(transform(high, pose))
        self.walls[tuple(idx[inside(idx)].T)] = 1
        # Only rays crossing the height of a box can disprove its presence.
        down = cloud[cloud[:, 2] < .18]
        origin = np.array([-.06, 0])
        rays = down[:, :2] - origin
        t = np.linspace(.22, .36, 25) / (.4 - down[:, 2, None])
        visible = t < 1 - .04 / np.maximum(.1, np.linalg.norm(rays, axis=1)[:, None])
        free = (origin + rays[:, None, :] * t[:, :, None])[visible]
        low = cloud[(cloud[:, 2] > .035) & (cloud[:, 2] <= .265), :2]
        self.observe(pose, low, free)
        # The centre of the robot has actually traversed this area.
        cv2.circle(self.seen, tuple(cells(pose[:2])[::-1]), 10, 1, -1)

    # 按相机内参、安装姿态反投影采样深度图，提取箱顶、障碍和空闲点。
    def camera(self, pose, depth, k):
        """Axial depth in metres, camera mount from sensors.xacro."""
        d = depth[::5, ::5]
        v, u = np.indices(d.shape)
        valid = np.isfinite(d) & (d >= .2) & (d < 5.)
        if valid.sum() < 50:
            return False
        d = d[valid]
        down = (5 * v[valid] - k[5]) * d / k[4]
        right = (5 * u[valid] - k[2]) * d / k[0]
        x = .245 + cos(.75) * d - sin(.75) * down
        z = .53 - sin(.75) * d - cos(.75) * down
        points = np.column_stack((x, -right))
        tops = (z > .193) & (z < .211)
        columns = u[valid][tops]
        edge = (v[valid][tops] == 0) | (columns == 0) | (columns == u.shape[1] - 1)
        self.observe_tops(pose, points[tops], edge)
        hits = points[(z > .035) & (z <= .265)]
        # Intersect each unoccluded ray with a horizontal slice through the boxes.
        clear = z < .11
        origin = np.array([.245, 0])
        free = origin + (points[clear] - origin) * (.38 / (.53 - z[clear, None]))
        self.observe(pose, hits, free)
        return True

    # 供子类覆盖的箱顶观测接口；普通返程地图不需要跟踪物资。
    def observe_tops(self, pose, points, edge):
        """Optional box tracking in the pickup map."""

    # 验证已走过的直退线段是否保持朝向、没有侧移且整条扫掠安全。
    def straight_retreat_clear(self, origin, pose, distance, *, release_front=False):
        """Check a slow reverse along an already travelled line, without turning."""
        if (not 0. < distance <= .65 or abs(wrap(pose[2] - origin[2])) > .02
                or abs((np.array(pose[:2]) - origin[:2]) @ forward(origin[2] + pi / 2)) > .01):
            return False
        end = np.array(pose[:2]) - distance * forward(pose[2])
        if dist(origin[:2], end) > .65:
            return False
        poses = np.linspace(pose, (*end, pose[2]), int(distance / .01) + 2)
        # When withdrawing from an existing front-arm margin intrusion,
        # keep the full body and wheel clearance (including for low obstacles).
        if release_front:
            return self._swept_clear(poses, None, release_front=True)
        return self._swept_clear(poses, origin)

    # 公开扫掠检查入口；正常行驶不启用直退特殊规则。
    def swept_clear(self, poses):
        return self._swept_clear(poses, None)

    # 对每个预测车位检查已观测区和转向后的底盘、轮组、机械臂几何；任一碰撞返回 False。
    def _swept_clear(self, poses, retreat_origin, *, release_front=False):
        """Check the oriented base, wheels and raised arm along a manoeuvre."""
        # 35 mm 用于补偿栅格取整和扫掠采样间隔；车体、车轮、机械臂分开检查。
        if release_front:
            # 当机械臂前方规划余量重叠时，只允许纯直退使已有重叠逐渐分离。
            # This narrow exception is for translation away from the front
            # obstacle. Explicitly reject any forward motion or rotation.
            axis = forward(poses[0, 2])
            shift = poses[:, :2] - poses[0, :2]
            if (np.any(abs(poses[:, 2] - poses[0, 2]) > 1e-6)
                    or np.any(abs(shift @ forward(poses[0, 2] + pi / 2)) > 1e-6)
                    or np.any(np.diff(shift @ axis) > 1e-8)):
                return False
        indices = cells(poses[:, :2])
        if not inside(indices).all():
            return False
        if not self.known()[tuple(indices.T)].all():
            return False
        # Restrict point checks to the swept bounding box.
        lo = np.maximum(indices.min(axis=0) - 29, 0)
        hi = indices.max(axis=0) + 30
        # 低障碍检查车体和车轮，高障碍还检查举起的机械臂；每种几何使用独立净空。
        for layer, tall in ((self.low, False), (self.walls, True)):
            sub = layer[lo[0]:hi[0], lo[1]:hi[1]]
            points = xy(np.argwhere(sub) + lo)
            if not len(points):
                continue
            px, py = points.T
            wheel_limit = WHEEL_EXTENT_Y + SWEEP_MARGIN
            if retreat_origin is not None and not tall:
                # A parallel straight sweep has no lateral sampling gap. Keep
                # 20 mm beyond the 170 mm wheel edge only for low obstacles
                # already alongside. New space behind retains the full margin.
                rel = points - retreat_origin[:2]
                alongside = abs(rel @ forward(retreat_origin[2])) <= .290
                wheel_limit = np.where(alongside, .190, .205)
            # A withdrawal can start inside the inflated arm-only envelope.
            # Only points already in that envelope at the measured starting
            # pose may overlap it, and only during a straight reverse.
            if release_front and tall:
                start = poses[0]
                relative = points - start[:2]
                initial_along = relative @ forward(start[2])
                initial_side = abs(relative @ forward(start[2] + pi / 2))
                existing_front = ((initial_along > .310) & (initial_along <= .535)
                                  & (initial_side <= .10))
            for x, y, yaw in poses:
                dx, dy = px - x, py - y
                c, s = cos(yaw), sin(yaw)
                along, side = dx * c + dy * s, abs(dy * c - dx * s)
                body = (abs(along) <= .310) & (side <= .155)
                if body.any():
                    return False
                wheels = (abs(along) <= WHEEL_EXTENT_X + SWEEP_MARGIN) & (side <= wheel_limit)
                if wheels.any():
                    # 轮组投影外沿的安全距离按欧氏距离计算。侧面和端面仍留 35 mm，
                    # 角部到轮组的距离只计算一次，避免斜贴墙时被外接矩形的尖角卡住。
                    dx_wheel = np.maximum(abs(along[wheels]) - WHEEL_EXTENT_X, 0.)
                    dy_wheel = np.maximum(side[wheels] - WHEEL_EXTENT_Y, 0.)
                    if np.any(np.hypot(dx_wheel, dy_wheel) <= SWEEP_MARGIN):
                        return False
                if tall:
                    arm = (along > .275) & (along <= .535) & (side <= .10)
                    if release_front:
                        # The caller generates poses with identical yaw and
                        # strictly increasing longitudinal separation. Never
                        # allow a new point to enter the arm's envelope.
                        arm &= ~existing_front
                    if arm.any():
                        return False
        return True

    # 输出当前车心与最近障碍的距离（诊断文字，不代替扫掠检查）。
    def clearance(self, pose):
        # 计算指定障碍层最靠近车心的点，仅用于诊断。
        def nearest(layer):
            points = xy(np.argwhere(layer))
            if not len(points):
                return '无记录'
            return f'{np.linalg.norm(points - pose[:2], axis=1).min() * 100:.1f} cm'
        return f'车心至低障碍 {nearest(self.low)}，至高障碍 {nearest(self.walls)}'

    # 膨胀已观测掩码，填补相邻传感器射线的小空隙。
    def known(self):
        # Bridge gaps between adjacent sensor rays.
        return cv2.dilate(self.seen, np.ones((7, 7), np.uint8))

    # 根据高低障碍距离变换及已观测区域，生成 A* 的保守可通行栅格。
    def traversable(self):
        # OpenCV 距离变换得到每个空格至障碍格的距离，再乘栅格分辨率换为米。
        def distance(layer):
            return cv2.distanceTransform((layer == 0).astype(np.uint8), cv2.DIST_L2, 5) * RES
        # Raised arm projects beyond the front bumper at wall height.
        known = self.known()
        ok = (known > 0) & (distance(self.low) >= .335) & (distance(self.walls) >= .54)
        ok[[0, -1], :] = ok[:, [0, -1]] = False
        return ok


# 检查直线路径覆盖的所有格子，包括对角交叉的两个邻格，防止切角。
def clear_line(grid, a, b):
    """Supercover check, including both cells at diagonal crossings."""
    delta = np.subtract(b, a)
    samples = a + np.linspace(0, 1, max(abs(delta)) * 2 + 1)[:, None] * delta
    x, y = np.floor(samples).astype(int).T
    u, v = np.ceil(samples).astype(int).T
    return (grid[x, y] & grid[x, v] & grid[u, y] & grid[u, v]).all()


# A* 以八邻域、实际路径代价 g 与欧氏启发 h 搜索；成功后检查直线、简化折线路径。
def plan(grid, start, goal=GOAL):
    """八邻域 A* 搜索，再以碰撞检测为条件缩短折线路径。"""
    if not grid[goal] or not grid[start]:
        return []
    if clear_line(grid, start, goal):
        return [goal]
    # 4-connectivity is equivalent to 8-connectivity with no corner cutting.
    # Prefer another 6 cm of clearance, tapering near the two endpoints.
    padded = cv2.erode(grid.astype(np.uint8), np.ones((7, 7), np.uint8))
    for endpoint in (start, goal):
        cv2.circle(padded, endpoint[::-1], 6, 1, -1)
    for candidate in (padded.astype(bool) & grid, grid):
        _, regions = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=4)
        if regions[start] == regions[goal]:
            grid = candidate
            break
    else:
        return []
    # 优先队列记录 f = g + h，g 为已走的代价，h 为到目标的欧氏距离估计。
    # 堆中按 f=g+h 最小优先取点；parent 用来在抵达目标后回溯。
    queue = [(0., 0., start)]
    cost = {start: 0.}
    parent = {}
    while queue:
        _, g, current = heappop(queue)
        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(parent[path[-1]])
            # 回溯父节点后尽可能合并连续路段，减少实际小车在拐点处的转向次数。
            result = []
            current = start
            while current != goal:
                for i, candidate in enumerate(path):
                    if clear_line(grid, current, candidate):
                        result.append(candidate)
                        current = candidate
                        path = path[:i]
                        break
                else:
                    return []
            return result
        if g > cost[current]:
            continue
        x, y = current
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (-1, 1), (1, -1), (-1, -1)):
            nxt = x + dx, y + dy
            if not (grid[nxt] and grid[x + dx, y] and grid[x, y + dy]):
                continue
            step = g + (sqrt(2) if dx and dy else 1.)
            if step >= cost.get(nxt, float('inf')):
                continue
            cost[nxt] = step
            parent[nxt] = current
            h = hypot(goal[0] - nxt[0], goal[1] - nxt[1])
            heappush(queue, (step + h, step, nxt))
    return []


# 在实际位姿下生成返程/入位线速度、角速度；本类返回指令，交调用方发布。
class ReturnController:
    """执行路径跟踪，发布每次运动指令前复核剩余路线及转向扫掠。"""

    # 记录目标车位和朝向、路径、重规划状态及进展计数。
    def __init__(self, home_yaw, goal_xy=(0., 0.)):
        self.goal_xy = np.array(goal_xy)
        self.goal_cell = tuple(cells(goal_xy))
        self.home_yaw = home_yaw
        self.path = []
        self.state = ''
        self.replans = 0
        self.route_failure_pose = None
        self.progress_pose = None
        self.no_progress_ticks = 0
        self.approaching = False
        self.parking = False
        self.blocked = False
        self.standoff = 0.

    # 将控制器标记为受阻并返回零速度。
    def stop(self, reason):
        self.blocked = True
        self.state = reason
        return 0., 0.

    # 清空失效路径并允许停车重规划；同位姿重复失败则终止。
    def invalidate_route(self, pose, reason):
        """Permit one replan at a pose; return an actual failure if it repeats."""
        self.path = []
        if (self.route_failure_pose is not None
                and dist(pose[:2], self.route_failure_pose[:2]) < .025
                and abs(wrap(pose[2] - self.route_failure_pose[2])) < .08):
            return self.stop(reason + '，当前位置重新规划仍受阻')
        self.route_failure_pose = tuple(pose)
        self.state = reason + '，停车'
        return 0., 0.

    # 枚举转向-直行-转向和后方站位，逐段检查扫掠，给出安全最终入位指令。
    def park(self, world, pose, pivot, offset, goal):
        """Check turn-drive-turn paths, including a straight final approach."""
        x, y, yaw = pose
        home_error = wrap(self.home_yaw - yaw)
        # Aim inside the acceptance band so measurement jitter after braking
        # doesn't immediately start another approach.
        tolerance = .016 if self.state == '直行入位' else .025
        if dist((x, y), self.goal_xy) <= tolerance and abs(home_error) <= .035:
            self.state = '到位'
            return 0., 0.
        axis = forward(self.home_yaw)
        # Reserve the centre displacement still possible at the yaw tolerance.
        limit = .025 if self.parking else .017
        self.parking = dist(pivot, goal) <= limit - offset * .035
        if self.parking:
            w = float(np.clip(1.5 * home_error, -.28, .28))
            turn = turn_sweep(pivot, offset, yaw, self.home_yaw)
            command = command_sweep(pivot, offset, yaw, 0., w)
            if not world.swept_clear(np.vstack((turn, command))):
                return self.stop('恢复朝向时车身或机械臂会扫到障碍或未知区域')
            self.state = '恢复朝向'
            return 0., w

        # If the box in front leaves too little room for the last turn, finish
        # that turn behind home. Keep the chosen approach while it stays clear.
        for back in dict.fromkeys((self.standoff, 0., .06, .10, .18, .26)):
            target = goal - back * axis
            remaining = dist(target, pivot)
            # A side approach can pass just beyond the staging plane as the
            # pivot estimate changes. Allow one map cell of longitudinal drift,
            # plus one more for an already checked approach. Recheck the sweep.
            allowance = 2 * RES if back == self.standoff else RES
            if back and (remaining < .014 or (target - pivot) @ axis < -allowance):
                continue
            dx, dy = target - pivot
            heading = atan2(dy, dx)
            last = turn_sweep(target, offset, heading, self.home_yaw)
            start = (*(pivot - offset * forward(heading)), heading)
            straight = np.linspace(start, last[0], int(remaining / .015) + 2)
            entry = np.linspace(last[-1], (*self.goal_xy, last[-1, 2]), int(back / .015) + 2)
            error = wrap(heading - yaw)
            turning = abs(error) > (.12 if self.state == '直行入位' else .055)
            v = 0. if turning else min(.07, .8 * remaining)
            if not world.swept_clear(np.vstack((straight, last, entry))):
                continue
            # A short turn can swing the rear axle into a box. For a large
            # heading change also check the opposite arc, including the arm.
            for long_way in (False, True):
                if long_way and abs(error) < pi / 2:
                    break
                delta = error
                if long_way:
                    delta += -2 * pi if error > 0 else 2 * pi
                w = float(np.clip(1.6 * delta, -.32, .32))
                first = arc_sweep(pivot, offset, yaw, delta)
                command = command_sweep(pivot, offset, yaw, v, w)
                if not world.swept_clear(np.vstack((command, first))):
                    continue
                self.standoff = back
                self.path = []
                self.state = '转向入位' if turning else '直行入位'
                if long_way:
                    self.state = '短转向受阻，反向绕转'
                return v, w
        return None

    # 每次导航调用的入口；跟踪实测进展，长时间不动则停车并交外层重规划。
    def command(self, world, pose, offset=0., *, direct_only=False, prefer_direct=False):
        motion = self._command(world, pose, offset, direct_only=direct_only, prefer_direct=prefer_direct)
        if self.blocked or self.state == '到位':
            return motion
        # Check measured progress, not just whether a nonzero command was
        # emitted. A controller must eventually yield to the outer planner.
        if (self.progress_pose is None or dist(pose[:2], self.progress_pose[:2]) >= .015
                or abs(wrap(pose[2] - self.progress_pose[2])) >= .035):
            self.progress_pose = tuple(pose)
            self.no_progress_ticks = 0
        else:
            self.no_progress_ticks += 1
            if self.no_progress_ticks >= 50:
                return self.stop('连续控制未取得位置或朝向进展，已停车重新选择路线')
        return motion

    # 优先检查直接入位；必要时采用 A*，在输出速度前检查真实转向和指令扫掠。
    def _command(self, world, pose, offset, *, direct_only=False, prefer_direct=False):
        self.blocked = False
        x, y, yaw = pose
        pivot = np.array([x, y]) + offset * forward(yaw)
        goal = self.goal_xy + offset * forward(self.home_yaw)
        # On a direct final leg, check a large turn before starting it.
        # During the turn the centre may swing out of the A* inflation margin
        # even though the oriented footprint has clearance throughout.
        bearing = atan2(goal[1] - pivot[1], goal[0] - pivot[0])
        large_turn = (not self.path or self.path == [self.goal_cell]) and abs(wrap(bearing - yaw)) >= pi / 2
        # A pickup pose beside a box can fit at the required heading even
        # when the direction-independent A* inflation rejects that cell.
        # Once chosen, the entire manoeuvre is checked again on every tick.
        if (direct_only or prefer_direct or self.approaching or large_turn
                or min(dist((x, y), self.goal_xy), dist(pivot, goal)) < .65):
            if not world.swept_clear(np.array([[*self.goal_xy, self.home_yaw]])):
                return self.stop('原车位被占用或净空不足')
            motion = self.park(world, pose, pivot, offset, goal)
            self.approaching = motion is not None
            if motion is not None:
                return motion
            if direct_only:
                return self.stop('无法安全完成转向和入位')
        grid = world.traversable()
        v, w = self.follow(grid, pose, pivot)
        # A* follows the axle, but the chassis centre swings out while
        # turning. Check the initial spin even on a multi-waypoint route.
        if not v and w and self.path:
            dx, dy = xy(self.path[0]) - pivot
            turn = turn_sweep(pivot, offset, yaw, atan2(dy, dx))
            if not world.swept_clear(turn):
                return self.stop('返程转向净空不足或区域未观测')
            if len(self.path) > 1 and not grid[tuple(cells(turn[:, :2]).T)].all():
                return self.stop('转向时车心将离开可通行区域')
        if (v or w) and not world.swept_clear(command_sweep(pivot, offset, yaw, v, w)):
            return self.stop('转向或行驶净空不足')
        return v, w

    # 生成/复核 A* 路径，跟踪下一拐点并输出限速比例控制。
    def follow(self, grid, pose, pivot):
        x, y, yaw = pose
        start = tuple(cells((x, y)))
        if not all(0 <= i < N for i in self.goal_cell) or not grid[self.goal_cell]:
            return self.stop('原车位被占用或净空不足')
        if not all(0 <= i < N for i in start) or not grid[start]:
            return self.stop('车身周围净空不足，无法安全转向')

        # 检查车心直达拐点，或经真实转心两段可达，防止转向时穿过障碍拐角。
        def reachable(point):
            # The axle can round a bend before the centre has line of sight
            # to the next waypoint. Check both legs, never cut the corner.
            if clear_line(grid, start, point):
                return True
            axle = tuple(cells(pivot))
            return (all(0 <= i < N for i in axle) and clear_line(grid, start, axle)
                    and clear_line(grid, axle, point))

        # 每周期复核已规划的剩余线段，障碍改变不能继续盲走。
        if self.path and (not reachable(self.path[0]) or not all(
                clear_line(grid, a, b) for a, b in zip(self.path, self.path[1:]))):
            return self.invalidate_route(pose, '路线受阻')
        planning = not self.path
        if planning:
            self.path = plan(grid, start, self.goal_cell)
            self.replans += 1
            if not self.path:
                return self.stop('未找到可通行路线')
        # Validate a new route's first transition before accepting it. A
        # centre-based A* waypoint can already lie under the offset pivot.
        while len(self.path) > 1 and dist(pivot, xy(self.path[0])) < .032:
            if not reachable(self.path[1]):
                if planning:
                    self.path = []
                    return self.stop('拐点受阻，无法从当前转心安全接入新路线')
                return self.invalidate_route(pose, '拐点受阻')
            self.path.pop(0)
        if planning:
            self.state = '规划返程' if self.replans == 1 else '障碍变化，重新规划'
            return 0., 0.
        if len(self.path) == 1 and dist((x, y), self.goal_xy) < .65:
            return self.stop('入位转向净空不足或区域未观测')
        dx, dy = xy(self.path[0]) - pivot
        error = wrap(atan2(dy, dx) - yaw)
        self.state = '沿路线返程'
        w = max(-.40, min(.40, 1.6 * error))
        remaining = hypot(dx, dy)
        v = min(.10, .85 * remaining) if abs(error) < .10 else 0.
        # Round short bends on a 23 cm radius to limit rear swing. The
        # command sweep above still has to fit before either wheel moves.
        if self.path[0] != self.goal_cell and abs(error) < .95 and remaining < .35:
            v = max(v, .23 * abs(w))
        return v, w
