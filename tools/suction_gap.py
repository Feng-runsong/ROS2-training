# 【文件职责】只读 Gazebo 验收诊断，测算实际吸盘口到物资箱顶的几何间隙。
# 【调用时机】A4/B1 抓取或抬升后由 arm_pose/pickup 调用，亦可独立检查。
# 【输入与输出】读取仿真里实体真实 Pose，计算箱体局部坐标和毫米间隙；仅显示，不用于算法控制。
"""Read-only A4 diagnostic for training_room. Never feed truth into control."""
import argparse
import math
import queue
import time

from gz.math7 import Pose3d, Quaterniond, Vector3d
from gz.msgs10.pose_v_pb2 import Pose_V
from gz.transport13 import Node

TOPIC = '/world/training_room/pose/info'
# Same geometry as SuctionSystem::can_seal in training_sim.
HALF_BOX = 0.100
PAD_RADIUS = 0.029


# 解析 Gazebo 位姿消息并检查有限数与合法旋转。
def pose(msg):
    p, q = msg.position, msg.orientation
    if not all(map(math.isfinite, (p.x, p.y, p.z, q.w, q.x, q.y, q.z))):
        raise ValueError('无效位姿')
    if abs(q.w*q.w + q.x*q.x + q.y*q.y + q.z*q.z - 1) > 1e-4:
        raise ValueError('无效四元数')
    return Pose3d(Vector3d(p.x, p.y, p.z), Quaterniond(q.w, q.x, q.y, q.z))


# 寻找指定或符合条件的物资箱及吸盘实体，将吸盘转换到箱体局部系。
def resolve_gap(frame, cargo):
    # SceneBroadcaster gives model poses in world and link poses in model.
    # A cargo has one body link at the model origin.
    required = ('training_robot', 'suction_tip')
    parts = {}
    for msg in frame.pose:
        name = msg.name.split('::')[-1]
        is_box = name.startswith('cargo_') and name[6:].isdigit()
        if name in required or (is_box if cargo == 'auto' else name == cargo):
            if name in parts:
                raise ValueError(f'有多个同名实体 {name}')
            parts[name] = pose(msg)
    missing = [name for name in required if name not in parts]
    if cargo != 'auto' and cargo not in parts:
        missing.append(cargo)
    if missing:
        raise ValueError('缺少位姿 ' + ', '.join(missing))
    tip = parts['training_robot'] * parts['suction_tip']
    if cargo != 'auto':
        return cargo, gap_above(parts[cargo].inverse() * tip)

    matches = []
    for name, box in parts.items():
        if name.startswith('cargo_'):
            try:
                matches.append((name, gap_above(box.inverse() * tip)))
            except ValueError:
                continue  # Other boxes are normally outside the pad footprint.
    if not matches:
        raise ValueError('没有找到吸盘口正对的箱顶')
    if len(matches) > 1:
        raise ValueError('多个箱顶与吸盘口对齐，请用 --cargo 指定物资编号')
    return matches[0]


# 核对吸盘法向、是否落在箱顶内及相对箱顶间隙。
def gap_above(local):
    p = local.pos()
    gap = p.z() - HALF_BOX
    inside = max(abs(p.x()), abs(p.y())) <= HALF_BOX - PAD_RADIUS
    down = local.rot().rotate_vector(Vector3d(1, 0, 0)).z() < -0.98
    if not inside:
        raise ValueError('吸盘口超出箱顶有效区域，请检查物资编号或对准位置')
    if not down:
        raise ValueError('吸盘口未正对箱顶')
    return gap


# 从诊断结果提取数值间隙。
def measure(frame, cargo):
    return resolve_gap(frame, cargo)[1]


# 格式化箱号、仿真时间与间隙是否在允许范围。
def display(frame, cargo):
    cargo, gap = resolve_gap(frame, cargo)
    status = '范围内' if 0.001 <= gap <= 0.013 else '范围外'
    stamp = frame.header.stamp
    t = stamp.sec + stamp.nsec * 1e-9
    return (f'{t:.3f} s  {cargo}  吸盘口至箱顶间隙 {gap*1000:.2f} mm'
            f'  |  1–13 mm {status}')


# 订阅 Gazebo 真值位姿流，限时测量并输出结果。
def main():
    parser = argparse.ArgumentParser(description='显示吸盘口相对箱顶的法向间隙，仅用于仿真调试')
    parser.add_argument('--cargo', default='cargo_1', help='指定箱体编号，auto 自动查找吸盘口正对的箱顶')
    parser.add_argument('--once', action='store_true', help='仅打印一次')
    args = parser.parse_args()
    frames = queue.Queue(maxsize=1)

    # Gazebo 位姿消息回调，将最新实体位姿交给验收诊断。
    def receive(msg):
        try:
            frames.put_nowait(msg)
        except queue.Full:
            pass

    node = Node()
    node.subscribe(Pose_V, TOPIC, receive)
    if not args.once:
        print(f'等待 {TOPIC}，按 Ctrl+C 退出。密封状态请单独查看 /suction/sealed。', flush=True)
    try:
        while True:
            frame = frames.get(timeout=6)
            try:
                print(display(frame, args.cargo), flush=True)
            except ValueError as exc:
                print(f'暂无法测量：{exc}', flush=True)
                if args.once:
                    return 1
            if args.once:
                return 0
            time.sleep(0.5)
    except queue.Empty:
        print('未收到位姿，请确认仿真运行，并用 gz topic -l 检查话题。')
        return 1
    except KeyboardInterrupt:
        return 0
    finally:
        node.unsubscribe(TOPIC)


if __name__ == '__main__':
    raise SystemExit(main())
