# 【文件职责】V5 数据扩充脚本：三种独立 Gazebo 布局采集新训练图及盲测图。
# 【调用时机】训练 V5 前单独运行；不在实测控制中使用 Gazebo 真值。seed 37/83 用于增加训练，61 独立盲测。
# 【输入与输出】使用仿真箱体扰动、相机采样位姿、同步标注；保存 RGB、YOLO 标签及逐图清单/布局。
"""独立无界面 Gazebo 采集。真值只用于数据集生成，训练与盲测使用不同场景。"""
import argparse
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import uuid

import cv2
import yaml

from batch_collect import move_robot
from collect_dataset import CLASSES, Collector, convert, stamp
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.pose_pb2 import Pose
from training_sim.field import cargo_orders


ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / 'datasets/b1_v5_capture'
LAYOUTS = {37: ('train', 28, 24, 24), 83: ('train', 28, 24, 24), 61: ('blind', 16, 8, 16)}


# 按 seed 扰动物资箱平移与 yaw，使用 Gazebo 服务布置采集场景。
def arrange(collector, seed):
    cfg = yaml.safe_load((ROOT / 'src/training_sim/config/field.yaml').read_text())
    rng = random.Random(9000 + seed)
    boxes = []
    for row, order in enumerate(cargo_orders(cfg, seed)):
        for col, cls in enumerate(order):
            x = cfg['storage_rows'][row] + rng.uniform(-.085, .085)
            y = cfg['storage_columns'][col] + rng.uniform(-.085, .085)
            yaw = rng.uniform(-.65, .65)
            msg = Pose(name=f'cargo_{4*row+col}')
            msg.position.x, msg.position.y, msg.position.z = x, y, .102
            msg.orientation.z, msg.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
            ok, result = collector.node.request('/world/training_room/set_pose', msg, Pose, Boolean, 3000)
            if not ok or not result.data:
                raise RuntimeError(f'无法设置 {msg.name}')
            boxes.append(dict(row=row, cls=cls, x=x, y=y, yaw=yaw))
    return boxes


# 清空旧帧；等待移动后稳定且时间同步的原图和标注。
def settled_frame(collector):
    with collector.lock:
        collector.images.clear()
        collector.boxes.clear()
    first, _, _ = collector.capture()
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        image, boxes, dt = collector.capture()
        if stamp(image) - stamp(first) >= .4 and dt <= .035:
            return image, boxes, dt
        time.sleep(.025)
    raise RuntimeError('等待稳定的同步彩色图和标注超时')


# 按种子、箱体位置与采样类型计算相机视角（常规、贴边、空背景等）。
def robot_view(rng, box, kind, index, boxes):
    if kind == 'background':
        if index % 2:
            return rng.uniform(.30, .68), rng.uniform(-1.46, 1.46), math.pi + rng.uniform(-.60, .60)
        return rng.uniform(2.88, 3.12), rng.uniform(-1.46, 1.46), rng.uniform(-.55, .55)
    az = rng.uniform(-.88, .88) + (math.pi if box['row'] else 0.)
    dist = rng.uniform(.47, 1.36)
    x, y = box['x'] - dist * math.cos(az), box['y'] - dist * math.sin(az)
    if not (.29 < x < 3.20 and abs(y) < 1.66):
        return None
    if any(math.hypot(x-b['x'], y-b['y']) < .47 for b in boxes):
        return None
    offset = (rng.choice((-1, 1))*rng.uniform(.42, .83) if kind == 'edge'
              else rng.uniform(-.50, .50))
    return x, y, az + offset


# 尝试采集一张满足类别和贴边/空背景条件的样本，保存图像、标签以及元数据。
def save_sample(collector, dest, seed, boxes, cls, kind, i):
    stem = f'{seed}_{cls}_{kind}_{i:03}'
    meta = dest / 'samples' / (stem+'.json')
    if meta.is_file():
        return
    rng = random.Random(stem)
    targets = [b for b in boxes if b['cls'] == cls]
    target = targets[i % len(targets)] if targets else None
    for _ in range(220):
        pose = robot_view(rng, target, kind, i, boxes)
        if pose is None:
            continue
        move_robot(collector.node, *pose)
        image, annotations, dt = settled_frame(collector)
        bgr, _, labels = convert(image, annotations)
        if kind == 'background':
            if any(1 <= a.label <= 4 for a in annotations.annotated_box):
                continue
        else:
            matching = [list(map(float, line.split()[1:])) for line in labels
                        if int(line.split()[0]) == CLASSES.index(cls)]
            if not matching or (kind == 'edge' and not any(
                    max(abs(x-.5)+w/2, abs(y-.5)+h/2) >= .498 for x,y,w,h in matching)):
                continue
        if not cv2.imwrite(str(dest/'images'/f'{stem}.jpg'), bgr):
            raise OSError(f'图像写入失败 {stem}')
        (dest/'labels'/f'{stem}.txt').write_text(''.join(s+'\n' for s in labels))
        tmp = meta.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(seed=seed, kind=kind, target=cls, pose=pose,
                                       stamp=stamp(image), sync_seconds=dt, labels=len(labels))))
        tmp.replace(meta)
        return
    raise RuntimeError(f'尝试次数耗尽 {stem}')


# 在指定布局内组织各类采集配额并输出数据目录。
def capture(seed):
    dest = CAPTURES / str(seed)
    for folder in ('images', 'labels', 'samples'):
        (dest/folder).mkdir(parents=True, exist_ok=True)
    collector = Collector()
    try:
        collector.capture(timeout=75)
        move_robot(collector.node, .52, 0., math.pi)
        boxes = arrange(collector, seed)
        (dest/'layout.json').write_text(json.dumps(boxes, indent=2))
        _, regular, edge, negatives = LAYOUTS[seed]
        for cls in CLASSES:
            for kind, quota in [('regular', regular), ('edge', edge)]:
                for i in range(quota):
                    save_sample(collector, dest, seed, boxes, cls, kind, i)
                print(f'{seed} {cls} {kind} {quota} 张', flush=True)
        for i in range(negatives):
            save_sample(collector, dest, seed, boxes, 'empty', 'background', i)
        total = 4*(regular+edge)+negatives
        assert len(list((dest/'samples').glob('*.json'))) == total
        (dest/'complete').write_text(f'{total}\n')
        print(seed, '采集完成', total, flush=True)
    finally:
        collector.node.unsubscribe('/training/camera/image')
        collector.node.unsubscribe('/training/annotations')


# 隔离启动无界面 Gazebo 和采集进程，退出或异常后清理。
def launch(seed):
    if (CAPTURES/str(seed)/'complete').is_file():
        return
    env = dict(os.environ, GZ_PARTITION='b1_v5_'+uuid.uuid4().hex, ROS_DOMAIN_ID='86',
               ROS_LOCALHOST_ONLY='1')
    log_dir = ROOT / 'runs/b1_v5_collection'
    log_dir.mkdir(parents=True, exist_ok=True)
    env['ROS_LOG_DIR'] = str(log_dir/'ros')
    with (log_dir/f'layout_{seed}.log').open('a') as log:
        sim = subprocess.Popen(['ros2','launch','training_control','control.launch.py','gui:=false',
                                'sensors:=true','dataset:=true','spawn:=pickup',f'seed:={seed}'],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            result = subprocess.run([sys.executable, __file__, '--layout', str(seed)], env=env, cwd=ROOT)
            if result.returncode and not (CAPTURES/str(seed)/'complete').is_file():
                raise RuntimeError(f'采集进程退出 {result.returncode}，详见 {log.name}')
        finally:
            if sim.poll() is None:
                sim.send_signal(signal.SIGINT)
                try:
                    sim.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(sim.pid, signal.SIGTERM)
                    sim.wait(timeout=20)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layout', type=int, choices=LAYOUTS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.layout:
        capture(args.layout)
    else:
        for layout in LAYOUTS:
            launch(layout)
