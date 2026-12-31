# 【文件职责】V1~V4 数据集的批量采集工具，以指定种子、工位和采样姿态得到不同视角。
# 【调用时机】数据采集专用仿真启动后运行；collect_b1_v4.py 会调用此脚本。正式演示不调用。
# 【输入与输出】输入采样数量、种子、场地和仿真标注；输出 datasets 下各集合的原图与 YOLO 标签。
import argparse
import math
import random
import time
from pathlib import Path

import cv2
import yaml

from gz.msgs10.pose_pb2 import Pose
from gz.msgs10.boolean_pb2 import Boolean

from collect_dataset import Collector, convert, stamp, CLASSES


# 采集期间使用 Gazebo 服务移动实体到采样位姿；这是数据生成，不是自主导航。
def move_robot(node, x, y, yaw):
    pose = Pose()
    pose.name = "training_robot"
    pose.position.x = x
    pose.position.y = y
    pose.position.z = 0.004
    pose.orientation.z = math.sin(yaw / 2)
    pose.orientation.w = math.cos(yaw / 2)

    ok, response = node.request(
        "/world/training_room/set_pose",
        pose, Pose, Boolean, 3000
    )

    if not ok or not response.data:
        raise RuntimeError("Failed to reposition robot")


# 移动车辆后等待图像稳定，再取得配对图和标签。
def settled_capture(collector):
    with collector.lock:
        collector.images.clear()
        collector.boxes.clear()

    img, _, _ = collector.capture()
    target_time = stamp(img) + 0.4
    deadline = time.monotonic() + 15

    while time.monotonic() < deadline:
        img, boxes, dt = collector.capture()

        if stamp(img) >= target_time:
            return convert(img, boxes)

        time.sleep(0.05)

    raise RuntimeError("Simulation did not settle")


# 解析采集参数，读取场地，启动采集器并构造输出目录。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-per-class", type=int, default=60)
    parser.add_argument("--val-per-class", type=int, default=20)
    parser.add_argument("--output", default="datasets/cargo")
    parser.add_argument("--wide", action="store_true", help="使用独立随机种子，扩大拍摄角度和距离范围")
    parser.add_argument("--field-seed", type=int, default=7)
    parser.add_argument("--extra-instrument", type=int, default=0)
    args = parser.parse_args()

    output = Path(args.output).resolve()

    if (output / "images").exists():
        raise RuntimeError("Output already exists. Choose a new directory.")

    cfg = yaml.safe_load(
        Path("src/training_sim/config/field.yaml").read_text()
    )

    near = cfg["near_order"]
    far = list(near)
    random.Random(args.field_seed).shuffle(far)

    rng = random.Random(3174407 if args.wide else 2026)
    if args.field_seed != 7:
        rng.seed(41000 + args.field_seed)
    collector = Collector()
    try:
        capture_splits(args, output, cfg, near, far, rng, collector)
    finally:
        collector.node.unsubscribe("/training/camera/image")
        collector.node.unsubscribe("/training/annotations")


# 根据类别和空间约束采样相机位姿，分训练/验证等集合记录接受的样本。
def capture_splits(args, output, cfg, near, far, rng, collector):
    previews = []

    splits = [
        ("train", 0, near, args.train_per_class),
        ("val", 1, far, args.val_per_class),
    ]

    for split, row, order, count in splits:
        image_dir = output / "images" / split
        label_dir = output / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)

        for col, category in enumerate(order):
            tx = cfg["storage_rows"][row]
            ty = cfg["storage_columns"][col]
            target_id = CLASSES.index(category)

            quota = count + (args.extra_instrument if category == "instrument" and count else 0)
            saved = 0
            attempts = 0

            while saved < quota and attempts < quota * 8:
                attempts += 1

                distance = rng.uniform(0.445, 1.16 if args.wide else 0.90)
                angle = rng.uniform(-0.60, 0.60)

                if row == 1:
                    angle += math.pi

                x = tx - distance * math.cos(angle)
                y = ty - distance * math.sin(angle)

                if abs(y) > 1.65:
                    continue

                yaw = math.atan2(ty - y, tx - x)
                yaw += rng.uniform(-0.50, 0.50) if args.wide else rng.uniform(-0.18, 0.18)

                if saved >= count:
                    yaw = math.atan2(ty - y, tx - x) + rng.choice([-1, 1]) * rng.uniform(0.40, 0.61)

                move_robot(collector.node, x, y, yaw)
                raw, preview, labels = settled_capture(collector)

                if not any(
                    int(line.split()[0]) == target_id
                    for line in labels
                ):
                    continue

                if saved >= count:
                    boxes = [list(map(float, line.split())) for line in labels]
                    if not any(c == target_id and max(abs(u-.5)+w/2, abs(v-.5)+h/2) >= .498
                               for c, u, v, w, h in boxes):
                        continue
                name = f"{category}_{saved:04d}"

                cv2.imwrite(str(image_dir / f"{name}.jpg"), raw)
                (label_dir / f"{name}.txt").write_text(
                    "\n".join(labels) + "\n"
                )

                if saved < 2:
                    previews.append(cv2.resize(preview, (320, 180)))

                saved += 1
                print(f"{split}/{category}: {saved}/{quota}", flush=True)

            if saved != quota:
                raise RuntimeError(f"Insufficient samples: {split}/{category}")

    data = {
        "path": str(output),
        "train": "images/train",
        "val": "images/val",
        "names": dict(enumerate(CLASSES)),
    }

    (output / "data.yaml").write_text(
        yaml.safe_dump(data, allow_unicode=True)
    )

    if previews:
        while len(previews) % 4:
            previews.append(previews[-1] * 0)

        rows = [
            cv2.hconcat(previews[i:i+4])
            for i in range(0, len(previews), 4)
        ]

        cv2.imwrite(
            str(output / "contact_sheet.jpg"),
            cv2.vconcat(rows)
        )

    print(f"Dataset saved to {output}")


if __name__ == "__main__":
    main()
