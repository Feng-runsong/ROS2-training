# 【文件职责】B1 训练数据基础采集工具，从 Gazebo 原始 RGB 和标注相机获取配对样本，转换为 YOLO 标签。
# 【调用时机】开启 sensors:=true dataset:=true 的仿真后运行；batch_collect 和 collect_b1_v5 导入 Collector/convert。
# 【输入与输出】订阅 Gazebo Transport 原图及 2D 真值框，输出 BGR 原图、标注预览和归一化 txt 标签；真值仅用于采集，不进入控制。
import time
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from gz.transport13 import Node
from gz.msgs10.image_pb2 import Image
from gz.msgs10.annotated_axis_aligned_2d_box_v_pb2 import (
    AnnotatedAxisAligned2DBox_V
)

CLASSES = ["food", "tool", "instrument", "medicine"]


# 将 Gazebo 消息时间戳换算为秒。
def stamp(msg):
    t = msg.header.stamp
    return t.sec + t.nsec * 1e-9


# 订阅原图和真值框，使用线程锁维护两条消息缓存。
class Collector:
    # 创建 Gazebo Transport Node、图片与标注缓存并订阅。
    def __init__(self):
        self.node = Node()
        self.images = deque(maxlen=30)
        self.boxes = deque(maxlen=30)
        self.lock = threading.Lock()

        self.node.subscribe(
            Image, "/training/camera/image", self.on_image
        )
        self.node.subscribe(
            AnnotatedAxisAligned2DBox_V,
            "/training/annotations", self.on_boxes
        )

    # 接收 RGB 图像并追加到线程安全缓存。
    def on_image(self, msg):
        with self.lock:
            self.images.append(msg)

    # 接收标注框并保存时间戳。
    def on_boxes(self, msg):
        with self.lock:
            self.boxes.append(msg)

    # 等待原始图像与标注的同/近时间消息配对，超时则报错。
    def capture(self, timeout=15):
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            with self.lock:
                if self.images and self.boxes:
                    for img in reversed(self.images):
                        box = min(
                            self.boxes,
                            key=lambda b: abs(stamp(b) - stamp(img))
                        )
                        dt = abs(stamp(box) - stamp(img))
                        if dt <= 0.035:
                            return img, box, dt

            time.sleep(0.05)

        raise RuntimeError("Timed out waiting for synchronized data")


# 转换图像格式和原始框，生成 YOLO 的类别、归一化中心宽高及标注预览。
def convert(img, annotations):
    w, h = img.width, img.height
    rows = np.frombuffer(img.data, dtype=np.uint8)
    rows = rows.reshape(h, img.step)
    rgb = rows[:, :w * 3].reshape(h, w, 3)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    preview = bgr.copy()
    labels = []

    for item in annotations.annotated_box:
        class_id = int(item.label) - 1

        if not 0 <= class_id < len(CLASSES):
            continue

        a = item.box.min_corner
        b = item.box.max_corner

        x1 = max(0, min(w, int(a.x)))
        y1 = max(0, min(h, int(a.y)))
        x2 = max(0, min(w, int(b.x) + 1))
        y2 = max(0, min(h, int(b.y) + 1))

        bw, bh = x2 - x1, y2 - y1

        if bw < 8 or bh < 8:
            continue

        cx = (x1 + x2) / (2 * w)
        cy = (y1 + y2) / (2 * h)

        labels.append(
            f"{class_id} {cx:.6f} {cy:.6f} "
            f"{bw / w:.6f} {bh / h:.6f}"
        )

        cv2.rectangle(preview, (x1, y1), (x2, y2),
                      (0, 255, 0), 2)

        cv2.putText(preview, CLASSES[class_id],
                    (x1, max(20, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    return bgr, preview, labels


if __name__ == "__main__":
    collector = Collector()
    img, boxes, dt = collector.capture()
    raw, preview, labels = convert(img, boxes)

    output = Path("datasets/preview")
    output.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output / "rgb.jpg"), raw)
    cv2.imwrite(str(output / "preview.jpg"), preview)
    (output / "label.txt").write_text("\n".join(labels) + "\n")

    print(f"Synchronization error: {dt:.4f} s")
    print(f"Detected objects: {len(labels)}")
    print("\n".join(labels))
    print("Saved to datasets/preview")
