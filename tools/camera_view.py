"""Read-only B1 preview. Show the detector's own frames, never redraw old boxes on new RGB."""
import argparse
from collections import deque
import os
from pathlib import Path
import signal
import sys
import time

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel, QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget
import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src/training_vision/scripts'))
from vision_runner import LatestStream


def camera_image(msg):
    formats = {'rgb8': QImage.Format_RGB888, 'bgr8': QImage.Format_BGR888}
    if (msg.encoding not in formats or not msg.width or not msg.height
            or msg.step < 3 * msg.width or len(msg.data) < msg.step * msg.height):
        raise ValueError(f'图像格式或长度异常 ({msg.encoding})')
    # Respect row padding. The ROS message can be released after this callback.
    return QImage(msg.data.tobytes(), msg.width, msg.height, msg.step, formats[msg.encoding]).copy()


class Preview(QWidget):
    def __init__(self, target):
        super().__init__()
        self.setWindowTitle('B1  ·  车载相机')
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setWindowFlags(self.windowFlags() | Qt.WindowDoesNotAcceptFocus | Qt.WindowStaysOnTopHint)
        self.setStyleSheet('background: #111924; color: #eff5ff; font-size: 14px;')
        self.status = QLabel()
        title = QLabel(f'<b>YOLO11</b>　目标　{target}')
        bar = QHBoxLayout()
        bar.setContentsMargins(14, 8, 14, 8)
        bar.addWidget(title)
        bar.addStretch()
        bar.addWidget(self.status)
        self.screen = QLabel()
        self.screen.setAlignment(Qt.AlignCenter)
        self.screen.setStyleSheet('background: #070c12; color: #c8d6e4;')
        self.screen.setMinimumSize(320, 180)
        self.screen.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(bar)
        layout.addWidget(self.screen, 1)
        self.resize(640, 402)
        area = QApplication.primaryScreen().availableGeometry()
        self.move(max(area.left(), area.right() - self.width() - 20), area.top() + 55)
        self.frames = {}
        self.times = deque(maxlen=20)
        self.last = None
        self.refresh()

    def receive(self, msg, annotated):
        now = time.monotonic()
        stamp = msg.header.stamp
        self.frames[annotated] = (now, stamp.sec + stamp.nanosec * 1e-9, msg)
        if annotated:
            self.times.append(now)

    def refresh(self):
        now = time.monotonic()
        raw, yolo = self.frames.get(False), self.frames.get(True)
        # Reject a stale detection even if delayed inference just published it.
        annotated = (yolo is not None and now - yolo[0] < 1.
                     and (not raw or raw[1] - yolo[1] < .6))
        frame = yolo if annotated else raw
        if not frame or now - frame[0] >= 1.:
            self.status.setText('画面中断' if self.frames else '等待相机')
            self.screen.setText('未收到新画面，请检查仿真和相机')
            self.times.clear()
            self.last = None
            return
        key = (annotated, frame[0], self.screen.size())
        if key == self.last:
            return
        self.last = key
        try:
            pixmap = QPixmap.fromImage(camera_image(frame[2]))
        except ValueError as exc:
            self.status.setText('无法显示')
            self.screen.setText(str(exc))
            return
        self.screen.setPixmap(pixmap.scaled(self.screen.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        if annotated:
            elapsed = self.times[-1] - self.times[0]
            rate = f'  ·  {(len(self.times)-1)/elapsed:.1f} FPS' if elapsed > 0 else ''
            self.status.setText(f'<font color="#62e5bc">实时识别{rate}</font>')
        else:
            self.status.setText('<font color="#ffcb78">原始画面 · 等待 YOLO</font>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label', default='全部物资')
    args = parser.parse_args()
    # The detector's OpenCV wheel can export Qt paths incompatible with PyQt.
    for key in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):
        if '/cv2/' in os.environ.get(key, ''):
            os.environ.pop(key)
    app = QApplication(['B1'])
    view = Preview(args.label)
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = Node('b1_camera_view')
    try:
        LatestStream(node, Image, '/training/camera/image', lambda m: view.receive(m, False))
        LatestStream(node, Image, '/vision/image', lambda m: view.receive(m, True))

        def update():
            # Bound callbacks per tick so resizing and closing remain responsive.
            for _ in range(3):
                rclpy.spin_once(node, timeout_sec=0.)
            view.refresh()

        timer = QTimer()
        timer.timeout.connect(update)
        timer.start(30)
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: app.quit())
        view.show()
        app.exec()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
