#!/usr/bin/env python3
# 【文件职责】YOLO 物资检测 ROS 节点（CargoDetector），识别 food、tool、instrument、medicine 四类物资。
# 【调用时机】由 B1 启动或 vision.launch.py 启动；每收到新的 RGB 图像，ROS 回调 image_callback。
# 【输入与输出】订阅 /training/camera/image；发布 /vision/detections（二维框、类别、置信度）和 /vision/image（已标框预览）。默认 V5n，640 输入，conf=0.35。

from pathlib import Path

import torch
from vision_runner import LatestStream, run_vision_node
from rclpy.node import Node
from ament_index_python.packages import get_package_share_directory

from sensor_msgs.msg import Image
from vision_msgs.msg import (
    Detection2DArray,
    Detection2D,
    ObjectHypothesisWithPose,
)
from cv_bridge import CvBridge
from ultralytics import YOLO


# 依据用户参数和 CUDA 可用性选择推理设备；指定不可用的 GPU 时明确报错。
def select_device(requested):
    """自动优先使用 CUDA，纯 CPU 环境也可运行四类物资检测。"""
    if requested == 'auto':
        return '0' if torch.cuda.is_available() else 'cpu'
    if requested == '0' and not torch.cuda.is_available():
        raise RuntimeError('CUDA 0 unavailable. Use device:=auto or device:=cpu.')
    return requested


# 继承 rclpy Node，持有 YOLO 模型和图像订阅/发布接口。
class CargoDetector(Node):

    # 节点创建时执行一次；加载权重、检查四类标签、创建 CvBridge、订阅与发布者。
    def __init__(self):
        super().__init__('cargo_detector')

        model_path = Path(
            get_package_share_directory('training_vision')
        ) / 'models' / 'b1_v5n.pt'

        self.declare_parameter('model', str(model_path))
        self.declare_parameter('confidence', 0.35)
        requested = self.declare_parameter('device', 'auto').value
        self.device = select_device(requested)

        self.imgsz = self.declare_parameter('imgsz', 640).value
        self.half = self.declare_parameter('half', False).value
        if self.half and self.device == 'cpu':
            raise RuntimeError('FP16 requires CUDA. Remove --half.')
        # 允许参数传入候选权重；检查权重存在且类别集合正确，防止误用 COCO 通用模型。
        weights = Path(self.get_parameter('model').value).expanduser()
        if not weights.is_file():
            raise FileNotFoundError(f'Missing YOLO weights: {weights}')
        self.model = YOLO(str(weights))
        if set(self.model.names.values()) != {'food', 'tool', 'instrument', 'medicine'}:
            raise ValueError('Expected B1 cargo classes')
        self.bridge = CvBridge()

        # 仅保留最新图像，并根据实际 ROS 发布端的 QoS 连接，避免旧帧积压。
        self.sub = LatestStream(self, Image, '/training/camera/image', self.image_callback)

        self.image_pub = self.create_publisher(
            Image, '/vision/image', 1
        )

        self.det_pub = self.create_publisher(
            Detection2DArray, '/vision/detections', 10
        )

        self.get_logger().info(f'Cargo detector ready: {weights}, device={self.device}, imgsz={self.imgsz}, half={self.half}')

    # 每帧推理入口；ROS Image 转 BGR -> YOLO -> Detection2DArray -> 发布预览。
    def image_callback(self, msg):
        image = self.bridge.imgmsg_to_cv2(
            msg, desired_encoding='bgr8'
        )

        # YOLO11 按设定分辨率和置信度推理；类别无关 NMS 抑制同一物资的重复框。
        result = self.model.predict(
            source=image,
            imgsz=self.imgsz,
            half=self.half,
            conf=self.get_parameter('confidence').value,
            device=self.device,
            agnostic_nms=True,
            verbose=False,
        )[0]

        # 保留原图时间戳，以便三维定位节点找到时间相近的深度图。
        detections = Detection2DArray()
        detections.header = msg.header

        # Ultralytics xyxy 为像素角点；ROS 检测消息使用中心、宽高及类别分数，需在这里转换格式。
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detection = Detection2D()
            detection.header = msg.header

            detection.bbox.center.position.x = (x1 + x2) / 2
            detection.bbox.center.position.y = (y1 + y2) / 2
            detection.bbox.size_x = x2 - x1
            detection.bbox.size_y = y2 - y1

            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = result.names[
                int(box.cls.item())
            ]
            hypothesis.hypothesis.score = float(box.conf.item())
            hypothesis.pose.pose.orientation.w = 1.0

            detection.results.append(hypothesis)
            detections.detections.append(detection)

        self.det_pub.publish(detections)

        # 预览只显示检测器同一帧的画框，不将上一帧检测叠到新图。
        annotated = self.bridge.cv2_to_imgmsg(
            result.plot(), encoding='bgr8'
        )
        annotated.header = msg.header

        self.image_pub.publish(annotated)


# ROS 节点入口；委托 vision_runner 安全启动、循环处理回调及退出。
def main():
    run_vision_node(CargoDetector)


if __name__ == '__main__':
    main()
