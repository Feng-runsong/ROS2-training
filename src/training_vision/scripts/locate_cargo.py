#!/usr/bin/env python3
# 【文件职责】将指定类别的 YOLO 二维检测转换为机器人底盘坐标系的三维目标点。
# 【调用时机】视觉定位节点启动后等待相机内参；检测和深度图在时间同步后调用 locate；B1 正式流程在接近完成后才启动此节点。
# 【输入与输出】订阅 /vision/detections、/training/camera/depth_image、camera_info；发布 /vision/target_point（PointStamped，base_footprint）。

import numpy as np
import message_filters

from vision_runner import LatestStream, run_vision_node
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import Detection2DArray
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge

from tf2_ros import Buffer, TransformListener, TransformException
from tf2_geometry_msgs import do_transform_point


# 位置估计节点，维护相机内参、同步器、TF 缓存。
class CargoLocator(Node):

    # 建立内参订阅、检测与深度流的时间同步以及目标点发布者。
    def __init__(self):
        super().__init__('cargo_locator')

        self.declare_parameter('target_class', 'tool')

        self.bridge = CvBridge()
        self.info = None

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(
            self.tf_buffer, self
        )

        self.info_sub = self.create_subscription(
            CameraInfo,
            '/training/camera/camera_info',
            self.info_callback,
            qos_profile_sensor_data,
        )

        self.det_sub = message_filters.SimpleFilter()
        self.depth_sub = message_filters.SimpleFilter()
        self.detections = LatestStream(self, Detection2DArray, '/vision/detections',
                                       self.det_sub.signalMessage)
        self.depth = LatestStream(self, Image, '/training/camera/depth_image',
                                  self.depth_sub.signalMessage)

        # 检测框与深度图按时间戳配对，允许最大 40 ms 的时间偏差。
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.det_sub, self.depth_sub],
            queue_size=30,
            slop=0.04,
        )

        self.sync.registerCallback(self.locate)

        self.pub = self.create_publisher(
            PointStamped, '/vision/target_point', 10
        )

        self.get_logger().info('Cargo locator ready')

    # 收到 CameraInfo 时保存相机矩阵 K，供后续反投影。
    def info_callback(self, msg):
        self.info = msg

    # 同步回调：筛选目标类别、求中心邻域深度中位数、反投影至光学系，再转换到底盘系。
    def locate(self, detections, depth_msg):

        if self.info is None:
            return

        target = self.get_parameter('target_class').value

        candidates = [
            d for d in detections.detections
            if d.results
            and d.results[0].hypothesis.class_id == target
        ]

        if not candidates:
            return

        # 同类物资选择图像中面积最大的检测框，作为近距离微调目标。
        det = max(
            candidates,
            key=lambda d: d.bbox.size_x * d.bbox.size_y
        )

        u = int(det.bbox.center.position.x)
        v = int(det.bbox.center.position.y)

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg, desired_encoding='passthrough'
        ).astype(np.float32)

        # 不同深度编码单位不同：16UC1 为毫米，32FC1 为米；统一为米，其他编码不处理。
        if depth_msg.encoding == '16UC1':
            depth *= 0.001
        elif depth_msg.encoding != '32FC1':
            return

        h, w = depth.shape

        if not (0 <= u < w and 0 <= v < h):
            return

        if self.info.width != w or self.info.height != h:
            return

        # 取检测框中心邻域的有效深度中位数，降低单像素噪声影响。
        roi = depth[
            max(0, v-5):min(h, v+6),
            max(0, u-5):min(w, u+6)
        ]

        valid = roi[
            np.isfinite(roi)
            & (roi >= 0.2)
            & (roi <= 5.0)
        ]

        if valid.size < 10:
            return

        z = float(np.median(valid))

        # 内参 K 的 fx、fy 是焦距（像素），cx、cy 是主点；结合像素和深度得到三维坐标。
        fx = self.info.k[0]
        fy = self.info.k[4]
        cx = self.info.k[2]
        cy = self.info.k[5]

        if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0 or fy <= 0:
            return

        point = PointStamped()

        point.header.stamp = detections.header.stamp
        point.header.frame_id = 'camera_optical_frame'

        # 针孔相机反投影：像素坐标与深度转换为光学坐标系中的三维点。
        point.point.x = (u - cx) * z / fx
        point.point.y = (v - cy) * z / fy
        point.point.z = z

        # 查询相机光学系到 base_footprint 的变换；TF 不可用时不发布虚假定位。
        try:
            transform = self.tf_buffer.lookup_transform(
                'base_footprint',
                'camera_optical_frame',
                Time(),
            )
        except TransformException:
            return

        # 通过 TF 转到底盘坐标系，x 前方、y 左方、z 上方，供微调控制使用。
        base_point = do_transform_point(point, transform)
        base_point.header.stamp = detections.header.stamp

        self.pub.publish(base_point)

        p = base_point.point

        self.get_logger().info(
            f'{target}: x={p.x:.3f} m, '
            f'y={p.y:.3f} m, z={p.z:.3f} m',
            throttle_duration_sec=1.0,
        )


# 交给统一的视觉节点运行器，处理启动、回调与退出。
def main():
    run_vision_node(CargoLocator)


if __name__ == '__main__':
    main()
