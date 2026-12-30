#!/usr/bin/env python3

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


class CargoLocator(Node):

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

    def info_callback(self, msg):
        self.info = msg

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


def main():
    run_vision_node(CargoLocator)


if __name__ == '__main__':
    main()
