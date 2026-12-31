# 【文件职责】综合检查机器人模型/关节限位、传感器隔离、真实权重抽检、定位、对准、停车等基础行为。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Offline checks with real ROS message types, no discovery or robot motion."""
import signal
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import xacro
import yaml
from ament_index_python.packages import get_package_share_path
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rosidl_runtime_py.set_message import set_message_fields
from training_sim.field import prepare_field
from geometry_msgs.msg import PointStamped, TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.clock import ClockType
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from vision_msgs.msg import Detection2DArray, Detection2D, ObjectHypothesisWithPose

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/training_vision/scripts'))
sys.path.insert(0, str(ROOT / 'tools'))
import align_cargo
import detect_cargo
import locate_cargo
import vision_runner
from align_cargo import CargoAligner
from arm_pose import make_goal
from check_stop import StopCheck
from detect_cargo import CargoDetector, select_device, YOLO
from locate_cargo import CargoLocator
from restore_dataset import restore


def sim_time(ns):
    return Time(nanoseconds=ns, clock_type=ClockType.ROS_TIME)


class ModelTests(unittest.TestCase):
    def test_poses_and_sensors(self):
        path = get_package_share_path('training_control') / 'urdf/controlled_robot.urdf.xacro'
        for dataset in (False, True):
            doc = xacro.process_file(str(path), mappings={
                'sensors': 'true', 'dataset': str(dataset).lower()})
            model = ET.fromstring(doc.toxml())
            self.assertEqual(len(model.findall(".//sensor[@type='boundingbox_camera']")), int(dataset))
            self.assertEqual(len(model.findall(".//sensor[@type='rgbd_camera']")), 1)
            self.assertEqual(len(model.findall('./ros2_control/joint')), 8)
        for name in ['home', 'approach', 'pickup', 'lift']:
            action = FollowJointTrajectory.Goal()
            set_message_fields(action, make_goal(name))
            self.assertEqual(action.trajectory.points[0].time_from_start.sec, 5)
            goal = make_goal(name)['trajectory']
            for joint, pos in zip(goal['joint_names'], goal['points'][0]['positions'], strict=True):
                limit = model.find(f"./joint[@name='{joint}']/limit")
                self.assertTrue(float(limit.get('lower')) <= pos <= float(limit.get('upper')))

    def test_annotation_isolation(self):
        share = get_package_share_path('training_sim')
        with TemporaryDirectory() as out:
            for dataset, expected in [(False, 0), (True, 8)]:
                world, _ = prepare_field(share / 'config/field.yaml', share / 'assets/labels',
                                         Path(out), seed=7, gap=1.0, dataset=dataset)
                tree = ET.parse(world)
                labels = tree.findall(".//plugin[@name='gz::sim::systems::Label']/label")
                self.assertEqual(len(labels), expected)
                if dataset:
                    self.assertEqual(sorted(int(label.text) for label in labels), [1, 1, 2, 2, 3, 3, 4, 4])

    def test_device(self):
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(select_device('auto'), 'cpu')
            with self.assertRaises(RuntimeError):
                select_device('0')
        with patch('torch.cuda.is_available', return_value=True):
            self.assertEqual(select_device('auto'), '0')
            self.assertEqual(select_device('cpu'), 'cpu')

    def test_restore_and_detector(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / '验收'
            restore(folder)
            with self.assertRaises(FileExistsError):
                restore(folder)
            config = yaml.safe_load((folder / 'data.yaml').read_text())
            self.assertEqual(config['path'], str(folder.resolve()))
            weights = get_package_share_path('training_vision') / 'models/best.pt'
            node = Mock(bridge=CvBridge(), device='cpu', imgsz=640, half=False, model=YOLO(str(weights)))
            node.get_parameter.return_value.value = 0.35
            self.assertEqual(node.model.names, config['names'])
            for label in ['food', 'tool', 'instrument', 'medicine']:
                path = folder / 'images/val' / f'{label}_0000.jpg'
                image = node.bridge.cv2_to_imgmsg(cv2.imread(str(path)), encoding='bgr8')
                image.header.stamp.sec = 7
                node.det_pub.reset_mock()
                CargoDetector.image_callback(node, image)
                node.det_pub.publish.assert_called_once()
                result = node.det_pub.publish.call_args.args[0]
                self.assertEqual(result.header, image.header)
                self.assertIn(label, [d.results[0].hypothesis.class_id for d in result.detections])


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.node = Mock(target=None, finished=False, stable_count=0, last_stamp=None, search=None)
        self.node.sample = CargoAligner.sample.__get__(self.node)
        self.node.get_parameter.return_value.value = 0.466
        self.node.get_clock.return_value.now.return_value = sim_time(1_000_000_000)

    def step(self, x=.466, y=.001, z=.2, ms=990, frame='base_footprint', lost=False):
        p = PointStamped()
        p.header.frame_id = frame
        p.header.stamp = sim_time(ms * 1_000_000).to_msg()
        p.point.x, p.point.y, p.point.z = x, y, z
        CargoAligner.target_callback(self.node, p)
        if lost:
            self.node.received_at -= 1
        self.node.command.reset_mock()
        CargoAligner.control(self.node)
        self.node.command.assert_called_once()
        return self.node.command.call_args.args

    def test_direction_and_clamps(self):
        v, w = self.step(.524, -.039)
        self.assertAlmostEqual(v, .0522)
        self.assertLess(w, 0)
        self.assertEqual(self.step(.8, .3), (0., .35))
        self.assertEqual(self.step(.9, .001), (.1, 0.))
        self.assertLess(self.step(.40)[0], 0)

    def test_repeated_frames_and_success(self):
        for _ in range(10):
            self.step(ms=920)
        self.assertEqual(self.node.stable_count, 1)
        self.step(ms=910)
        self.assertEqual(self.node.stable_count, 0)
        for ms in range(930, 980, 10):
            self.assertEqual(self.step(ms=ms), ())
        self.assertFalse(self.node.finished)
        self.step(ms=990)
        self.assertTrue(self.node.finished)
        self.assertEqual(self.step(x=.7), ())

    def test_invalid_target_stops(self):
        CargoAligner.control(self.node)
        self.node.command.assert_called_once_with()
        for args in (dict(ms=500), dict(ms=1100), dict(lost=True), dict(z=.1),
                     dict(y=float('nan')), dict(frame='odom'), dict(x=1.3)):
            self.node.stable_count = 5
            self.assertEqual(self.step(**args), ())
            self.assertEqual(self.node.stable_count, 0)

    def test_exit_after_six_fresh_frames(self):
        frames = iter(range(920, 980, 10))
        with patch('align_cargo.CargoAligner', return_value=self.node), \
                patch('align_cargo.rclpy') as ros:
            ros.ok.return_value = True
            ros.spin_once.side_effect = lambda node: self.step(ms=next(frames))
            align_cargo.main()
            self.assertEqual(ros.spin_once.call_count, 6)
            self.assertTrue(self.node.finished)
            self.assertEqual(self.node.command.call_count, 2)  # last frame and final stop
            self.node.command.assert_called_with()
            self.node.destroy_node.assert_called_once()
            ros.try_shutdown.assert_called_once()

    def test_cancel_and_external_shutdown(self):
        for exc, active in [(KeyboardInterrupt, True), (align_cargo.ExternalShutdownException, False)]:
            with self.subTest(exc=exc), patch('align_cargo.CargoAligner') as factory, \
                    patch('align_cargo.rclpy') as ros:
                node = factory.return_value
                node.finished = False
                ros.ok.side_effect = [True, active]
                ros.spin_once.side_effect = exc
                align_cargo.main()
                self.assertFalse(node.finished)
                if active:
                    node.command.assert_called_once_with()
                else:
                    node.command.assert_not_called()
                node.destroy_node.assert_called_once()
                ros.try_shutdown.assert_called_once()

    def test_latest_stream_discovers_remapped_topic_and_adapts(self):
        from sensor_msgs.msg import Image
        from rclpy.qos import ReliabilityPolicy
        node = Mock()
        node.resolve_topic_name.return_value = '/camera/remapped'
        publishers = node.get_publishers_info_by_topic
        publishers.return_value = []
        stream = vision_runner.LatestStream(node, Image, '/camera/image', Mock())
        node.create_subscription.assert_not_called()
        writer = Mock()
        publishers.return_value = [writer]
        writer.qos_profile.reliability = ReliabilityPolicy.RELIABLE
        stream.refresh()
        stream.refresh()
        node.create_subscription.assert_called_once()
        args = node.create_subscription.call_args.args
        self.assertEqual(args[1], '/camera/remapped')
        self.assertEqual(args[3].depth, 1)
        self.assertEqual(args[3].reliability, ReliabilityPolicy.RELIABLE)
        writer.qos_profile.reliability = ReliabilityPolicy.BEST_EFFORT
        stream.refresh()
        node.destroy_subscription.assert_called_once()
        self.assertEqual(stream.policy, ReliabilityPolicy.BEST_EFFORT)

    def test_vision_process_shutdown(self):
        for module, name in ((detect_cargo, 'CargoDetector'), (locate_cargo, 'CargoLocator')):
            with self.subTest(name=name), patch.object(module, name) as make_node, \
                    patch.object(vision_runner, 'rclpy') as ros:
                ros.spin_once.side_effect = vision_runner.ExternalShutdownException()
                module.main()
                make_node.return_value.destroy_node.assert_called_once()
                ros.try_shutdown.assert_called_once()

    def test_vision_stop_during_wait_keeps_context_alive(self):
        for sig in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(sig=sig), patch.object(vision_runner, 'rclpy') as ros:
                node = Mock()
                previous = signal.getsignal(sig)

                def waiting(active, timeout_sec):
                    self.assertIs(active, node)
                    self.assertLessEqual(timeout_sec, .1)
                    signal.getsignal(sig)(sig, None)
                    ros.try_shutdown.assert_not_called()
                    node.destroy_node.assert_not_called()

                ros.spin_once.side_effect = waiting
                ros.ok.side_effect = [True, True, False]
                ros.try_shutdown.side_effect = lambda: node.destroy_node.assert_called_once()
                vision_runner.run_vision_node(lambda: node)
                ros.init.assert_called_once_with(signal_handler_options=vision_runner.SignalHandlerOptions.NO)
                ros.spin_once.assert_called_once()
                ros.try_shutdown.assert_called_once()
                self.assertIs(signal.getsignal(sig), previous)

    def test_vision_worker_preserves_runtime_errors(self):
        with patch.object(vision_runner, 'rclpy') as ros:
            node = Mock()
            ros.spin_once.side_effect = RuntimeError('sensor failure')
            with self.assertRaisesRegex(RuntimeError, 'sensor failure'):
                vision_runner.run_vision_node(lambda: node)
            node.destroy_node.assert_called_once()
            ros.try_shutdown.assert_called_once()

    def test_select_requested_class_among_other_boxes(self):
        node = Mock(bridge=CvBridge(), info=CameraInfo(width=100, height=40))
        node.info.k = [100., 0., 50., 0., 100., 20., 0., 0., 1.]
        tf = TransformStamped()
        tf.header.frame_id = 'base_footprint'
        tf.transform.rotation.w = 1.
        node.tf_buffer.lookup_transform.return_value = tf
        depth = node.bridge.cv2_to_imgmsg(np.full((40, 100), .5, np.float32))
        boxes = Detection2DArray()
        for i, target in enumerate(('food', 'tool', 'instrument', 'medicine')):
            det = Detection2D()
            det.bbox.center.position.x = 20. + 20. * i
            det.bbox.center.position.y = 20.
            det.bbox.size_x, det.bbox.size_y = 10. + i, 10.
            item = ObjectHypothesisWithPose()
            item.hypothesis.class_id = target
            det.results.append(item)
            boxes.detections.append(det)
        for i, det in enumerate(boxes.detections):
            node.get_parameter.return_value.value = det.results[0].hypothesis.class_id
            node.pub.reset_mock()
            CargoLocator.locate(node, boxes, depth)
            node.pub.publish.assert_called_once()
            self.assertAlmostEqual(node.pub.publish.call_args.args[0].point.x, -.15 + .1*i)
            node.pub.reset_mock()
            others = Detection2DArray(detections=[d for d in boxes.detections if d is not det])
            CargoLocator.locate(node, others, depth)
            node.pub.publish.assert_not_called()

    def test_depth_and_tf(self):
        node = Mock(bridge=CvBridge(), info=CameraInfo(width=20, height=20))
        node.info.k = [100., 0., 10., 0., 100., 10., 0., 0., 1.]
        node.get_parameter.return_value.value = 'tool'
        tf = TransformStamped()
        tf.header.frame_id = 'base_footprint'
        tf.transform.rotation.w = 1.
        tf.transform.translation.x = .2
        node.tf_buffer.lookup_transform.return_value = tf
        det = Detection2D()
        det.bbox.center.position.x = 12.
        det.bbox.center.position.y = 10.
        item = ObjectHypothesisWithPose()
        item.hypothesis.class_id = 'tool'
        det.results.append(item)
        boxes = Detection2DArray(detections=[det])
        boxes.header.frame_id = 'rgb'
        boxes.header.stamp.sec = 9
        for array in [np.full((20, 20), 500, np.uint16), np.full((20, 20), .5, np.float32)]:
            array[10, 12] = 0
            CargoLocator.locate(node, boxes, node.bridge.cv2_to_imgmsg(array))
            out = node.pub.publish.call_args.args[0]
            self.assertAlmostEqual(out.point.x, .21)
            self.assertAlmostEqual(out.point.z, .5)
            self.assertEqual(out.header.frame_id, 'base_footprint')
            self.assertEqual(out.header.stamp.sec, 9)
            self.assertEqual(boxes.header.frame_id, 'rgb')
        self.assertEqual(node.pub.publish.call_count, 2)
        node.pub.reset_mock()
        CargoLocator.locate(node, boxes, node.bridge.cv2_to_imgmsg(np.zeros((20, 20), np.uint16)))
        node.pub.publish.assert_not_called()


class StopTests(unittest.TestCase):
    def setUp(self):
        # Synthetic velocities must not look like a live acceptance log.
        self.enterContext(patch('check_stop.print'))

    def test_missing_odometry(self):
        check = StopCheck()
        cmd = TwistStamped()
        cmd.header.stamp.sec = 1
        cmd.twist.linear.x = .2
        check.command(cmd)
        sample = Odometry()
        sample.header.stamp = sim_time(1_300_000_000).to_msg()
        check.odom(sample)
        self.assertFalse(check.result[0])

    def observe(self, stop_ms, repeats=(), extra=None):
        check = StopCheck()
        cmd = TwistStamped()
        cmd.header.stamp.sec = 1
        cmd.twist.linear.x = .2
        check.command(cmd)
        for ms in range(0, 2000, 20):
            tm = sim_time(1_000_000_000 + ms * 1_000_000).to_msg()
            if ms in repeats:
                cmd.header.stamp = tm
                check.command(cmd)
            if extra is not None and ms == 400:
                other = TwistStamped()
                other.header.stamp = tm
                other.twist.linear.x, other.twist.angular.z = extra
                check.command(other)
            odom = Odometry()
            odom.header.stamp = tm
            odom.twist.twist.linear.x = .2 if ms < stop_ms else 0.
            check.odom(odom)
        return check.result[0]

    def test_isolated_pulse(self):
        self.assertTrue(self.observe(520))

    def test_repeated_forward_restarts_timeout(self):
        self.assertTrue(self.observe(1120, repeats=(400, 500, 600)))
        self.assertFalse(self.observe(520, repeats=(400,)))
        self.assertFalse(self.observe(520, repeats=(600,)))

    def test_reject_other_cases(self):
        for stop_ms in (0, 200, 1100, 2000):
            self.assertFalse(self.observe(stop_ms))
        for extra in ((0., 0.), (-.2, 0.), (.2, .8), (.3, 0.)):
            self.assertFalse(self.observe(520, extra=extra))
