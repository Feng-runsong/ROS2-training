# 【文件职责】测试图像编码、延迟、断流、唯一视觉发布者和子进程生命周期。
# 【调用时机】加载 ROS 与视觉环境后，通过 python -m unittest discover -s tests -v 收集此模块。
# 【输入与输出】构造测试场景、模拟 ROS 消息或读取已保存记录，检查原程序行为；不需要运行真实 Gazebo 控制流程。
"""Exercise live preview without a desktop, a running robot or ROS discovery."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

from sensor_msgs.msg import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from camera_view import QApplication, Preview, camera_image
import return_pickup


def frame(t=1, encoding='rgb8'):
    msg = Image(width=1, height=1, step=4, encoding=encoding, data=[255, 0, 0, 0])
    msg.header.stamp.sec = t
    return msg


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, QT_QPA_PLATFORM='offscreen'):
            for key in ('QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR'):
                if '/cv2/' in os.environ.get(key, ''):
                    os.environ.pop(key)
            cls.app = QApplication.instance() or QApplication([])

    def test_rgb_and_bgr_padded_rows_and_invalid_image(self):
        self.assertEqual(camera_image(frame()).pixelColor(0, 0).name(), '#ff0000')
        self.assertEqual(camera_image(frame(encoding='bgr8')).pixelColor(0, 0).name(), '#0000ff')
        msg = frame()
        msg.data = [0]
        with self.assertRaises(ValueError):
            camera_image(msg)

    def test_warmup_detection_delay_and_stream_loss(self):
        with patch('camera_view.time.monotonic', return_value=4.) as clock:
            view = Preview('食品箱 · food')
            self.assertIn('等待相机', view.status.text())
            view.receive(frame(), False)
            view.refresh()
            self.assertIn('原始画面', view.status.text())
            view.receive(frame(encoding='bgr8'), True)
            view.refresh()
            self.assertIn('实时识别', view.status.text())
            self.assertEqual(view.screen.pixmap().toImage().pixelColor(0, 0).name(), '#0000ff')
            clock.return_value = 5.
            view.receive(frame(2), False)
            view.receive(frame(1, 'bgr8'), True)
            view.refresh()
            self.assertIn('等待 YOLO', view.status.text())
            self.assertEqual(view.screen.pixmap().toImage().pixelColor(0, 0).name(), '#ff0000')
            clock.return_value = 6.1
            view.refresh()
            self.assertIn('中断', view.status.text())
            self.assertIsNone(view.screen.pixmap())
            view.close()


class WorkerTests(unittest.TestCase):
    def test_one_detector_and_late_locator_even_if_viewer_closed(self):
        node = Mock(stationary=True, stable=6)
        node.count_publishers.return_value = 0
        viewer, detector, locator = Mock(), Mock(), Mock()
        viewer.poll.return_value = 0
        detector.poll.return_value = locator.poll.return_value = None

        def drive(*args, **kwargs):
            self.assertEqual(popen.call_count, 2)
            node.count_publishers.side_effect = lambda t: int(t == '/vision/detections')
            return True

        with (patch('realign_tool.subprocess.Popen', side_effect=[viewer, detector, locator]) as popen,
              patch('return_pickup.drive', side_effect=drive), patch('return_pickup.align') as align,
              patch('return_pickup.rclpy.ok', return_value=True)):
            self.assertTrue(return_pickup.run(node, 'food', preview=True))
        commands = [call.args[0] for call in popen.call_args_list]
        self.assertEqual([Path(cmd[1]).name for cmd in commands],
                         ['camera_view.py', 'detect_cargo.py', 'locate_cargo.py'])
        self.assertIn('target_class:=food', commands[2])
        self.assertEqual(align.call_args.args[1], [detector, locator])
        for child in (viewer, detector, locator):
            child.wait.assert_called_once()
        node.create_client.assert_not_called()

    def test_quit_brakes_before_waiting_and_does_not_start_locator(self):
        node = Mock()
        node.count_publishers.return_value = 0
        viewer, detector = Mock(), Mock()
        detector.wait.side_effect = lambda **kwargs: node.publish.assert_called_once_with()
        with (patch('realign_tool.subprocess.Popen', side_effect=[viewer, detector]) as popen,
              patch('return_pickup.drive', return_value=False), patch('return_pickup.rclpy.ok', return_value=True)):
            self.assertFalse(return_pickup.run(node, 'food', preview=True))
        self.assertEqual(popen.call_count, 2)
        viewer.terminate.assert_called_once()
        detector.terminate.assert_called_once()

    def test_shared_detector_survives_success_cancel_and_failure(self):
        for result in ('aligned', 'cancel', 'failed'):
            with self.subTest(result=result):
                node = Mock(stationary=True, stable=6)
                node.count_publishers.side_effect = lambda t: int(t == '/vision/detections')
                with (patch('realign_tool.subprocess.Popen') as popen,
                      patch('return_pickup.drive', return_value=result != 'cancel'),
                      patch('return_pickup.align') as align,
                      patch('return_pickup.rclpy.ok', return_value=True)):
                    if result == 'failed':
                        align.side_effect = RuntimeError('目标丢失')
                        with self.assertRaisesRegex(RuntimeError, '目标丢失'):
                            return_pickup.run(node, 'food', shared=True)
                    else:
                        self.assertEqual(return_pickup.run(node, 'food', shared=True), result == 'aligned')
                node.publish.assert_called_once_with()
                if result == 'cancel':
                    popen.assert_not_called()
                else:
                    self.assertEqual(popen.call_count, 1)
                    self.assertEqual(Path(popen.call_args.args[0][1]).name, 'locate_cargo.py')
                    popen.return_value.terminate.assert_called_once()
                node.create_client.assert_not_called()

    def test_only_b1_can_supply_shared_detections(self):
        from realign_tool import FineAlign
        node = Mock(shared_gid=None)
        node.count_publishers.return_value = 0
        publisher = Mock(node_name='b1_cargo_detector', node_namespace='/', endpoint_gid=[1, 2])
        with patch('rclpy.ok', return_value=True), patch('rclpy.spin_once'):
            node.get_node_names.return_value = ['b1_camera_view']
            node.get_publishers_info_by_topic.side_effect = [[], [publisher]]
            with patch('realign_tool.time.monotonic', side_effect=[0., 2.]):
                self.assertTrue(FineAlign.connect_detector(node, False))
            node.get_publishers_info_by_topic.side_effect = None
            node.get_publishers_info_by_topic.return_value = [publisher]
            FineAlign.check_shared_detector(node)
            for sources in ([], [publisher, publisher], [Mock(endpoint_gid=[1, 3])]):
                node.get_publishers_info_by_topic.return_value = sources
                with self.assertRaises(RuntimeError):
                    FineAlign.check_shared_detector(node)
            for sources in ([publisher, publisher], [Mock(node_name='cargo_detector', node_namespace='/')]):
                node.get_publishers_info_by_topic.return_value = sources
                with self.assertRaises(RuntimeError):
                    FineAlign.connect_detector(node, True)
            node.get_publishers_info_by_topic.return_value = []
            with patch('realign_tool.time.monotonic', side_effect=[0., 26.]):
                with self.assertRaisesRegex(RuntimeError, '未收到'):
                    FineAlign.connect_detector(node, True)

    def test_wait_for_ros_to_resolve_writer_before_deciding(self):
        from realign_tool import FineAlign
        pending = Mock(node_name='_NODE_NAME_UNKNOWN_', node_namespace='_NODE_NAMESPACE_UNKNOWN_',
                       endpoint_gid=[1, 2])
        b1 = Mock(node_name='b1_cargo_detector', node_namespace='/', endpoint_gid=[1, 2])
        other = Mock(node_name='cargo_detector', node_namespace='/', endpoint_gid=[1, 2])
        with patch('rclpy.ok', return_value=True), patch('rclpy.spin_once'):
            for required in (True, False):
                node = Mock(shared_gid=None)
                node.count_publishers.return_value = 0
                node.get_publishers_info_by_topic.side_effect = [[pending], [b1]]
                with patch('realign_tool.time.monotonic', side_effect=[0., 1.]):
                    self.assertTrue(FineAlign.connect_detector(node, required))
                self.assertEqual(node.shared_gid, bytes([1, 2]))
            for resolved, reason in (([other], '/cargo_detector'), ([pending, b1], '重复')):
                node = Mock(shared_gid=None)
                node.count_publishers.return_value = 0
                node.get_publishers_info_by_topic.side_effect = [[pending], resolved]
                with self.assertRaisesRegex(RuntimeError, reason):
                    FineAlign.connect_detector(node, True)
                self.assertIsNone(node.shared_gid)
            node.get_publishers_info_by_topic.side_effect = [[pending]]
            with patch('realign_tool.time.monotonic', side_effect=[0., 26.]):
                with self.assertRaisesRegex(RuntimeError, '身份仍未确认'):
                    FineAlign.connect_detector(node, False)
