"""Stop camera workers between callbacks, before shutting down the ROS context."""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy


def sensor_subscription(node, topic, kind, callback, subscription, previous, label):
    # 根据发布端 QoS 选择可靠或尽力传输，队列深度为 1，及时丢弃过期图像。
    publishers = node.get_publishers_info_by_topic(topic)
    if not publishers:
        return subscription, previous
    reliable = all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                   for p in publishers)
    policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
    if previous == policy:
        return subscription, previous
    if subscription is not None:
        node.destroy_subscription(subscription)
    sub = node.create_subscription(kind, topic, callback, QoSProfile(depth=1, reliability=policy))
    node.get_logger().info(f'{label}订阅 {policy.name}，仅保留最新帧')
    return sub, policy


class LatestStream:
    """Match each image publisher after ROS discovery, including restarts."""

    def __init__(self, node, kind, topic, callback):
        self.node, self.kind = node, kind
        self.topic = node.resolve_topic_name(topic)
        self.callback = callback
        self.subscription = self.policy = None
        self.refresh()
        self.timer = node.create_timer(.5, self.refresh)

    def refresh(self):
        self.subscription, self.policy = sensor_subscription(
            self.node, self.topic, self.kind, self.callback,
            self.subscription, self.policy, self.topic)


def run_vision_node(factory):
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    # The supervisor sends SIGTERM. Closing the context asynchronously can
    # invalidate a wait set while the executor is still constructing it.
    previous = {sig: signal.signal(sig, request_stop)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        try:
            node = factory()
            try:
                while not stopping and rclpy.ok():
                    rclpy.spin_once(node, timeout_sec=.1)
            except (KeyboardInterrupt, ExternalShutdownException):
                pass
            finally:
                node.destroy_node()
        finally:
            rclpy.try_shutdown()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
