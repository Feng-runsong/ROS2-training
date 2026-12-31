# 【文件职责】封装视觉 ROS 节点的数据订阅 QoS 和安全退出，供检测、定位、深度/雷达订阅复用。
# 【调用时机】检测与定位节点初始化 LatestStream 或启动 run_vision_node；ReturnHome 周期调用 sensor_subscription。
# 【输入与输出】根据实际发布端 QoS 匹配可靠性，队列深度设为 1；SIGINT/SIGTERM 设置退出标记后在回调间清理 ROS。
"""Stop camera workers between callbacks, before shutting down the ROS context."""
import signal

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.qos import QoSProfile, ReliabilityPolicy


# 检测实际发布者的可靠性，必要时重建订阅，避免不兼容或图像积压。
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


# 订阅包装类，发现发布者或其重启后自动更新。
class LatestStream:
    """Match each image publisher after ROS discovery, including restarts."""

    # 创建订阅及每 0.5 s 刷新一次的定时器。
    def __init__(self, node, kind, topic, callback):
        self.node, self.kind = node, kind
        self.topic = node.resolve_topic_name(topic)
        self.callback = callback
        self.subscription = self.policy = None
        self.refresh()
        self.timer = node.create_timer(.5, self.refresh)

    # 定时回调，比较发布者 QoS 是否变化。
    def refresh(self):
        self.subscription, self.policy = sensor_subscription(
            self.node, self.topic, self.kind, self.callback,
            self.subscription, self.policy, self.topic)


# 节点统一入口：先注册停止信号，再创建节点和处理回调，最后有序销毁。
def run_vision_node(factory):
    stopping = False

    # 系统信号回调；只标记停止，不在信号处理中销毁 ROS context，避免与 executor 竞争。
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
