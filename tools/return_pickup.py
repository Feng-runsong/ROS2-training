# 【文件职责】正式 B1 总控：手动制造偏移 -> 自动选面避障接近 -> RGB-D 微调 -> 停车六帧复核。
# 【调用时机】b1.py 导览模式按 r 启动；手动驾驶中再次按 r 自动接近；成功才交还抓取菜单。
# 【输入与输出】复用/启动 YOLO、建立定位节点和 FineAlign；输出对准结果及零速，不直接执行机械臂轨迹或吸盘服务。
"""Choose a reachable face and align in Gazebo. Leave grasping to the operator."""
import argparse
from contextlib import ExitStack
import sys

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions

from realign_tool import TARGETS, FineAlign, add_target_argument, align, preview_enabled, vision_workers
from return_home import MANUAL_HELP, drive, keyboard, read_key
from demo_steps import next_step, stage_session


# 视觉微调周期检查 k、空格、q，触发取消而非继续运动。
def check_cancel():
    if read_key() in ('k', ' ', 'q'):
        raise RuntimeError('操作者取消后续动作')


# 先 drive（FaceController 接近），停稳后检查唯一视觉发布者，再启动定位并 align；检查六帧、停车和箱顶。
def run(node, target='tool', *, preview=False, shared=False):
    label = TARGETS[target]
    node.help_text = (MANUAL_HELP +
                      f'按 r 自动选面、避障并对准{label}，停稳后退出，抓取需单独执行。')
    if stage_session():
        node.help_text = '方向键移动，k 停车，r 自主对准，q 退出。'
    with ExitStack() as stack:
        early = []
        if preview and not shared:
            if any(node.count_publishers(t) for t in ('/vision/detections', '/vision/target_point')):
                raise RuntimeError('已有其他视觉发布者，请先退出识别和定位节点')
            early = stack.enter_context(vision_workers(target, locator=False, preview=True))
        try:
            if not drive(node, stop_on_return=True):
                return False
        finally:
            # Stop before waiting for the preview and detector to shut down.
            if (preview or shared) and rclpy.ok():
                node.publish()
        # 正式演示复用同一检测发布者，防止多个模型争夺 /vision/detections。
        if shared:
            node.check_shared_detector()
        if (node.count_publishers('/vision/detections') > int(preview or shared)
                or node.count_publishers('/vision/target_point')):
            raise RuntimeError('已有其他视觉发布者，请先退出识别和定位节点')
        if any(child.poll() is not None for child in early):
            raise RuntimeError('YOLO 识别进程已退出')
        node.report(f'开始定位近处{label}。k、空格或 q 取消后续动作。')
        node.mode = '微调'
        node.started = node.last_tick
        node.point = None
        # Start localization only now. Driving frames cannot confirm a grasp.
        # 自动接近阶段的检测只供预览；此时才启动三维定位，避免旧帧误当抓取许可。
        children = stack.enter_context(vision_workers(target, detector=not (preview or shared)))
        align(node, early + children, check_cancel=check_cancel)
        # 即使 align 返回，也再次检查六帧有效定位、实际停稳和吸盘口下有箱顶。
        if node.stable < 6 or not node.stationary or not node.map.pad_clear:
            raise RuntimeError('未确认对准、底盘停稳和吸盘口下方的箱顶')
    return True


# 建立 ROS FineAlign 节点，选择共享检测器，进入终端键盘模式；异常时停车和清理。
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_target_argument(parser)
    args = parser.parse_args(argv)
    if not sys.stdin.isatty():
        sys.exit('请在交互式终端直接运行')
    rclpy.init(args=['return_pickup', '--ros-args', '-p', 'use_sim_time:=true'],
               signal_handler_options=SignalHandlerOptions.NO)
    print('B1 · 保持静止，等待记录箱顶。', flush=True)
    node = None
    try:
        node = FineAlign('return_pickup', target=args.target)
        shared = node.connect_detector(args.shared_yolo)
        with keyboard():
            if not run(node, args.target, preview=not shared and preview_enabled(args), shared=shared):
                return 1
        result = f'{TARGETS[args.target]}已对准，连续 6 帧通过，底盘已停稳。未执行抓取。'
        if not stage_session():
            result += '如需抓取，单独运行 python3 tools/pickup.py。'
        node.report(result)
        next_step(2, '对准完成，确认目标正确且车与箱子位置未变，再执行吸取。',
                  'python3 tools/pickup.py --demo b1')
        return 0
    except (RuntimeError, OSError, KeyboardInterrupt, ExternalShutdownException) as exc:
        result = f'流程未完成，{exc or "已中断"}。请检查车位和目标箱，勿抓取。'
        if node is not None and rclpy.ok():
            node.get_logger().error(result)
        else:
            print(result, flush=True)
        return 1
    finally:
        if node is not None:
            if rclpy.ok():
                node.publish()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    raise SystemExit(main())
