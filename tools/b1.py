# 【文件职责】正式 B1 工位菜单：选择 1~8 对象，组织检测、仿真和后续自主动作为同一次会话。
# 【调用时机】demo.py b1 校验权重后 exec 本脚本；也可直接执行 python3 tools/b1.py 3。
# 【输入与输出】读 field.yaml 与 seed，确定目标类别和 cargo 编号；调用 b1.launch.py（全程检测）或 control.launch.py，导向 return_pickup。
"""Choose a B1 station before starting Gazebo. Never control the arm or suction."""
import argparse
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_path
import yaml

from training_sim.field import cargo_orders
from realign_tool import TARGETS, preview_enabled
from demo_steps import next_step


# 解析工位/权重/分辨率/置信度参数，显示菜单并根据选项启动仿真；--guide 委托 demo.run_launch。
def main(argv=None):
    parser = argparse.ArgumentParser(description='选择工位，在目标箱前启动 B1 仿真')
    parser.add_argument('station', nargs='?', type=int, choices=range(1, 9))
    parser.add_argument('--seed', type=int, default=7, help='远排物资排列的随机种子')
    parser.add_argument('--no-preview', action='store_true', help='不随仿真启动 YOLO 和相机窗口')
    parser.add_argument('--model', type=Path, help='全程检测权重（默认 V5n，可指定备用 b1_v4.pt）')
    parser.add_argument('--imgsz', type=int, choices=(416, 512, 640, 800), default=640)
    parser.add_argument('--confidence', type=float, choices=(0.15, 0.25, 0.35, 0.45), default=0.35)
    parser.add_argument('--half', action='store_true', help='CUDA 半精度推理')
    parser.add_argument('--guide', action='store_true', help='等待控制器与视觉节点就绪后提示下一步')
    args = parser.parse_args(argv)
    if args.model and (args.model.suffix != '.pt' or not args.model.is_file()):
        parser.error('请指定现有的 .pt 权重')
    preview = preview_enabled(args)
    if not preview and (args.model or args.half or args.imgsz != 640 or args.confidence != 0.35):
        parser.error('实验检测参数需要全程 YOLO 预览')
    config = get_package_share_path('training_sim') / 'config' / 'field.yaml'
    near, far = cargo_orders(yaml.safe_load(config.read_text()), args.seed)
    print('从入口向场内看')
    for start, row in ((5, far), (1, near)):
        print('远排' if start == 5 else '近排', '   '.join(
            f'{i} {TARGETS[label]}' for i, label in enumerate(row, start)))
    station = args.station
    while station is None:
        try:
            value = input('请输入工位编号 1–8，按 q 退出 > ').strip()
        except (EOFError, KeyboardInterrupt):
            return
        if value.lower() == 'q':
            return
        if len(value) == 1 and value in '12345678':
            station = int(value)
        else:
            print('编号无效，请输入 1 到 8 之间的整数。')
    # 工位从 1 开始，列表从 0 开始；同一个序号对应 cargo_(station-1)。
    target = (near + far)[station - 1]
    print(f'已选 {station} 号，{TARGETS[target]}，cargo_{station - 1}。')
    if station >= 5:
        print('小车位于两排之间，车后有箱子，手动偏移时请留意车尾。')
    launch = ['ros2', 'launch']
    # 使用专用虚拟环境运行全程检测；--shared-yolo 表示后续流程复用这一个检测器。
    if preview:
        if not os.access(Path.home() / '.venvs/ros-yolo/bin/python', os.X_OK):
            parser.error('未找到 ~/.venvs/ros-yolo/bin/python，请配置视觉环境或加 --no-preview')
        launch.extend([str(Path(__file__).with_name('b1.launch.py').resolve()),
                       f'label:={TARGETS[target]} · {target}'])
        if args.model:
            launch.append(f'b1_model:={args.model.resolve()}')
        launch.append(f'b1_conf:={args.confidence}')
        launch.extend([f'b1_size:={args.imgsz}', f'b1_half:={str(args.half).lower()}'])
        option = '--shared-yolo'
    else:
        launch.extend(['training_control', 'control.launch.py'])
        option = '--no-preview'
    launch += ['sensors:=true', f'spawn:={station}', f'seed:={args.seed}']
    next_code = f'~/.venvs/ros-yolo/bin/python tools/return_pickup.py --target {target} {option}'
    # 单终端导览启动后等待控制器和检测器就绪，才展示操作菜单。
    if args.guide:
        # 导览模式在三个控制器和检测节点就绪后再输出命令。
        from demo import run_launch
        control = [str(Path.home() / '.venvs/ros-yolo/bin/python'), 'tools/return_pickup.py',
                   '--target', target, option]
        return run_launch(launch, 'b1', control, detector=preview)
    print('【终端 1】保持仿真和识别运行。', flush=True)
    next_step(2, '仿真控制器就绪后，启动手动驾驶与自动选面对准。', next_code)
    os.execvp('ros2', launch)


if __name__ == '__main__':
    raise SystemExit(main())
