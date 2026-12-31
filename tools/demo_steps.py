# 【文件职责】演示流程共用的终端号、阶段标题、命令拼接与下一步提示。
# 【调用时机】demo.py、b1.py、arm_pose.py、pickup.py 等导入；打印菜单或单独运行工具时调用。
# 【输入与输出】输入阶段、终端、命令字符串；输出可复制 Bash 命令和提示，不发 ROS 控制消息。
"""演示阶段、终端编号和可复制的 Bash 命令。"""
import os
from pathlib import Path
from shlex import quote


ROOT = Path(__file__).resolve().parents[1]
ENV = f'cd {quote(str(ROOT))} && source /opt/ros/jazzy/setup.bash && source install/setup.bash'
TERMINALS = {'a2': 1, 'a3': 2, 'a4': 3, 'b1': 4}
TITLES = {'a2': '底盘驾驶', 'a3': '四关节轨迹', 'a4': '定点抓取', 'b1': '自主视觉对准'}


# 给命令加工作区和 ROS 环境加载前缀。
def command(code):
    return f'{ENV} && {code}'


# 检查是否由统一演示入口启动，避免重复打印操作提示。
def stage_session():
    return os.environ.get('TRAINING_DEMO_STAGE') in TERMINALS


# 独立模式打印下一终端命令，统一菜单模式由 demo.py 管理。
def next_step(terminal, instruction, code=None):
    # 单终端入口自行显示下一项；独立脚本仍可打印完整命令。
    if stage_session():
        return
    print(f'【下一步 · 终端 {terminal}】{instruction}', flush=True)
    if code:
        print(command(code), flush=True)


# 打印指定阶段标题、终端编号和启动命令。
def show_stage(stage, *, heading=''):
    print(f'{heading}终端 {TERMINALS[stage]} · {stage.upper()} {TITLES[stage]}', flush=True)
    print(command(f'python3 tools/demo.py {stage}'), flush=True)


# 独立运行时提示退出旧阶段并重启。
def restart_stage(stage, instruction):
    if not stage_session():
        print('退出当前阶段后启动下一项。', flush=True)
        show_stage(stage)
