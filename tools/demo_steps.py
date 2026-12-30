"""演示阶段、终端编号和可复制的 Bash 命令。"""
import os
from pathlib import Path
from shlex import quote


ROOT = Path(__file__).resolve().parents[1]
ENV = f'cd {quote(str(ROOT))} && source /opt/ros/jazzy/setup.bash && source install/setup.bash'
TERMINALS = {'a2': 1, 'a3': 2, 'a4': 3, 'b1': 4}
TITLES = {'a2': '底盘驾驶', 'a3': '四关节轨迹', 'a4': '定点抓取', 'b1': '自主视觉对准'}


def command(code):
    return f'{ENV} && {code}'


def stage_session():
    return os.environ.get('TRAINING_DEMO_STAGE') in TERMINALS


def next_step(terminal, instruction, code=None):
    # 单终端入口自行显示下一项；独立脚本仍可打印完整命令。
    if stage_session():
        return
    print(f'【下一步 · 终端 {terminal}】{instruction}', flush=True)
    if code:
        print(command(code), flush=True)


def show_stage(stage, *, heading=''):
    print(f'{heading}终端 {TERMINALS[stage]} · {stage.upper()} {TITLES[stage]}', flush=True)
    print(command(f'python3 tools/demo.py {stage}'), flush=True)


def restart_stage(stage, instruction):
    if not stage_session():
        print('退出当前阶段后启动下一项。', flush=True)
        show_stage(stage)
