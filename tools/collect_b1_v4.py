# 【文件职责】V4 新布局数据采集调度脚本，保留不同场景种子的样本，用于扩充与测试。
# 【调用时机】准备 V4 数据集阶段运行；不是 B1 在线检测节点。
# 【输入与输出】对每个布局启动隔离的 Gazebo/ROS 进程、调用批量采集并输出 layout 数据目录。
"""Collect two separate layouts with isolated ROS and Gazebo transport."""
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid


# 以指定 seed、近远排与额外样本数启动独立仿真，执行 batch_collect，finally 关闭进程。
def collect(seed, near, far, extra):
    output = Path(f'datasets/layout{seed}')
    if output.exists():
        raise FileExistsError(output)
    env = dict(os.environ, GZ_PARTITION='b1_' + uuid.uuid4().hex, ROS_DOMAIN_ID='84')
    Path('runs').mkdir(exist_ok=True)
    with open(f'runs/layout{seed}.log', 'w') as log:
        sim = subprocess.Popen(['ros2', 'launch', 'training_control', 'control.launch.py',
                                'sensors:=true', 'dataset:=true', 'gui:=false',
                                'spawn:=pickup', f'seed:={seed}'], env=env,
                               stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(7)
            if sim.poll() is not None:
                raise RuntimeError('Gazebo exited early')
            subprocess.run(['python3', 'tools/batch_collect.py', '--wide', '--field-seed', str(seed),
                            '--train-per-class', str(near), '--val-per-class', str(far),
                            '--extra-instrument', str(extra), '--output', str(output)],
                           env=env, check=True)
        finally:
            sim.send_signal(signal.SIGINT)
            sim.wait(timeout=45)


if __name__ == '__main__':
    collect(20, 24, 24, 24)
    collect(50, 0, 15, 0)
