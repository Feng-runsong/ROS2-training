"""Collect two separate layouts with isolated ROS and Gazebo transport."""
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid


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
