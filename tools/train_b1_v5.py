"""固定 640 输入及训练预算，从现役 V4 或上一轮 YOLO11s 微调。"""
import argparse
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

import yaml


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'runs/detect/b1_v5'
OLD = ROOT/'datasets/cargo_v4'
NEW = ROOT/'datasets/cargo_v5'
SLOTS = 1064


def training_data(control):
    base = OLD if control else NEW
    dest = RUN / ('control_data' if control else 'expanded_data')
    if (dest/'data.yaml').exists():
        if len(list((dest/'images/train').glob('*.jpg'))) != SLOTS:
            raise ValueError(f'已准备的训练集样本数不一致 {dest}')
        return dest/'data.yaml'
    RUN.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RUN) as tmp:
        staging = Path(tmp)/'data'
        for split in ('train', 'val'):
            for kind in ('images','labels'):
                shutil.copytree(base/kind/split, staging/kind/split)
        # 控制组通过重复旧图匹配扩充组的样本槽数、批次数和优化器步数。
        missing = SLOTS-len(list((staging/'images/train').glob('*.jpg')))
        if not 0 <= missing <= 600:
            raise ValueError(f'无法匹配训练预算，待补图数 {missing}')
        originals = sorted((OLD/'images/train').glob('*.jpg'))
        for image in random.Random(7).sample(originals, missing):
            for kind, ext in [('images','.jpg'), ('labels','.txt')]:
                source = OLD/kind/'train'/(image.stem+ext)
                shutil.copyfile(source, staging/kind/'train'/('repeat_'+source.name))
        cfg = dict(path=str(dest),train='images/train',val='images/val',
                   names=yaml.safe_load((OLD/'data.yaml').read_text())['names'])
        (staging/'data.yaml').write_text(yaml.safe_dump(cfg))
        staging.rename(dest)
    return dest/'data.yaml'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=('control_n','expanded_n','expanded_s'))
    args = p.parse_args()
    name = args.experiment
    data = training_data(name == 'control_n')
    checkpoint = (ROOT/'runs/detect/b1_selection/yolo11s/weights/best.pt'
                  if name == 'expanded_s' else ROOT/'src/training_vision/models/b1_v4.pt')
    if not checkpoint.is_file() or (RUN/name).exists():
        raise RuntimeError(f'检查初始权重或已有结果 {checkpoint} / {RUN/name}')
    env = dict(os.environ, YOLO_OFFLINE='true', YOLO_CONFIG_DIR=str(RUN/'config'),
               MPLCONFIGDIR=str(RUN/'mpl'), TQDM_DISABLE='1')
    cli = Path.home()/'.venvs/ros-yolo/bin/yolo'
    with (RUN/f'{name}.log').open('w') as log:
        subprocess.run([str(cli),'detect','train',f'model={checkpoint}',f'data={data}',
                        f'project={RUN}',f'name={name}','epochs=14','imgsz=640','batch=8',
                        'device=0','workers=2','seed=7','optimizer=AdamW','lr0=0.00025',
                        'warmup_epochs=1','hsv_h=0','hsv_s=0.35','hsv_v=0.3','fliplr=0',
                        'degrees=6','translate=0.12','scale=0.3','perspective=0.0001',
                        'mosaic=0.25','close_mosaic=4','amp=False','plots=False'],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(name, '训练完成', flush=True)


if __name__ == '__main__':
    main()
