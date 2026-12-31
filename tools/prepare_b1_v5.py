# 【文件职责】把 V4 原数据和三种独立布局的新数据汇总成 V5；承担训练前数据质检。
# 【调用时机】collect_b1_v5.py 采集后、train_b1_v5.py 训练前运行。
# 【输入与输出】检查逐图时间配对、YOLO 标签、类别/边界、贴边和空背景条件及跨集合像素唯一性；输出 cargo_v5、统计及清单。
"""校验逐帧同步、YOLO 标签和跨集合像素唯一性，原子生成 V5 数据集。"""
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import yaml


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'datasets/cargo_v4'
RAW = ROOT/'datasets/b1_v5_capture'
DEST = ROOT/'datasets/cargo_v5'
OLD_SPLITS = {'train': 600, 'val': 80, 'regression': 40, 'test': 60}
SCENES = {37: ('train', 232, 24), 83: ('train', 232, 24), 61: ('blind', 112, 16)}


# 按旧 V4 划分和新增布局收集样本源，关联对应元数据。
def samples():
    for split, expected in OLD_SPLITS.items():
        folder = BASE/'images'/split
        files = sorted(folder.glob('*.jpg'))
        if len(files) != expected:
            raise ValueError(f'旧集合大小异常 {split}')
        for path in files:
            yield split, path, BASE/'labels'/split/path.with_suffix('.txt').name, {}, 'V4'
    for seed, (split, expected, backgrounds) in SCENES.items():
        folder = RAW/str(seed)
        metas = sorted((folder/'samples').glob('*.json'))
        if int((folder/'complete').read_text()) != expected or len(metas) != expected:
            raise ValueError(f'采集不完整 {seed}')
        empty = 0
        for record in metas:
            meta = json.loads(record.read_text())
            if meta['seed'] != seed or not 0 <= meta['sync_seconds'] <= .035:
                raise ValueError(f'场景编号或时间戳异常 {record}')
            empty += meta['kind'] == 'background'
            yield split, folder/'images'/record.with_suffix('.jpg').name, \
                folder/'labels'/record.with_suffix('.txt').name, meta, str(seed)
        if empty != backgrounds:
            raise ValueError(f'空背景数量不匹配 {seed}')


# 检查 YOLO 标签的类别、范围和所需贴边/空背景条件，返回类别计数与贴边信息。
def checked_labels(path, meta, names):
    lines = path.read_text().splitlines()
    if meta and (meta['labels'] != len(lines) or (not lines) != (meta['kind'] == 'background')):
        raise ValueError(f'标注数量不一致 {path}')
    if not lines and not meta:
        raise ValueError(f'旧数据缺少标注 {path}')
    classes, edges = [], []
    for line in lines:
        label, *coords = line.split()
        cls = int(label)
        x,y,w,h = map(float, coords)
        if cls not in names or not all(map(math.isfinite, (x,y,w,h))) or min(w,h) <= 0:
            raise ValueError(f'无效框 {path} {line}')
        reach = max(abs(x-.5)+w/2, abs(y-.5)+h/2)
        if reach > .500002:
            raise ValueError(f'框越界 {path} {line}')
        classes.append(names[cls])
        if reach >= .498:
            edges.append(names[cls])
    if meta and meta['kind'] != 'background':
        pool = edges if meta['kind']=='edge' else classes
        if meta['target'] not in pool:
            raise ValueError(f'目标与标注不一致 {path}')
    return classes, edges


# 按集合建立临时数据目录，逐项校验/复制并记录统计，校验无误再完成新数据集。
def main():
    if DEST.exists():
        raise FileExistsError(DEST)
    names = yaml.safe_load((BASE/'data.yaml').read_text())['names']
    seen, summary = {}, {}
    with tempfile.TemporaryDirectory(dir=DEST.parent, prefix='.v5-build-') as tmp:
        staging = Path(tmp)/'cargo_v5'
        staging.mkdir()
        with (staging/'manifest.csv').open('w', newline='') as stream:
            writer = csv.writer(stream, lineterminator='\n')
            writer.writerow(('split','image','source','kind','target','box_count','edge_boxes','pixel_sha256'))
            for split, image, label, meta, source in samples():
                raw = cv2.imread(str(image))
                if raw is None or raw.shape != (360,640,3):
                    raise ValueError(f'无法读取 640×360 图像 {image}')
                key = sha256(raw.tobytes()).hexdigest()
                if key in seen:
                    raise ValueError(f'重复图像 {image} 与 {seen[key]}')
                seen[key] = str(image)
                classes, edges = checked_labels(label, meta, names)
                count = summary.setdefault(split,Counter())
                count.update(images=1, boxes=len(classes), edge_boxes=len(edges), backgrounds=int(not classes))
                count.update(classes)
                for kind, src in [('images',image), ('labels',label)]:
                    dest = staging/kind/split/src.name
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    if dest.exists():
                        raise FileExistsError(dest)
                    shutil.copyfile(src,dest)
                writer.writerow((split, image.name, source, meta.get('kind',''), meta.get('target',''),
                                 len(classes), len(edges), key))
        # 保留原 test 的含义。blind 是新增布局，独立评分。
        cfg = dict(train='images/train',val='images/val',test='images/test',names=names)
        (staging/'data.yaml').write_text(yaml.safe_dump(cfg))
        (staging/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        staging.rename(DEST)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
