# 【文件职责】比较 HSV、不同 YOLO 架构、现役 V4 和 V5 候选的公平评测入口。
# 【调用时机】在选型训练或 V5 等预算训练结束后执行；历史指标保存在 training_records。
# 【输入与输出】读数据划分、模型权重，复用固定阈值匹配；额外用 Ultralytics 计算 AP，输出逐类 CSV、可选逐图结果与示例。
"""在 B1 已留出的图像上比较 HSV、三种同预算 YOLO 和现役 V4。"""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import shutil

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results
import yaml

from benchmark_b1 import NAMES, evaluate
from hsv_cargo import HsvCargo


ROOT = Path(__file__).resolve().parents[1]
MODELS = ('hsv', 'yolov8n', 'yolo11n', 'yolo11s', 'v4')


# 将传统 HSV 输出包装为与 Ultralytics Results 兼容的格式，复用相同评分流程。
class HsvPredictor:
    """提供与 YOLO 相同的框格式，以复用项目的一对一评分及计时程序。"""

    # 保存 HsvCargo 检测器实例。
    def __init__(self, detector):
        self.detector = detector

    # 把传统检测框转换为 Torch Tensor 与 Results 对象。
    def predict(self, image, **_):
        boxes = torch.from_numpy(self.detector.detect(image))
        return [Results(image, path='', names=dict(enumerate(NAMES)), boxes=boxes)]


# 从指定数据划分读取原图及 YOLO 标注，转成评估框结构。
def read_frames(data, split):
    frames = []
    for path in sorted((data / 'images' / split).glob('*.jpg')):
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f'图像无法解码 {path}')
        label = data / 'labels' / split / f'{path.stem}.txt'
        labels = (torch.tensor(np.loadtxt(label, dtype=np.float32).reshape(-1, 5))
                  if label.stat().st_size else torch.empty((0, 5), dtype=torch.float32))
        frames.append((image, labels))
    if not frames:
        raise ValueError(f'集合没有图片 {data}/{split}')
    return frames


# 调用 Ultralytics 验证器评估 mAP50、mAP50-95（区别于固定 conf 工作点）。
def measure_ap(model, data, split, name, out_dir, device):
    # 单张输入配合矩形预处理，保留与部署相同的尺寸和跨类 NMS。
    config = yaml.safe_load((data / 'data.yaml').read_text())
    # Ultralytics 会为验证标签建立缓存，使用独立副本以便保留原数据目录。
    local = out_dir / 'ap_data'
    if not (local / 'images' / split).exists():
        for kind in ('images', 'labels'):
            shutil.copytree(data / kind / split, local / kind / split)
    config.update(path=str(local), train=str(data / 'images/train'),
                  val=str(data / 'images/val'), test=f'images/{split}')
    spec = out_dir / f'{split}.yaml'
    spec.write_text(yaml.safe_dump(config))
    metrics = model.val(data=str(spec), split='test', imgsz=640, batch=1, device=device,
                        workers=0, conf=.001, iou=.7, agnostic_nms=True, half=False, rect=True,
                        plots=False, save_json=False, verbose=False,
                        project=str(out_dir / 'validators'), name=f'{name}_{split}')
    return float(metrics.box.map50), float(metrics.box.map)


# 解析模型与数据划分，组织评测指标、耗时、原图示例和输出路径。
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/detect/b1_selection')
    parser.add_argument('--data', type=Path, default=ROOT / 'datasets/cargo_v4')
    parser.add_argument('--output', type=Path, required=True, help='使用新的输出目录')
    parser.add_argument('--models', nargs='+', choices=MODELS)
    parser.add_argument('--weights', nargs='+', default=[], metavar='名称=路径',
                        help='评估独立训练的候选权重。可与 --models 同时使用')
    parser.add_argument('--splits', nargs='+', choices=('val', 'regression', 'test', 'blind'),
                        default=('regression', 'test'))
    parser.add_argument('--device', default='0', help='神经网络设备，例如 0 或 cpu')
    parser.add_argument('--example', type=Path, help='另存同一张图上各方案的像素框，供复核')
    parser.add_argument('--per-image', action='store_true', help='另存逐图命中及错误数，用于配对比较')
    args = parser.parse_args()
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=False)
    data = args.data.resolve()
    cv2.setNumThreads(1)
    paths = {name: args.runs / name / 'weights/best.pt' for name in MODELS}
    paths['v4'] = ROOT / 'src/training_vision/models/b1_v4.pt'
    selected = list(args.models or (() if args.weights else MODELS))
    for item in args.weights:
        name, sep, path = item.partition('=')
        if (not sep or not name.isidentifier() or name in paths or not Path(path).is_file()):
            parser.error(f'请给出唯一的候选名称和已有权重路径 {item}')
        paths[name] = Path(path)
        selected.append(name)
    splits = {split: read_frames(data, split) for split in args.splits}
    track_empty = any(not len(labels) for frames in splits.values() for _, labels in frames)
    examples = {}
    example_image = None
    if args.example:
        example_image = cv2.imread(str(args.example))
        if example_image is None:
            parser.error(f'无法解码 {args.example}')
    with ExitStack() as files:
        stream = files.enter_context((out_dir/'metrics.csv').open('w', newline=''))
        writer = csv.writer(stream, lineterminator='\n')
        if args.per_image:
            frame_stream = files.enter_context((out_dir/'per_image.csv').open('w', newline=''))
            frame_writer = csv.writer(frame_stream, lineterminator='\n')
            frame_writer.writerow(('model','split','image','gt','tp','fp','fn','edge_gt','edge_missed'))
        header = ('model,split,images,class,gt,tp,fp,fn,precision,recall,f1,edge_gt,edge_missed,'
                  'p50_ms,p95_ms,map50,map50_95').split(',')
        writer.writerow(header + (['backgrounds','background_fp_frames','background_fp_boxes'] if track_empty else []))
        for name in selected:
            model = HsvPredictor(HsvCargo()) if name == 'hsv' else YOLO(str(paths[name]))
            if name != 'hsv' and tuple(model.names.values()) != NAMES:
                raise ValueError(f'{name} 权重类别顺序不匹配')
            for split, frames in splits.items():
                detail = [] if track_empty or args.per_image else None
                counts, times = evaluate(model, frames, 640, False, args.device, .35, per_frame=detail)
                if args.per_image:
                    images = sorted((data/'images'/split).glob('*.jpg'))
                    frame_writer.writerows((name,split,img.name,*row) for img,row in zip(images,detail,strict=True))
                if track_empty:
                    false_boxes = [row[2] for row in detail if row[0] == 0]
                    background = (len(false_boxes), sum(n>0 for n in false_boxes), sum(false_boxes))
                ap = ('', '') if name == 'hsv' else measure_ap(
                    model, data, split, name, out_dir, args.device)
                for label, row in zip((*NAMES, 'all'), [*counts, counts.sum(0)], strict=True):
                    gt, pred, tp, edge, missed = map(int, row)
                    precision = tp / pred if pred else 0
                    recall = tp / gt if gt else 0
                    f1 = 2 * tp / (gt + pred) if gt + pred else 0
                    extra = background if track_empty and label == 'all' else ('', '', '')
                    writer.writerow([name, split, len(frames), label, gt, tp, pred-tp, gt-tp,
                                     round(precision, 6), round(recall, 6), round(f1, 6), edge, missed,
                                     *times, *(ap if label == 'all' else ('', '')),
                                     *(extra if track_empty else ())])
                stream.flush()
                print(name, split, counts.sum(0), 'P50/P95 ms', times, flush=True)
            if example_image is not None:
                result = model.predict(example_image, imgsz=640, conf=.35, device=args.device,
                                       agnostic_nms=True, half=False, verbose=False)[0]
                examples[name] = result.boxes.data.cpu().tolist()
    if examples:
        (out_dir / 'example.json').write_text(json.dumps(
            {'image': args.example.name, 'xyxy_score_class': examples}, indent=2))


if __name__ == '__main__':
    main()
