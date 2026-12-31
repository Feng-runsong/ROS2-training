# 【文件职责】YOLO 检测基准评测：对同一图像进行推理、同类标注匹配、错误计数与耗时统计。
# 【调用时机】训练后独立调用，compare_b1_selection.py 复用 evaluate。
# 【输入与输出】输入模型、图片与真值框、推理尺寸/阈值/设备；输出各类 TP/FP/FN、P50/P95 耗时及可选逐图记录。
"""Compare B1 detectors on identical frames with deployed NMS and IoU >= 0.5."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.metrics import box_iou

NAMES = ('food', 'tool', 'instrument', 'medicine')


# 先预热推理；对各帧执行部署 NMS 和置信度设置、以同类 IoU>=0.5 匹配标注，汇总检测结果和计时。
def evaluate(model, frames, size, half, device, confidence, *, per_frame=None):
    options = dict(imgsz=size, device=device, half=half, conf=confidence,
                   agnostic_nms=True, verbose=False)
    for _ in range(10):
        model.predict(frames[0][0], **options)
    counts = np.zeros((4, 5), dtype=int)
    times = []
    for image, labels in frames:
        start = perf_counter()
        boxes = model.predict(image, **options)[0].boxes.cpu()
        times.append(1000 * (perf_counter() - start))
        truth = xywh2xyxy(labels[:, 1:])
        edge = ((truth[:, :2] <= 0.002) | (truth[:, 2:] >= 0.998)).any(1)
        matched = torch.zeros(len(labels), dtype=torch.bool)
        overlaps = box_iou(boxes.xyxyn, truth)
        for i in boxes.conf.argsort(descending=True):
            cls = int(boxes.cls[i])
            counts[cls, 1] += 1
            candidates = (labels[:, 0] == cls) & ~matched
            if candidates.any():
                score, index = overlaps[i].masked_fill(~candidates, -1).max(0)
                if score >= 0.5:
                    matched[index] = True
        for cls, hit, border in zip(labels[:, 0].int(), matched, edge):
            counts[cls, 0] += 1
            counts[cls, 2] += int(hit)
            counts[cls, 3] += int(border)
            counts[cls, 4] += int(border and not hit)
        if per_frame is not None:
            tp = int(matched.sum())
            per_frame.append((len(labels), tp, len(boxes)-tp, len(labels)-tp,
                              int(edge.sum()), int((edge & ~matched).sum())))
    return counts, np.percentile(times, [50, 95]).round(2)


# 解析权重、数据集和工作点参数，读取图片并输出 CSV 评测。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('weights', nargs='+', type=Path)
    parser.add_argument('--split', choices=['val', 'test', 'regression'], default='val')
    parser.add_argument('--data', type=Path, default=Path('datasets/cargo'))
    parser.add_argument('--output', type=Path, default=Path('runs/b1_compare.csv'))
    parser.add_argument('--confidence', type=float, nargs='+', default=[0.35])
    args = parser.parse_args()
    frames = []
    for path in sorted((args.data / 'images' / args.split).glob('*.jpg')):
        label = args.data / 'labels' / args.split / (path.stem + '.txt')
        frames.append((cv2.imread(str(path)), torch.tensor(
            np.loadtxt(label, dtype=np.float32).reshape(-1, 5))))
    if not frames:
        parser.error('No evaluation images')
    cuda = torch.cuda.is_available()
    print(len(frames), torch.cuda.get_device_name() if cuda else 'CPU')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow('weights,size,half,confidence,class,gt,pred,tp,edge_gt,edge_missed,p50_ms,p95_ms'.split(','))
        for path in args.weights:
            for size, half in [(640, False), (512, False), (416, False), (800, False)] + ([(640, True)] if cuda else []):
                for confidence in args.confidence:
                    model = YOLO(str(path))
                    assert tuple(model.names.values()) == NAMES
                    counts, ms = evaluate(model, frames, size, half, '0' if cuda else 'cpu', confidence)
                    for name, row in zip((*NAMES, 'all'), [*counts, counts.sum(0)]):
                        writer.writerow([path, size, half, confidence, name, *row, *ms])
                    print(path, size, half, confidence, counts.sum(0), ms, flush=True)


if __name__ == '__main__':
    main()
