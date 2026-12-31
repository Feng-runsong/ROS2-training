#!/usr/bin/env bash
# 【文件职责】V3 扩充数据微调训练
# 【调用时机】prepare_b1_v3.py 生成 cargo_v3 且已有 V2 best.pt 后运行。
# 【输入与输出】V2 权重起步，20 轮 AdamW，输出 b1_v3。
set -eu
cd "$(dirname "$0")/.."
export YOLO_OFFLINE=true
exec ~/.venvs/ros-yolo/bin/yolo detect train model=runs/detect/b1_v2/weights/best.pt \
  data="$PWD/datasets/cargo_v3/data.yaml" epochs=20 imgsz=640 batch=16 device=0 workers=2 \
  seed=7 project="$PWD/runs/detect" name=b1_v3 optimizer=AdamW lr0=0.0003 warmup_epochs=1 \
  hsv_h=0 hsv_s=0.35 hsv_v=0.3 fliplr=0 degrees=6 translate=0.12 scale=0.3 \
  perspective=0.0001 mosaic=0.25 close_mosaic=5 amp=False
