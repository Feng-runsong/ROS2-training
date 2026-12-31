#!/usr/bin/env bash
# 【文件职责】V4 新布局扩充微调训练
# 【调用时机】prepare_b1_v4.py 完成且已取得 V3 best.pt 后运行。
# 【输入与输出】V3 权重起步，16 轮 AdamW，输出 b1_v4。
set -eu
cd "$(dirname "$0")/.."
export YOLO_OFFLINE=true
exec ~/.venvs/ros-yolo/bin/yolo detect train model=runs/detect/b1_v3/weights/best.pt \
  data="$PWD/datasets/cargo_v4/data.yaml" epochs=16 imgsz=640 batch=16 device=0 workers=2 \
  seed=7 project="$PWD/runs/detect" name=b1_v4 optimizer=AdamW lr0=0.0002 warmup_epochs=1 \
  hsv_h=0 hsv_s=0.35 hsv_v=0.3 fliplr=0 degrees=6 translate=0.12 scale=0.3 \
  perspective=0.0001 mosaic=0.25 close_mosaic=5 amp=False
