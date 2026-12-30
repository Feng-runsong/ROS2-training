#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export YOLO_OFFLINE=true
exec ~/.venvs/ros-yolo/bin/yolo detect train model="${1:?请指定本地 yolo11n.pt}" data="$PWD/datasets/cargo/data.yaml" \
  epochs=60 imgsz=640 batch=16 device=0 workers=2 seed=7 project="$PWD/runs/detect" name=b1_v2 \
  hsv_h=0 hsv_s=0.35 hsv_v=0.3 fliplr=0 degrees=10 translate=0.15 scale=0.4 perspective=0.0002 mosaic=0.7 amp=False
