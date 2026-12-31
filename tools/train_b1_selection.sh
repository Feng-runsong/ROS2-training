#!/usr/bin/env bash
# 【文件职责】三种 YOLO 架构的同预算选型训练
# 【调用时机】准备 V4 数据和本地通用权重后手动运行（不属于在线运行流程）。
# 【输入与输出】相同训练/验证图、24 epochs、640、batch8、seed7、AdamW；候选权重与逐轮日志各存在独立实验目录。
# 三种检测器使用同一训练预算。从独立目录中的 COCO 权重起步，按原验证集选择 best.pt。
set -euo pipefail
cd "$(dirname "$0")/.."
# 解析给定的本地通用权重目录和新实验输出目录。
weights=$(realpath "${1:?用法：bash tools/train_b1_selection.sh 通用权重目录 [新实验目录]}")
run_dir=$(realpath -m "${2:-runs/detect/b1_selection}")
for model in yolov8n yolo11n yolo11s; do
  test -s "$weights/$model.pt" || { echo "缺少通用权重 $weights/$model.pt" >&2; exit 1; }
done
mkdir -p "$(dirname "$run_dir")"
# 必须创建新目录，避免覆盖以前的实验。
mkdir "$run_dir" || { echo "请指定新的实验目录，保留已有结果。" >&2; exit 1; }
# 不自动下载权重；为实验隔离配置和运行缓存。
export YOLO_OFFLINE=true YOLO_CONFIG_DIR="$run_dir/config" MPLCONFIGDIR="$run_dir/matplotlib"
export TQDM_DISABLE=1
mkdir -p "$run_dir/data/images" "$run_dir/data/labels"
for split in train val; do
  cp -r "datasets/cargo_v4/images/$split" "$run_dir/data/images/$split"
  cp -r "datasets/cargo_v4/labels/$split" "$run_dir/data/labels/$split"
done
# 训练进程只能通过此配置访问训练与验证图片，标签缓存写入独立实验目录。
sed -e "s|^path:.*|path: $run_dir/data|" -e '/^test:/d' datasets/cargo_v4/data.yaml > "$run_dir/data/data.yaml"
sha256sum "$weights"/{yolov8n,yolo11n,yolo11s}.pt > "$run_dir/initial_weights.sha256"
for model in yolov8n yolo11n yolo11s; do
  echo "开始训练 $model，逐轮指标见 $run_dir/$model/results.csv"
  ~/.venvs/ros-yolo/bin/yolo detect train model="$weights/$model.pt" data="$run_dir/data/data.yaml" \
    project="$run_dir" name="$model" epochs=24 imgsz=640 batch=8 device=0 workers=2 seed=7 \
    optimizer=AdamW lr0=0.001 warmup_epochs=2 hsv_h=0 hsv_s=0.35 hsv_v=0.3 fliplr=0 \
    degrees=6 translate=0.12 scale=0.3 perspective=0.0001 mosaic=0.25 close_mosaic=5 \
    amp=False plots=False > "$run_dir/$model.log" 2>&1 || { tail -c 3500 "$run_dir/$model.log"; exit 1; }
  echo "$model 已训练完成。"
done
