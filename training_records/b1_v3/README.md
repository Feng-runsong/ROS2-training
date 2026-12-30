# B1 扩充数据与 YOLO11n 微调

从 V2 最佳权重继续训练 20 轮。新增近排训练图 120 张，远排测试图 40 张。采集距离上限从 0.90 m 扩展到 1.16 m，偏航扰动从 ±0.18 rad 提高到 ±0.50 rad。保留原 80 张验证图选权重。训练、验证、测试分别有 360、80、40 张，共 809 个框。按解码像素检查无完全重复。测试沿用同一仿真场地及材质，无法代表实物或任意摆放。

## 离线结果

原验证集 V3 的 Ultralytics mAP50 为 96.6%，mAP50-95 为 93.2%。下表使用车载阈值 0.35、跨类别 NMS、同类 IoU ≥ 0.5 一对一匹配。耗时为新测试集单图检测中位数，不含 ROS 通信、绘图和底盘控制。

| 配置 | 原验证命中 / 127 | 新测试命中 / 68 | 新测试误检 | 新测试仪器 / 18 | 耗时 ms |
|---|---:|---:|---:|---:|---:|
| 原版 640 | 111 | 62 | 5 | 13 | 6.77 |
| V2 640 | 110 | 61 | 5 | 13 | 6.32 |
| V3 640 | 117 | 63 | 3 | 13 | 6.30 |
| 原版 800 | 117 | 62 | 5 | 13 | 7.32 |
| V3 800 | 116 | 64 | 2 | 14 | 7.34 |

建议先对照 V3 640，再试 800。V3 800 的 4 个漏检均为贴边仪器箱。新测试集样本较少，且同时调整了训练参数，不能把变化单独归因于数据量。抓取和抬升仍分开执行。

## 复现

在工作区根目录恢复原 datasets/cargo 后，使用以下命令。已有目录请保留，准备脚本会拒绝覆盖。wide 中的 val 仅作最终 test。V2 权重路径见训练脚本。

```bash
mkdir -p datasets/wide
tar -xzf training_records/b1_v3/wide.tar.gz -C datasets/wide
~/.venvs/ros-yolo/bin/python tools/prepare_b1_v3.py
bash tools/train_b1_v3.sh
for split in val test; do
  ~/.venvs/ros-yolo/bin/python tools/benchmark_b1.py src/training_vision/models/best.pt runs/detect/b1_v{2,3}/weights/best.pt --data datasets/cargo_v3 --split "$split" --output "runs/v3_$split.csv"
done
```

如需重新采集，在独立的标注仿真中运行主 README 的采集命令并使用参数 `--wide --train-per-class 30 --val-per-class 10 --output datasets/wide`，不要与正常演示共用仿真。
