# B1 V4 扩充训练及跨排列测试

为了检查贴边仪器箱漏检，本次增加 300 张 Gazebo 自动标注图。各组均使用同一场地尺寸、相机和纹理，远排物资顺序有变化。未测试任意平移、旋转箱子或实物。下表的 seed 指物资排列。

| 用途 | 图片 | 标注 | 仪器箱 | 其中贴边 | 来源 |
|---|---:|---:|---:|---:|---|
| 训练 | 600 | 1050 | 292 | 237 | V3 训练 360 张加 seed 20 近远排各 120 张 |
| 选择权重 | 80 | 127 | 35 | 20 | 原验证集 |
| 回归检查 | 40 | 68 | 18 | 13 | V3 留出集 |
| 新排列测试 | 60 | 105 | 26 | 20 | seed 50 远排，每类主目标 15 张 |

780 张图共 1350 个框。按解码像素检查无完全重复。新增训练图中 48 张要求至少一个仪器箱标注框距图像边缘不超过对应边长的 0.2%。这包含只露出一小部分的目标。所有移动机器人采集图像的代码仅在数据集生成时运行，未接入自主驾驶。

V4 从 V3 最佳权重继续微调 16 轮，输入 640，batch 16，AdamW 初始学习率 0.0002。训练轮数和学习率也有变化，差异不能单独归因于数据规模。比较时固定置信度 0.35、跨类 NMS、同类 IoU ≥ 0.5 一对一匹配。耗时从内存中的单张图像到检测框回传 CPU，不含仿真、通信和控制。

## 复现

**首次克隆后仅复评已提交 V4 权重**：可直接按照 [B1 提交材料的数据恢复说明](../../materials/B1/README.md#restore)执行 `python3 tools/restore_b1_datasets.py`，从 V5 数据包原样恢复 780 张 V4 图像与标签，无需重新采集或合并旧数据。随后用 `~/.venvs/ros-yolo/bin/python tools/compare_b1_selection.py --data datasets/cargo_v4 --models v4 --output runs/v4_recheck` 在视觉环境中复评；完整选型复评见 [选型记录](../b1_selection/README.md#离线复现)。

以下保留原 V4 训练过程的历史复现说明，需要额外准备相应 V3 训练结果。

在工作区加载 ROS 环境，准备好 V3 数据和权重。原始采集目录按近远排分别命名 train 和 val，合并时 seed 20 的两排均用于训练，seed 50 仅作测试。成品包 data.yaml 默认 test 指向新排列，旧测试另放在 images/regression 和 labels/regression。

```bash
# 已有原始采集目录时跳过解压。重新采集可用 python3 tools/collect_b1_v4.py
tar -xzf training_records/b1_v4/layouts.tar.gz -C datasets
~/.venvs/ros-yolo/bin/python tools/prepare_b1_v4.py
bash tools/train_b1_v4.sh
for split in val regression test; do
  ~/.venvs/ros-yolo/bin/python tools/benchmark_b1.py runs/detect/b1_v{3,4}/weights/best.pt \
    --data datasets/cargo_v4 --split "$split" --output "runs/v4_$split.csv"
done
```

重复训练时按实际输出目录调整权重路径。成品数据包解压后可直接指定其中的 data.yaml，无需重复合并。

## 结果与建议

V4 原验证集 Ultralytics 指标为精确率 99.3%、召回率 96.8%、mAP50 98.8%、mAP50-95 95.8%。以下使用固定 0.35 阈值，各组数字为命中数和误检数，最后两列仅针对新排列。

| 配置 | 验证 127 框 | 回归 68 框 | 新排列 105 框 | 仪器命中 / 26 | 中位耗时 ms |
|---|---|---|---|---:|---:|
| V3 640 | 117 / 10 | 63 / 3 | 91 / 12 | 19 | 4.45 |
| V4 640 | 124 / 3 | 65 / 1 | 94 / 10 | 20 | 4.56 |
| V3 800 | 116 / 13 | 64 / 2 | 89 / 13 | 19 | 4.79 |
| V4 800 | 124 / 5 | 63 / 5 | 96 / 10 | 22 | 4.87 |

V4 640 在三组图片中均比 V3 640 多命中且误检更少，建议先实测。800 在新排列多检出两个仪器箱，但旧测试集误检增多。新排列 V4 640 剩余 11 次漏检均为贴边目标。还需用动态画面复核连续定位、误锁与对准成功率。

```bash
python3 tools/b1.py 3 --model src/training_vision/models/b1_v4.pt --imgsz 640 --confidence 0.35
```
