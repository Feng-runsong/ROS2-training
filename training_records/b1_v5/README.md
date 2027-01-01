# B1 V5 数据扩充与检测器复测

**2026-12-29 演示更新**　3 号仪器箱通过动态对准和停车后六帧复核，正式演示采用 V5n，V4 留作备用。下文保留选型时的离线指标与候选权重命令。[正式演示操作与实测结果](../../README.md#b1-正式演示与-3-号仪器箱实测) · [本轮 ROS 日志](gazebo_station3.log)

**建议优先用 YOLO11n V5 做下一轮动态对准。** 在本次独立布局的 167 个标注上，V5n 命中 158 个，误检 18 个。现役 V4 命中 135 个，误检 69 个。单图检测中位耗时从 4.43 ms 变为 4.58 ms。V5s 在这批图上的 mAP50–95 略高，在原 seed 50 的 60 张图上误检更少，值得保留为备选。

**新数据的贡献可以用等预算对照解释。** 相同起始权重和训练步数下，只重复旧图的 YOLO11n 命中 138 个，误检 71 个。换成新增画面后，V5n 多命中 20 个，少 53 个误检。逐图看“误检数 + 漏检数”，112 帧中有 34 帧减少、4 帧增加、74 帧持平。

V5n 的贴边漏检从现役 V4 的 32 个降到 9 个。工具箱命中从 24/44 升至 39/44，仪器箱从 38/45 升至 43/45。16 张空背景中仍有 4 张各产生 1 个误检。盲测只有一个新布局，这些是静态图检测成绩。连续六帧复核、动态误锁和抓取前自主对准仍需由操作者实测。

## 新布局盲测 · 112 张，167 个物资

| 模型 | 命中 | 误检 | 贴边漏检 / 145 | F1 | mAP50–95 | 空背景误报帧 / 16 | 单图 P50 / P95（ms） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 现役 YOLO11n V4 | 135/167 | 69 | 32 | 72.8% | 63.5% | 11 | 4.43 / 4.83 |
| YOLO11n · 仅重复旧图 | 138/167 | 71 | 29 | 73.4% | 68.9% | 11 | 4.5 / 4.96 |
| YOLO11n V5 · 扩充 | 158/167 | 18 | 9 | 92.1% | 90.9% | 4 | 4.58 / 4.98 |
| 上一轮 YOLO11s | 128/167 | 84 | 39 | 67.5% | 58.4% | 10 | 4.96 / 5.22 |
| YOLO11s V5 · 扩充 | 155/167 | 19 | 12 | 90.9% | 91.7% | 5 | 4.88 / 5.14 |

## 原有场景复测

| 模型 | 旧回归命中 / 68 | 误检 | F1 | seed 50 命中 / 105 | 误检 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 现役 YOLO11n V4 | 65 | 1 | 97.0% | 94 | 10 | 90.0% |
| YOLO11n · 仅重复旧图 | 67 | 0 | 99.3% | 97 | 7 | 92.8% |
| YOLO11n V5 · 扩充 | 68 | 1 | 99.3% | 98 | 6 | 93.8% |
| 上一轮 YOLO11s | 66 | 1 | 97.8% | 95 | 7 | 91.8% |
| YOLO11s V5 · 扩充 | 66 | 0 | 98.5% | 98 | 3 | 95.1% |

[完整逐类指标](metrics.csv) · [逐图配对结果](per_image.csv) · [按帧统计改善和退化](paired.csv)


## 新数据来自哪里

本次用三个独立的无界面 Gazebo 场景采集了 **576 张新的 RGB 原图**。两个布局（seed 37、83）各提供 232 张训练图。第三个布局（seed 61）单独提供 112 张盲测图。每个布局单独设置八个物资箱的平移和朝向，平移扰动范围为每轴 ±8.5 cm，箱体偏航范围为 ±0.65 rad。每次移动相机后等待仿真稳定，再配对彩色图和标注。576 张入选图像的两条消息时间戳逐帧相同。

| 集合 | 用途 | 图片 | 标注框 | 贴边框 | 空背景 |
| --- | --- | ---: | ---: | ---: | ---: |
| train | 600 张原训练图加 464 张新图 | 1,064 | 1,856 | 1,544 | 48 |
| val | 原验证集，选择权重 | 80 | 127 | 74 | 0 |
| regression | 原 40 张回归集 | 40 | 68 | 54 | 0 |
| test | 原 seed 50 新排列集 | 60 | 105 | 84 | 0 |
| blind | 本次独立采集的 seed 61 布局 | 112 | 167 | 145 | 16 |
| **合计** | | **1,356** | **2,323** | **1,901** | **64** |

新训练图中专门采了 192 张指定类别贴边的画面，另有 224 张常规采样和 48 张空背景。空背景须满足同步原始标注中四类物资均未出现。所有图像尺寸均为 640 × 360。逐图校验了解码像素唯一性、标签类别、边界及目标采样条件；原有 780 张图及标签与 V4 逐文件字节相同。新数据仍使用同一套 Gazebo 箱体纹理和照明，实物泛化须另做实验。

![新增训练画面与同步标注](samples.jpg)

## 怎样比较

主对照从同一个现役 YOLO11n V4 权重开始。旧数据组将 600 张原训练图各使用一次，再重复其中 464 张；新数据组使用 600 张原图和 464 张新图。两组每轮均有 1,064 个样本槽、133 个小批次，同为 14 轮、batch 8、输入 640、seed 7、AdamW 初始学习率 0.00025、FP32。两组使用相同的数据增强和原验证集选择 best.pt。这样可以比较同样训练预算下，用新画面替代重复旧画面的效果。

同时从上一轮的 YOLO11s 候选权重开始，在扩充集上使用相同配置微调。它与旧 YOLO11s 的差异同时包含新数据和继续训练的作用。两种架构均以置信度 0.35、跨类 NMS、同类 IoU ≥ 0.5 一对一匹配验收。贴边框指距任一图边不超过该边长 0.2% 的标注。F1 按所有类别合计的命中、误检、漏检计算。mAP50–95 为 Ultralytics 在 IoU 0.50 至 0.95 上的综合检测指标。P50/P95 计时从内存 BGR 图到检测框回传 CPU，每组预热 10 次，计时不含 Gazebo、ROS 和车辆控制。

## 数据与复现

数据包根目录为 `cargo_v5/`，含全部原图、YOLO 标签、数据配置、逐图 manifest、采集位姿与场景布局。默认 `test` 对应原来的 60 张，新增盲测通过 `--splits blind` 指定。

**首次克隆后在仓库根目录恢复两版数据**（V4 的 780 张旧图全部包含在 V5 中）：

```bash
python3 tools/restore_b1_datasets.py
sha256sum -c training_records/b1_v5/model.sha256
sha256sum -c training_records/b1_v5/weights.sha256
sha256sum -c training_records/b1_selection/candidate_weights.sha256
```

### 复评已有权重（无需重新训练）

先完成[视觉环境安装](../../README.md#b1-视觉环境)。以下命令直接使用提交的权重，对旧回归集、新排列测试集和新增盲测集复评，并输出逐图结果。输出目录必须是未创建的新目录；CPU 机器可使用 `--device cpu`，检测耗时与原 GPU 结果不可直接比较。

```bash
~/.venvs/ros-yolo/bin/python tools/compare_b1_selection.py \
  --data datasets/cargo_v5 --splits regression test blind --per-image \
  --runs materials/B1/experiments/b1_selection --models v4 yolo11s \
  --weights control_n=materials/B1/experiments/b1_v5/control_n/weights/best.pt \
            v5n=materials/B1/experiments/b1_v5/expanded_n/weights/best.pt \
            v5s=materials/B1/experiments/b1_v5/expanded_s/weights/best.pt \
  --output runs/b1_v5_recheck
```

### 重新训练 V5 候选

采集入口为 `tools/collect_b1_v5.py`，合并与数据检查入口为 `tools/prepare_b1_v5.py`。使用已提交数据复训时不需要再采集。三组训练均依赖 `datasets/cargo_v4/data.yaml`，因此即使只训练扩充组，也需先恢复两版数据。脚本按原 NVIDIA GPU 环境执行（CUDA 设备 0），使用已安装的 `~/.venvs/ros-yolo/bin/yolo`。

```bash
# 在仓库根目录；已恢复数据时此步骤只检查，不覆盖。
python3 tools/restore_b1_datasets.py

# 仅 expanded_s 需要这一份旧 YOLO11s 起始权重；不覆盖已有实验。
mkdir -p runs/detect/b1_selection/yolo11s/weights
cp -n materials/B1/experiments/b1_selection/yolo11s/weights/best.pt \
  runs/detect/b1_selection/yolo11s/weights/best.pt
# 按需要分别运行一组，已有同名训练结果时脚本拒绝覆盖。
~/.venvs/ros-yolo/bin/python tools/train_b1_v5.py control_n
~/.venvs/ros-yolo/bin/python tools/train_b1_v5.py expanded_n
# 校验 YOLO11s 起始权重相同后才执行 expanded_s。
cmp materials/B1/experiments/b1_selection/yolo11s/weights/best.pt \
  runs/detect/b1_selection/yolo11s/weights/best.pt && \
  ~/.venvs/ros-yolo/bin/python tools/train_b1_v5.py expanded_s
```

`cmp` 若有差异，不应覆盖原实验；先检查起始权重。新训练结果保存在 `runs/detect/b1_v5/` 下的同名目录，`expanded_n` 对应正式 V5n 方案；不会自动替换提交的演示权重。重新训练受硬件和软件等因素影响，不能承诺逐位复现权重或相同耗时。

## 手动验证 V5n

**B1 阶段终端** 在上一套仿真完全退出后执行，选与 V4 对照相同的工位。模型路径显式指定已提交的 V5n 正式权重，无需重新训练。

```bash
cd /path/to/ROS2-training &&
source /opt/ros/jazzy/setup.bash &&
source install/setup.bash &&
python3 tools/b1.py --model src/training_vision/models/b1_v5n.pt --imgsz 640 --confidence 0.35 --guide
```

当前 `--guide` 在同一终端提供驾驶和对准菜单。三号工位的操作与本次六帧结果见[正式演示说明](../../README.md#b1-正式演示与-3-号仪器箱实测)。V4 对照场次将模型路径换为 `src/training_vision/models/b1_v4.pt`。
