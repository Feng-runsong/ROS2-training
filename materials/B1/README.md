# B1 视觉方向提交材料

- [V5 数据集（1356 张图及 YOLO 标签）](cargo-v5-dataset.zip)
- [V5n 训练记录与盲测指标](../../training_records/b1_v5/README.md)
- [V5n 最终权重](../../src/training_vision/models/b1_v5n.pt)
- [模型选型报告](selection/README.md)
- `experiments/`：各候选方案的训练配置与权重；训练配置中的本机工作区路径已改为相对路径，训练参数未修改。原始逐轮指标保存在 `training_records/b1_selection/` 和 `training_records/b1_v5/`。

<a id="restore"></a>
## 数据恢复与复现（首次克隆）

在仓库根目录执行。先按[根 README 的 B1 视觉环境](../../README.md#b1-视觉环境)准备依赖；数据恢复本身仅需系统 Python 3。

```bash
python3 tools/restore_b1_datasets.py
sha256sum -c training_records/b1_v5/model.sha256
sha256sum -c training_records/b1_v5/weights.sha256
sha256sum -c training_records/b1_selection/candidate_weights.sha256
```

恢复脚本从提交的 V5 ZIP 解出 1356 张图，根据逐图 `manifest.csv` 中的 `source=V4` 精确恢复旧版 780 张图及对应 YOLO 标签。输出为 `datasets/cargo_v5/` 和 `datasets/cargo_v4/`，不覆盖已有数据集；如已有目录与清单不同，使用 `--output` 指定新的父目录，并在评测命令中对应调整 `--data`。V5 等预算再训练使用默认 `datasets/` 路径。

| 目的 | 入口 | 是否需要重新训练 |
| --- | --- | --- |
| 正式仿真演示 | [B1 默认 V5n 演示](../../README.md#b1-正式演示与-3-号仪器箱实测) | 否，不需要恢复数据 |
| 复评五种初始检测方案 | [选型离线复现](../../training_records/b1_selection/README.md#离线复现) | 否 |
| 复评 V4、V5n、V5s 与控制组 | [V5 数据与复现](../../training_records/b1_v5/README.md#数据与复现) | 否 |
| 重新训练 V5 候选 | [V5 等预算再训练](../../training_records/b1_v5/README.md#重新训练-v5-候选) | 是，原实验为 NVIDIA CUDA GPU |

候选权重实际位于 `materials/B1/experiments/`，离线评测直接使用这些文件，不需要恢复历史的 `runs/detect/` 目录。训练配置中 `runs/detect/` 表示当时的训练输入/输出位置；运行训练脚本会创建新实验并生成对应配置，不覆盖已提交权重。选型再训练需要自备三份通用预训练权重（参见选型记录）。V5 的 YOLO11s 再训练需要按其说明恢复起始候选权重。

数据、模型与结果仅在给定仿真场地测试，未验证真实环境泛化。
