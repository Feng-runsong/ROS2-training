# B1 视觉方向提交材料

- [V5 数据集（1356 张图及 YOLO 标签）](cargo-v5-dataset.zip)
- [V5n 训练记录与盲测指标](../../training_records/b1_v5/README.md)
- [V5n 最终权重](../../src/training_vision/models/b1_v5n.pt)
- [模型选型报告](selection/README.md)
- `experiments/`：各候选方案的训练配置与权重；训练配置中的本机工作区路径已改为相对路径，训练参数未修改。原始逐轮指标保存在 `training_records/b1_selection/` 和 `training_records/b1_v5/`。

## 数据恢复与复现

在仓库根目录执行：

```bash
mkdir -p datasets
unzip materials/B1/cargo-v5-dataset.zip -d datasets
sha256sum -c training_records/b1_v5/model.sha256
```

选型实验配置中的 `pretrained/` 指通用预训练权重所在目录，需按选型记录准备。

如需复现旧布局与等训练预算控制组，按 [V4 数据恢复](../../training_records/b1_v4/README.md) 准备 `datasets/cargo_v4`；复现 YOLO11s 微调时将 `experiments/b1_selection/yolo11s/weights/best.pt` 恢复到原脚本期望的 `runs/detect/b1_selection/yolo11s/weights/best.pt`（不覆盖已有实验）。完整训练方法见上述各阶段记录。数据、模型与结果仅在给定仿真场地测试，未验证真实环境泛化。

