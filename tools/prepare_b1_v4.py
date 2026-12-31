# 【文件职责】合并 V3 与新增布局数据，形成 V4 训练/验证/测试/回归划分。
# 【调用时机】collect_b1_v4.py 采集完成后执行；为 V4 训练及选型提供数据。
# 【输入与输出】通过 prepare_b1_v3.merge 生成 datasets/cargo_v4，旧测试保留回归，新排列单独测试。
"""Build V4 with a new test layout. Keep V3 test for regression only."""
from pathlib import Path

import yaml

from prepare_b1_v3 import merge


# 读取旧数据配置，组织按划分分组的新旧样本，调用 merge。
def main():
    base = Path('datasets/cargo_v3')
    extra = Path('datasets/layout20')
    holdout = Path('datasets/layout50')
    config = yaml.safe_load((base / 'data.yaml').read_text())
    merge(Path('datasets/cargo_v4').resolve(), config, [
        (base, 'train', 'train', 360),
        (extra, 'train', 'train', 120),
        (extra, 'val', 'train', 120),
        (base, 'val', 'val', 80),
        (base, 'test', 'regression', 40),
        (holdout, 'val', 'test', 60),
    ])


if __name__ == '__main__':
    main()
