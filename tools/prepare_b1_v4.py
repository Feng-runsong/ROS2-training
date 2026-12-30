"""Build V4 with a new test layout. Keep V3 test for regression only."""
from pathlib import Path

import yaml

from prepare_b1_v3 import merge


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
