# 【文件职责】从仓库保留的早期 YOLO 压缩包恢复原始 cargo 训练数据集。
# 【调用时机】需要重复初期训练时执行；test_project.py 也使用 restore 检查打包数据。
# 【输入与输出】输入目标路径、历史 tar.gz 与 data.yaml；将旧数据恢复到指定目录、重写数据路径，保护已有目录。
"""Restore the bundled YOLO dataset without overwriting a previous collection."""
import argparse
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / 'training_records/yolo11n'


# 先检查目标不存在，再安全解包到临时目录并将结果安装到目标位置。
def restore(destination):
    destination = destination.absolute()
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'{destination} already exists. Use --output with a new path.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((RECORDS / 'data.yaml').read_text())
    with TemporaryDirectory(dir=destination.parent) as stage:
        folder = Path(stage) / 'cargo'
        with tarfile.open(RECORDS / 'cargo_dataset.tar.gz') as archive:
            archive.extractall(folder, filter='data')
        for split, expected in [('train', 240), ('val', 80)]:
            images = {p.stem for p in (folder / 'images' / split).glob('*.jpg')}
            labels = {p.stem for p in (folder / 'labels' / split).glob('*.txt')}
            if images != labels or len(images) != expected:
                raise ValueError(f'Invalid image/label pairs in {split}')
            print(f'{split}: {len(images)} pairs')
        config['path'] = str(destination.resolve())
        (folder / 'data.yaml').write_text(yaml.safe_dump(config, allow_unicode=True))
        folder.rename(destination)
    print(f'Dataset ready: {destination / "data.yaml"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'datasets/cargo')
    try:
        restore(parser.parse_args().output.expanduser())
    except FileExistsError as exc:
        parser.error(str(exc))
