# 【文件职责】从已提交的 V5 数据包恢复 V5 全量数据及其中原样保留的 V4 数据。
# 【调用时机】首次克隆后需要离线评测或重新训练 B1 模型时执行；现场演示不需要。
# 【输入与输出】读取 cargo-v5-dataset.zip 与 manifest.csv；生成 datasets/cargo_v5、cargo_v4。
# 只使用 Python 标准库，不启动 ROS、Gazebo 或训练，不覆盖现有数据集。
"""恢复提交版 B1 数据集，依据 manifest 的 source=V4 精确还原旧数据。"""
import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'materials/B1/cargo-v5-dataset.zip'
V5_COUNTS = dict(train=1064, val=80, regression=40, test=60, blind=112)
V4_COUNTS = dict(train=600, val=80, regression=40, test=60)


def expected_pairs(rows, counts):
    """从清单得到各集合的精确图名，并拒绝重复项或错误划分。"""
    pairs = {(row['split'], row['image']) for row in rows}
    if len(pairs) != len(rows) or Counter(s for s, _ in pairs) != counts:
        raise ValueError('清单图片数量或划分不符合提交记录')
    if any(Path(name).name != name or Path(name).suffix != '.jpg' for _, name in pairs):
        raise ValueError('清单图名不合法')
    return pairs


def check_dataset(folder, pairs):
    images = {(p.parent.name, p.name) for p in (folder/'images').glob('*/*.jpg')}
    labels = {(p.parent.name, p.stem + '.jpg') for p in (folder/'labels').glob('*/*.txt')}
    if not (folder/'data.yaml').is_file() or images != pairs or labels != pairs:
        raise ValueError(f'{folder} 数据不完整或与提交版清单不同；请保留原目录并指定新 --output')


def restore(output):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with ZipFile(ARCHIVE) as archive:
        rows = list(csv.DictReader(io.StringIO(archive.read('cargo_v5/manifest.csv').decode())))
        all_pairs = expected_pairs(rows, V5_COUNTS)
        old_pairs = expected_pairs([r for r in rows if r['source'] == 'V4'], V4_COUNTS)
        v5, v4 = output/'cargo_v5', output/'cargo_v4'
        # 已有目录只检查清单，不覆盖。新目录先在临时位置完整构建并检查。
        for folder, pairs in ((v5, all_pairs), (v4, old_pairs)):
            if folder.exists():
                check_dataset(folder, pairs)
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            staging = Path(temporary)
            if not v5.exists():
                archive.extractall(staging)
                check_dataset(staging/'cargo_v5', all_pairs)
            if not v4.exists():
                old = staging/'cargo_v4'
                for split, name in sorted(old_pairs):
                    for kind, filename in (('images', name), ('labels', Path(name).stem + '.txt')):
                        dest = old/kind/split/filename
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(f'cargo_v5/{kind}/{split}/{filename}') as source, dest.open('wb') as target:
                            shutil.copyfileobj(source, target)
                # 使用本机绝对路径，兼容旧版训练脚本对 path 字段的替换。
                config = archive.read('cargo_v5/data.yaml').decode()
                (old/'data.yaml').write_text(
                    f'path: {json.dumps(str(v4), ensure_ascii=False)}\n' + config, encoding='utf-8')
                check_dataset(old, old_pairs)
            for folder in (v5, v4):
                new = staging/folder.name
                if new.exists():
                    if folder.exists():
                        raise FileExistsError(folder)
                    new.rename(folder)
    print(f'V5：{len(all_pairs)} 张图；V4：{len(old_pairs)} 张图，图像与标签一一对应。')
    print(f'数据目录：{output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'datasets',
                        help='数据集父目录（默认仓库 datasets/），已有目录不覆盖')
    restore(parser.parse_args().output)
