"""Merge new Gazebo training frames, preserving validation and reserved test images."""
from hashlib import sha256
from pathlib import Path
import shutil

import cv2
import yaml


def prepare():
    base = Path('datasets/cargo')
    wide = Path('datasets/wide')
    dest = Path('datasets/cargo_v3').resolve()
    config = yaml.safe_load((base / 'data.yaml').read_text())
    if config['names'] != yaml.safe_load((wide / 'data.yaml').read_text())['names']:
        raise ValueError('Incompatible categories')
    merge(dest, config, [
        (base, 'train', 'train', 240), (wide, 'train', 'train', 120),
        (base, 'val', 'val', 80), (wide, 'val', 'test', 40)
    ])


def merge(dest, config, groups):
    seen = {}
    pairs = []
    for root, split, output, expected in groups:
        if yaml.safe_load((root / 'data.yaml').read_text())['names'] != config['names']:
            raise ValueError(f'Incompatible categories in {root}')
        files = sorted((root / 'images' / split).glob('*.jpg'))
        if len(files) != expected:
            raise ValueError(f'{root}/{split}: expected {expected}, got {len(files)}')
        boxes = 0
        for image in files:
            pixels = cv2.imread(str(image))
            key = sha256(pixels.tobytes()).digest()
            if key in seen:
                raise ValueError(f'Duplicate: {image} and {seen[key]}')
            seen[key] = image
            label = root / 'labels' / split / (image.stem + '.txt')
            lines = label.read_text().splitlines()
            if not lines:
                raise ValueError(f'Expected a target in {label}')
            for line in lines:
                cls, x, y, w, h = map(float, line.split())
                if not (cls in range(4) and w > 0 and h > 0 and
                        abs(x-.5)+w/2 <= .500002 and abs(y-.5)+h/2 <= .500002):
                    raise ValueError(f'{label}: {line}')
                boxes += 1
            for path, folder in [(image, 'images'), (label, 'labels')]:
                pairs.append((path, dest / folder / output / (root.name + '_' + split + '_' + path.name)))
        print(root, output, len(files), boxes)
    dest.mkdir()
    for path, target in pairs:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    config.update(path=str(dest), train='images/train', val='images/val', test='images/test')
    (dest / 'data.yaml').write_text(yaml.safe_dump(config))


if __name__ == '__main__':
    prepare()
