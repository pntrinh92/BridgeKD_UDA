import argparse
import json
from collections import defaultdict
from pathlib import Path

import mmcv
import numpy as np

MINORITY = {
    'fence': 4,
    'rider': 12,
    'train': 16,
    'motorcycle': 17,
}


def resolve_val_dirs(root):
    root = Path(root)
    val = root / 'leftImg8bit' / 'val'
    gt_val = root / 'gtFine' / 'val'
    if val.exists():
        return val, gt_val
    val = root / 'leftImg8bit_trainvaltest' / 'leftImg8bit' / 'val'
    return val, gt_val


def gt_path_for(rel, gt_val):
    stem = rel.name.replace('_leftImg8bit.png', '')
    return gt_val / rel.parent / f'{stem}_gtFine_labelTrainIds.png'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cityscapes-root', default='data/cityscapes')
    parser.add_argument('--min-pixels', type=int, default=800)
    parser.add_argument('--top-k', type=int, default=30)
    parser.add_argument('--out-json', default='export/minority_gt_candidates.json')
    args = parser.parse_args()

    val_dir, gt_val = resolve_val_dirs(args.cityscapes_root)
    by_class = defaultdict(list)
    for img_path in sorted(val_dir.rglob('*_leftImg8bit.png')):
        rel = img_path.relative_to(val_dir)
        gt = mmcv.imread(str(gt_path_for(rel, gt_val)), flag='unchanged')
        for name, cid in MINORITY.items():
            px = int((gt == cid).sum())
            if px >= args.min_pixels:
                by_class[name].append({
                    'rel': rel.as_posix(),
                    'city': rel.parent.name,
                    'class': name,
                    'gt_pixels': px,
                })

    ranked = {}
    for name, items in by_class.items():
        ranked[name] = sorted(items, key=lambda x: -x['gt_pixels'])[:args.top_k]

    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ranked, indent=2))
    print(f'saved {out.resolve()}')
    for name, items in ranked.items():
        print(f'{name}: {len(items)} candidates')
        for it in items[:5]:
            print(f"  {it['rel']} ({it['gt_pixels']} px)")


if __name__ == '__main__':
    main()
