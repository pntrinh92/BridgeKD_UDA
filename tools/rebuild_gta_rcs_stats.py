import argparse
import json
from pathlib import Path


def rebuild(gta_dir):
    gta_dir = Path(gta_dir)
    images = {p.stem for p in (gta_dir / 'images').glob('*.png')}

    with open(gta_dir / 'sample_class_stats.json') as f:
        stats = json.load(f)

    filtered = []
    for entry in stats:
        fname = entry.get('file', '')
        stem = Path(fname).name.replace('_labelTrainIds.png', '')
        if stem in images:
            filtered.append(entry)

    sample_class_stats_dict = {}
    for entry in filtered:
        e = dict(entry)
        f = e.pop('file')
        sample_class_stats_dict[f] = e

    samples_with_class = {}
    for file, cls_stats in sample_class_stats_dict.items():
        for c, n in cls_stats.items():
            samples_with_class.setdefault(c, []).append((file, n))

    with open(gta_dir / 'sample_class_stats.json', 'w') as f:
        json.dump(filtered, f, indent=2)
    with open(gta_dir / 'sample_class_stats_dict.json', 'w') as f:
        json.dump(sample_class_stats_dict, f, indent=2)
    with open(gta_dir / 'samples_with_class.json', 'w') as f:
        json.dump(samples_with_class, f, indent=2)

    print(f'paired samples: {len(filtered)} (was {len(stats)})')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gta-dir', default='data/gta')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    rebuild(root / args.gta_dir)


if __name__ == '__main__':
    main()
