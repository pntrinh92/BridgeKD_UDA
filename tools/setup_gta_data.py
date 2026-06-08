import argparse
import zipfile
from pathlib import Path


def extract_zips(gta_dir):
    gta_dir = Path(gta_dir)
    for zpath in sorted(gta_dir.glob('*.zip')):
        if zpath.stat().st_size < 1024:
            print(f'skip empty: {zpath.name}')
            continue
        print(f'extract: {zpath.name}')
        try:
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(gta_dir)
        except zipfile.BadZipFile:
            print(f'skip corrupt zip: {zpath.name}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--gta-dir',
        default='data/gta',
        help='Directory containing GTA zip archives')
    parser.add_argument(
        '--convert-labels',
        action='store_true',
        help='Run label TrainIds conversion after extract')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    gta_dir = root / args.gta_dir
    extract_zips(gta_dir)
    images = gta_dir / 'images'
    labels = gta_dir / 'labels'
    print(f'images: {len(list(images.glob("*.png"))) if images.exists() else 0}')
    print(f'labels: {len(list(labels.glob("*.png"))) if labels.exists() else 0}')
    if args.convert_labels and labels.exists():
        import subprocess
        import sys
        cmd = [
            sys.executable,
            str(root / 'tools' / 'convert_datasets' / 'gta.py'),
            str(gta_dir),
            '--gt-dir',
            'labels',
            '-o',
            str(gta_dir),
        ]
        print('run:', ' '.join(cmd))
        subprocess.check_call(cmd, cwd=str(root))


if __name__ == '__main__':
    main()
