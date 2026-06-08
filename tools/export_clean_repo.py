import argparse
import fnmatch
import os
import zipfile
from pathlib import Path

DEFAULT_EXCLUDES = [
    '__pycache__',
    '.git',
    '.idea',
    '.vscode',
    'data/gta',
    'data/cityscapes',
    'data/synthia',
    'data/acdc',
    'data/dark_zurich',
    'work_dirs',
    'configs/generated',
    'export',
    'pymp-*',
    'pretrained/hf_mit-b0',
    '.jobs',
]

DEFAULT_GLOBS = [
    '*.pyc',
    '*.pyo',
    '*.pth',
    '*.pt',
    '*.ckpt',
    '*.zip',
    '*.tar',
    '*.tar.gz',
    '*.log',
    '*.log.json',
    '*.swp',
    '.DS_Store',
]


def should_exclude(rel_path, exclude_dirs, exclude_globs):
    parts = Path(rel_path).parts
    if any(part.startswith('pymp-') for part in parts):
        return True
    for pattern in exclude_dirs:
        pattern_parts = Path(pattern).parts
        if len(parts) >= len(pattern_parts) and parts[:len(pattern_parts)] == pattern_parts:
            return True
    name = Path(rel_path).name
    for pattern in exclude_globs:
        if fnmatch.fnmatch(name, pattern):
            return True
    return False


def collect_files(root, exclude_dirs, exclude_globs):
    root = Path(root).resolve()
    files = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = Path(dirpath).relative_to(root)
        dirnames[:] = [
            d for d in dirnames
            if not should_exclude(str(rel_dir / d), exclude_dirs, exclude_globs)
        ]
        for filename in filenames:
            rel_path = rel_dir / filename
            if should_exclude(str(rel_path), exclude_dirs, exclude_globs):
                continue
            file_path = root / rel_path
            if not file_path.is_file():
                continue
            files.append(file_path)
    return sorted(files)


def export_zip(source_root, output_zip):
    source_root = Path(source_root).resolve()
    output_zip = Path(output_zip).resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    files = collect_files(source_root, DEFAULT_EXCLUDES, DEFAULT_GLOBS)
    with zipfile.ZipFile(output_zip, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in files:
            arcname = file_path.relative_to(source_root)
            zf.write(file_path, arcname)

    size_mb = output_zip.stat().st_size / (1024 * 1024)
    return len(files), size_mb


def main():
    parser = argparse.ArgumentParser(
        description='Export a lightweight copy of the repo without datasets or checkpoints')
    parser.add_argument(
        '--source',
        default='.',
        help='Project root (default: current directory)')
    parser.add_argument(
        '--output',
        default='export/BridgeKD_UDA_clean.zip',
        help='Output zip path')
    args = parser.parse_args()

    source = Path(args.source).resolve()
    if not (source / 'run_experiments.py').exists():
        raise SystemExit(f'Not a DUDA project root: {source}')

    num_files, size_mb = export_zip(source, args.output)
    print(f'Exported {num_files} files')
    print(f'Output: {Path(args.output).resolve()}')
    print(f'Size: {size_mb:.1f} MB')


if __name__ == '__main__':
    main()
