import argparse
import json
import re
from pathlib import Path

NUM_CLASSES = 19
CLASS_NAMES = [
    'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
    'traffic light', 'traffic sign', 'vegetation', 'terrain', 'sky',
    'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle',
    'bicycle',
]
INCONSISTENCY_PREFIX = 'kd.target.decode.inconsistency_teacher.'
NUM_PREFIX = 'kd.target.decode.num_teacher.'


def parse_log_json(path, last_n=None):
    records = []
    with open(path, 'r') as handle:
        for line_no, line in enumerate(handle, start=1):
            if line_no == 1:
                continue
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if f'{INCONSISTENCY_PREFIX}0' not in record:
                continue
            records.append(record)
    if not records:
        raise ValueError(f'No inconsistency metrics found in {path}')
    if last_n is not None:
        records = records[-last_n:]
    return records


def parse_text_log(path, last_n=None):
    pattern = re.compile(
        r'kd\.target\.decode\.inconsistency_teacher\.(\d+):\s*([0-9.eE+-]+)')
    records = []
    current = {}
    with open(path, 'r') as handle:
        for line in handle:
            for match in pattern.finditer(line):
                current[int(match.group(1))] = float(match.group(2))
            if len(current) == NUM_CLASSES:
                records.append({
                    f'{INCONSISTENCY_PREFIX}{idx}': current[idx]
                    for idx in range(NUM_CLASSES)
                })
                current = {}
    if not records:
        raise ValueError(f'No inconsistency metrics found in {path}')
    if last_n is not None:
        records = records[-last_n:]
    return records


def load_records(path, last_n=None):
    path = Path(path)
    if path.suffix == '.json':
        return parse_log_json(path, last_n=last_n)
    return parse_text_log(path, last_n=last_n)


def aggregate(records, weighted=True):
    raw = [0.0] * NUM_CLASSES
    if weighted:
        counts = [0.0] * NUM_CLASSES
        for record in records:
            for cls_id in range(NUM_CLASSES):
                value = record.get(f'{INCONSISTENCY_PREFIX}{cls_id}')
                weight = record.get(f'{NUM_PREFIX}{cls_id}', 1.0)
                if value is None:
                    continue
                raw[cls_id] += value * weight
                counts[cls_id] += weight
        for cls_id in range(NUM_CLASSES):
            if counts[cls_id] > 0:
                raw[cls_id] /= counts[cls_id]
    else:
        for cls_id in range(NUM_CLASSES):
            values = [
                record[f'{INCONSISTENCY_PREFIX}{cls_id}']
                for record in records
                if f'{INCONSISTENCY_PREFIX}{cls_id}' in record
            ]
            raw[cls_id] = sum(values) / len(values)
    return raw


def normalize(raw):
    total = sum(raw)
    if total <= 0:
        raise ValueError('Total inconsistency is zero; cannot normalize.')
    return [NUM_CLASSES * value / total for value in raw]


def format_tensor(values):
    body = ','.join(f'{value:.9f}' for value in values)
    return f'torch.tensor([{body}], requires_grad=False, device=dev)'


def main():
    parser = argparse.ArgumentParser(
        description='Compute class-wise teacher-student inconsistency from s2 KD logs.')
    parser.add_argument(
        'log_file',
        nargs='?',
        default='',
        help='Path to *.log.json or *.log from gtaHR2csHR_mic_hrda_s2_kd_mitb0 training.')
    parser.add_argument(
        '--last-n',
        type=int,
        default=None,
        help='Average only over the last N logged iterations.')
    parser.add_argument(
        '--unweighted',
        action='store_true',
        help='Use simple mean instead of num_teacher-weighted mean.')
    args = parser.parse_args()

    if args.log_file:
        log_path = Path(args.log_file)
    else:
        candidates = sorted(
            Path('work_dirs').glob('**/gtaHR2csHR_mic_hrda_s2_kd*/*.log.json'),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            raise SystemExit(
                'No log file given and no s2_kd *.log.json found under work_dirs/.')
        log_path = candidates[0]
        print(f'Using latest log: {log_path}')

    records = load_records(log_path, last_n=args.last_n)
    raw = aggregate(records, weighted=not args.unweighted)
    norm = normalize(raw)

    print(f'Log records used: {len(records)}')
    print('\nUnnormalized inconsistency I_c (teacher vs kd student):')
    for cls_id, name in enumerate(CLASS_NAMES):
        print(f'  [{cls_id:2d}] {name:14s} {raw[cls_id]:.6f}')

    print('\nNormalized inconsistency I_c\' = C * I_c / sum(I_c)  (Eq. 11):')
    for cls_id, name in enumerate(CLASS_NAMES):
        print(f'  [{cls_id:2d}] {name:14s} {norm[cls_id]:.9f}')
    print(f'  sum(I_c\') = {sum(norm):.6f}')

    print('\nPaste into mmseg/models/uda/dacs.py (object_loss_weight_gta2cs):')
    print(format_tensor(norm))


if __name__ == '__main__':
    main()
