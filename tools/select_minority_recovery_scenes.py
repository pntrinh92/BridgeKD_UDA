import argparse
import json
from collections import defaultdict
from pathlib import Path

import mmcv
import numpy as np
import torch

from mmseg.apis import init_segmentor, inference_segmentor
from mmseg.core.evaluation.metrics import intersect_and_union
from mmseg.datasets import CityscapesDataset

MINORITY = {
    'fence': 4,
    'rider': 12,
    'train': 16,
    'motorcycle': 17,
}
NUM_CLASSES = 19
IGNORE_INDEX = 255


def resolve_val_dirs(root):
    root = Path(root)
    val = root / 'leftImg8bit' / 'val'
    gt_val = root / 'gtFine' / 'val'
    if val.exists():
        return val, gt_val
    val = root / 'leftImg8bit_trainvaltest' / 'leftImg8bit' / 'val'
    if val.exists():
        return val, gt_val
    raise FileNotFoundError(f'Cityscapes val not found under {root}')


def gt_path_for(rel, gt_val):
    stem = rel.name.replace('_leftImg8bit.png', '')
    return gt_val / rel.parent / f'{stem}_gtFine_labelTrainIds.png'


def per_class_iou(pred, gt, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX):
    inter, union, _, _ = intersect_and_union(
        pred, gt, num_classes, ignore_index)
    iou = inter.float() / union.float()
    iou[union == 0] = float('nan')
    return iou.numpy()


def load_model(config, checkpoint, device):
    return init_segmentor(
        config,
        checkpoint,
        device=device,
        classes=CityscapesDataset.CLASSES,
        palette=CityscapesDataset.PALETTE,
        revise_checkpoint=[(r'^module\.', ''), (r'^model\.', '')],
    )


def infer_label_map(model, img_path):
    result = inference_segmentor(model, str(img_path))
    pred = result[0]
    if isinstance(pred, list):
        pred = pred[0]
    return np.asarray(pred, dtype=np.uint8)


def score_image(rel, gt_map, base_iou, bridge_iou, min_pixels, min_gain, max_base_iou):
    city = rel.parent.name
    records = []
    for name, cid in MINORITY.items():
        gt_px = int((gt_map == cid).sum())
        if gt_px < min_pixels:
            continue
        bi = base_iou[cid]
        bri = bridge_iou[cid]
        if np.isnan(bi) or np.isnan(bri):
            continue
        gain = bri - bi
        if bri < 0.35:
            continue
        if bi > max_base_iou:
            continue
        if gain < min_gain:
            continue
        records.append({
            'rel': rel.as_posix(),
            'city': city,
            'class': name,
            'class_id': int(cid),
            'gt_pixels': gt_px,
            'baseline_iou': float(bi),
            'bridge_iou': float(bri),
            'gain': float(gain),
            'score': float(gain * np.sqrt(gt_px)),
        })
    return records


def select_diverse(candidates, num_scenes):
    by_class = defaultdict(list)
    for rec in sorted(candidates, key=lambda x: -x['score']):
        by_class[rec['class']].append(rec)

    chosen = []
    used_rels = set()
    class_order = ['train', 'rider', 'motorcycle', 'fence']
    for cls in class_order:
        for rec in by_class.get(cls, []):
            if rec['rel'] in used_rels:
                continue
            if any(c['rel'] == rec['rel'] for c in chosen):
                continue
            chosen.append(rec)
            used_rels.add(rec['rel'])
            if len(chosen) >= num_scenes:
                return chosen

    cities_used = {c['city'] for c in chosen}
    for rec in sorted(candidates, key=lambda x: -x['score']):
        if len(chosen) >= num_scenes:
            break
        if rec['rel'] in used_rels:
            continue
        if rec['city'] in cities_used and len(chosen) >= 2:
            continue
        chosen.append(rec)
        used_rels.add(rec['rel'])
        cities_used.add(rec['city'])

    for rec in sorted(candidates, key=lambda x: -x['score']):
        if len(chosen) >= num_scenes:
            break
        if rec['rel'] not in used_rels:
            chosen.append(rec)
            used_rels.add(rec['rel'])
    return chosen[:num_scenes]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cityscapes-root', default='data/cityscapes')
    parser.add_argument('--baseline-config',
                        default='configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py')
    parser.add_argument('--baseline-checkpoint', required=True)
    parser.add_argument('--bridge-config', default=None,
                        help='Defaults to work_dir test config if omitted')
    parser.add_argument('--bridge-checkpoint', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--min-pixels', type=int, default=400)
    parser.add_argument('--min-gain', type=float, default=0.20)
    parser.add_argument('--max-baseline-iou', type=float, default=0.25)
    parser.add_argument('--num-scenes', type=int, default=5)
    parser.add_argument('--max-images', type=int, default=0,
                        help='0 = all val images')
    parser.add_argument('--candidates-json', default=None,
                        help='JSON from mine_minority_scenes_gt.py (top-k per class)')
    parser.add_argument('--out-json',
                        default='export/minority_recovery_scenes.json')
    args = parser.parse_args()

    val_dir, gt_val = resolve_val_dirs(args.cityscapes_root)
    if args.candidates_json:
        data = json.loads(Path(args.candidates_json).read_text())
        rels = set()
        for items in data.values():
            for item in items:
                rels.add(item['rel'])
        images = [val_dir / r for r in sorted(rels)]
    else:
        images = sorted(val_dir.rglob('*_leftImg8bit.png'))
        if args.max_images > 0:
            images = images[:args.max_images]

    bridge_cfg = args.bridge_config
    if bridge_cfg is None:
        bridge_cfg = (
            'work_dirs/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_'
            'inconsistency_a2ec4/'
            '.gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency_a2ec4.test.py'
        )

    bridge_cache = {}
    print('Pass 1/2: BridgeKD-UDA inference...', flush=True)
    bridge = load_model(bridge_cfg, args.bridge_checkpoint, args.device)
    for i, img_path in enumerate(images):
        rel = img_path.relative_to(val_dir)
        gt_map = mmcv.imread(str(gt_path_for(rel, gt_val)), flag='unchanged').astype(np.uint8)
        bridge_pred = infer_label_map(bridge, img_path)
        bridge_cache[rel.as_posix()] = (gt_map, per_class_iou(bridge_pred, gt_map))
        if (i + 1) % 25 == 0:
            print(f'  bridge {i + 1}/{len(images)}', flush=True)
    del bridge
    torch.cuda.empty_cache()

    print('Pass 2/2: baseline inference...', flush=True)
    baseline = load_model(args.baseline_config, args.baseline_checkpoint, args.device)
    all_records = []
    for i, img_path in enumerate(images):
        rel = img_path.relative_to(val_dir)
        gt_map, bridge_iou = bridge_cache[rel.as_posix()]
        base_pred = infer_label_map(baseline, img_path)
        base_iou = per_class_iou(base_pred, gt_map)
        recs = score_image(
            rel, gt_map, base_iou, bridge_iou,
            args.min_pixels, args.min_gain, args.max_baseline_iou)
        all_records.extend(recs)
        if (i + 1) % 25 == 0:
            print(f'  baseline {i + 1}/{len(images)}', flush=True)
    del baseline
    torch.cuda.empty_cache()

    selected = select_diverse(all_records, args.num_scenes)
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'num_candidates': len(all_records),
        'selected': selected,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f'Candidates: {len(all_records)}', flush=True)
    print(f'Saved: {out_path.resolve()}', flush=True)
    for rec in selected:
        print(
            f"  {rec['rel']} | {rec['class']} | "
            f"base={rec['baseline_iou']:.3f} bridge={rec['bridge_iou']:.3f} "
            f"gain={rec['gain']:.3f}",
            flush=True,
        )


if __name__ == '__main__':
    main()
