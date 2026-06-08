import argparse
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mmcv
import numpy as np
import torch

from mmseg.apis import init_segmentor, inference_segmentor
from mmseg.datasets import CityscapesDataset


def resolve_cityscapes_root(root):
    root = Path(root)
    val = root / 'leftImg8bit' / 'val'
    if val.exists():
        return root, val, root / 'gtFine' / 'val'
    alt = root / 'leftImg8bit_trainvaltest' / 'leftImg8bit' / 'val'
    if alt.exists():
        base = root / 'leftImg8bit_trainvaltest'
        return base, alt, root / 'gtFine' / 'val'
    raise FileNotFoundError(f'Cityscapes val not found under {root}')


def rel_from_img_path(img_path, val_dir):
    return Path(img_path).resolve().relative_to(val_dir.resolve())


def gt_path_for(rel, gt_val):
    stem = rel.name.replace('_leftImg8bit.png', '')
    return gt_val / rel.parent / f'{stem}_gtFine_labelTrainIds.png'


def pred_overlay_path(preds_dir, rel):
    return Path(preds_dir) / rel


def colorize_gt(gt_map, palette):
    from PIL import Image
    palette_arr = np.array(palette, dtype=np.uint8)
    out = Image.fromarray(gt_map.astype(np.uint8)).convert('P')
    out.putpalette(palette_arr.flatten().tolist())
    return np.array(out.convert('RGB'))[:, :, ::-1]


def load_baseline_overlay(baseline_model, img_path, img_bgr):
    pred = inference_segmentor(baseline_model, str(img_path))
    return baseline_model.show_result(img_bgr, pred, show=False, opacity=1.0)


def build_rows(val_dir, gt_val, rel_paths, baseline_preds_dir, bridge_preds_dir,
               baseline_model, palette):
    rows = []
    for rel in rel_paths:
        rel = Path(rel)
        img_path = val_dir / rel
        img_bgr = mmcv.imread(str(img_path))
        gt_map = mmcv.imread(str(gt_path_for(rel, gt_val)), flag='unchanged').astype(np.uint8)
        vis_gt = colorize_gt(gt_map, palette)

        if baseline_preds_dir:
            vis_base = mmcv.imread(str(pred_overlay_path(baseline_preds_dir, rel)))
        else:
            vis_base = load_baseline_overlay(baseline_model, img_path, img_bgr)

        vis_bridge = mmcv.imread(str(pred_overlay_path(bridge_preds_dir, rel)))
        rows.append((rel.as_posix(), img_bgr, vis_base, vis_bridge, vis_gt))
    return rows


def save_figure(rows, out_path, dpi, row_labels=None):
    cols = ['Input', 'Self-training baseline', 'BridgeKD-UDA', 'Ground truth']
    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(18, 4.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for r, (name, img, base, bridge, gt) in enumerate(rows):
        panels = [
            mmcv.bgr2rgb(img),
            mmcv.bgr2rgb(base),
            mmcv.bgr2rgb(bridge),
            mmcv.bgr2rgb(gt),
        ]
        for c, arr in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(arr)
            ax.axis('off')
            if r == 0:
                ax.set_title(cols[c], fontsize=14)
        label = name
        if row_labels and r < len(row_labels):
            label = f"{row_labels[r]}\n{name}"
        axes[r, 0].text(
            0.01, 0.02, label, transform=axes[r, 0].transAxes,
            fontsize=9, color='white',
            bbox=dict(facecolor='black', alpha=0.45, pad=2))
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def parse_images_arg(images):
    if not images:
        return None
    return [Path(x) for x in images]


def main():
    parser = argparse.ArgumentParser(
        description='Build qualitative comparison grid on Cityscapes val.')
    parser.add_argument('--cityscapes-root', default='data/cityscapes')
    parser.add_argument('--bridge-preds-dir', required=True,
                        help='tools.test --show-dir output for BridgeKD-UDA')
    parser.add_argument('--baseline-preds-dir', default=None,
                        help='tools.test --show-dir output for baseline (preferred)')
    parser.add_argument('--baseline-config',
                        default='configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py')
    parser.add_argument('--baseline-checkpoint', default=None,
                        help='Used only if --baseline-preds-dir is not set')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--images', nargs='*', default=None,
                        help='Relative paths under leftImg8bit/val, e.g. frankfurt/...')
    parser.add_argument('--num-rows', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', default='export/qualitative_cityscapes_val.png')
    parser.add_argument('--dpi', type=int, default=200)
    parser.add_argument('--scenes-json', default=None,
                        help='JSON list of {rel, class} for minority-focused rows')
    args = parser.parse_args()

    _, val_dir, gt_val = resolve_cityscapes_root(args.cityscapes_root)
    bridge_preds_dir = Path(args.bridge_preds_dir)

    row_labels = None
    rel_paths = parse_images_arg(args.images)
    if args.scenes_json:
        scenes = json.loads(Path(args.scenes_json).read_text())
        rel_paths = [Path(s['rel']) for s in scenes]
        row_labels = [
            f"GT: {s.get('class', '?')}" + (
                f" | base IoU={s['baseline_iou']:.2f} bridge={s['bridge_iou']:.2f}"
                if 'baseline_iou' in s and 'bridge_iou' in s else '')
            for s in scenes
        ]
    elif rel_paths is None:
        bridge_available = {
            p.relative_to(val_dir)
            for p in val_dir.rglob('*_leftImg8bit.png')
            if pred_overlay_path(bridge_preds_dir, p.relative_to(val_dir)).exists()
        }
        if args.baseline_preds_dir:
            baseline_preds_dir = Path(args.baseline_preds_dir)
            bridge_available = {
                rel for rel in bridge_available
                if pred_overlay_path(baseline_preds_dir, rel).exists()
            }
        candidates = sorted(bridge_available)
        if not candidates:
            raise FileNotFoundError('No images with required prediction overlays found.')
        rng = random.Random(args.seed)
        rel_paths = rng.sample(candidates, min(args.num_rows, len(candidates)))

    baseline_model = None
    if args.baseline_preds_dir is None:
        if args.baseline_checkpoint is None:
            raise ValueError('Provide --baseline-preds-dir or --baseline-checkpoint')
        baseline_model = init_segmentor(
            args.baseline_config,
            args.baseline_checkpoint,
            device=args.device,
            classes=CityscapesDataset.CLASSES,
            palette=CityscapesDataset.PALETTE,
            revise_checkpoint=[(r'^module\.', ''), (r'^model\.', '')],
        )
    else:
        baseline_preds_dir = Path(args.baseline_preds_dir)
        for rel in rel_paths:
            p = pred_overlay_path(baseline_preds_dir, rel)
            if not p.exists():
                raise FileNotFoundError(f'Missing baseline pred overlay: {p}')

    palette = CityscapesDataset.PALETTE
    rows = build_rows(
        val_dir, gt_val, rel_paths,
        args.baseline_preds_dir, bridge_preds_dir,
        baseline_model, palette)
    save_figure(rows, args.out, args.dpi, row_labels=row_labels)
    print(f'saved {Path(args.out).resolve()}')
    print('rows:')
    for rel, *_ in rows:
        print(f'  - {rel}')


if __name__ == '__main__':
  main()
