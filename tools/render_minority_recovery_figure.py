import argparse
import json
import subprocess
import sys
from pathlib import Path

import mmcv
import numpy as np
import torch

from mmseg.apis import init_segmentor, inference_segmentor
from mmseg.core.evaluation.metrics import intersect_and_union
from mmseg.datasets import CityscapesDataset

MINORITY_IDS = {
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
    return val, gt_val


def gt_path_for(rel, gt_val):
    stem = rel.name.replace('_leftImg8bit.png', '')
    return gt_val / rel.parent / f'{stem}_gtFine_labelTrainIds.png'


def per_class_iou(pred, gt):
    inter, union, _, _ = intersect_and_union(
        pred, gt, NUM_CLASSES, IGNORE_INDEX)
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


def score_scenes(scenes, val_dir, gt_val, baseline, bridge):
    for scene in scenes:
        rel = Path(scene['rel'])
        img_path = val_dir / rel
        gt_map = mmcv.imread(str(gt_path_for(rel, gt_val)), flag='unchanged').astype(np.uint8)
        cid = MINORITY_IDS[scene['class']]
        base_pred = inference_segmentor(baseline, str(img_path))[0]
        if isinstance(base_pred, list):
            base_pred = base_pred[0]
        bridge_pred = inference_segmentor(bridge, str(img_path))[0]
        if isinstance(bridge_pred, list):
            bridge_pred = bridge_pred[0]
        base_pred = np.asarray(base_pred, dtype=np.uint8)
        bridge_pred = np.asarray(bridge_pred, dtype=np.uint8)
        bi = per_class_iou(base_pred, gt_map)[cid]
        bri = per_class_iou(bridge_pred, gt_map)[cid]
        scene['baseline_iou'] = float(bi) if not np.isnan(bi) else 0.0
        scene['bridge_iou'] = float(bri) if not np.isnan(bri) else 0.0
        scene['gain'] = scene['bridge_iou'] - scene['baseline_iou']
        print(
            f"{scene['rel']} [{scene['class']}] "
            f"base={scene['baseline_iou']:.3f} bridge={scene['bridge_iou']:.3f} "
            f"gain={scene['gain']:.3f}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenes-json',
                        default='export/minority_recovery_scenes_curated.json')
    parser.add_argument('--cityscapes-root', default='data/cityscapes')
    parser.add_argument('--baseline-config',
                        default='configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py')
    parser.add_argument('--baseline-checkpoint',
                        default='export/clean_ckpts/baseline_mitb0_model_only.pth')
    parser.add_argument('--bridge-checkpoint',
                        default='export/clean_ckpts/bridgekd_mitb0_model_only.pth')
    parser.add_argument('--bridge-preds-dir',
                        default='work_dirs/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency_a2ec4/preds')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--score-only', action='store_true')
    parser.add_argument('--out-json',
                        default='export/minority_recovery_scenes_scored.json')
    parser.add_argument('--out-figure',
                        default='export/qualitative_minority_recovery.png')
    parser.add_argument('--dpi', type=int, default=200)
    args = parser.parse_args()

    scenes_path = Path(args.scenes_json)
    scenes = json.loads(scenes_path.read_text())
    val_dir, gt_val = resolve_val_dirs(args.cityscapes_root)

    bridge_cfg = (
        'work_dirs/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_'
        'inconsistency_a2ec4/'
        '.gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency_a2ec4.test.py'
    )

    print('Loading baseline...', flush=True)
    baseline = load_model(args.baseline_config, args.baseline_checkpoint, args.device)
    print('Loading BridgeKD...', flush=True)
    bridge = load_model(bridge_cfg, args.bridge_checkpoint, args.device)
    score_scenes(scenes, val_dir, gt_val, baseline, bridge)

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(scenes, indent=2))
    print(f'saved scores {out_json.resolve()}', flush=True)

    if args.score_only:
        return

    del baseline, bridge
    if args.device.startswith('cuda'):
        torch.cuda.empty_cache()

    tmp_preds = Path('export/tmp_baseline_preds_for_minority')
    tmp_preds.mkdir(parents=True, exist_ok=True)
    baseline_vis = load_model(args.baseline_config, args.baseline_checkpoint, args.device)
    for scene in scenes:
        rel = Path(scene['rel'])
        img_path = val_dir / rel
        img_bgr = mmcv.imread(str(img_path))
        pred = inference_segmentor(baseline_vis, str(img_path))
        vis = baseline_vis.show_result(img_bgr, pred, show=False, opacity=1.0)
        out = tmp_preds / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        mmcv.imwrite(vis, str(out))
    del baseline_vis

    cmd = [
        sys.executable,
        'tools/generate_qualitative_comparison.py',
        '--bridge-preds-dir', args.bridge_preds_dir,
        '--baseline-preds-dir', str(tmp_preds),
        '--scenes-json', str(out_json),
        '--out', args.out_figure,
        '--dpi', str(args.dpi),
    ]
    env = dict(**dict(__import__('os').environ))
    env['PYTHONPATH'] = '.'
    subprocess.check_call(cmd, cwd=Path(__file__).resolve().parents[1], env=env)
    print(f'saved figure {Path(args.out_figure).resolve()}', flush=True)


if __name__ == '__main__':
    main()
