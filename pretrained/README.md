# Pretrained weights

Model checkpoints and ImageNet backbone weights are not tracked in git.

## MiT ImageNet weights (required before training)

Place files in this directory:

```text
pretrained/
├── mit_b0.pth
├── mit_b1.pth
├── mit_b2.pth
├── mit_b4.pth
└── mit_b5.pth
```

Download options:

- SegFormer official [Google Drive / OneDrive](https://github.com/NVlabs/SegFormer#training)
- Direct wget example:

```bash
cd pretrained
wget https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b0.pth
wget https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b1.pth
wget https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b2.pth
wget https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b4.pth
wget https://github.com/qubvel-org/segmentation_models.pytorch/releases/download/v0.0.2/mit_b5.pth
```

Only the backbones used by your experiment are strictly required (`mit_b5` for teacher, plus the student size you train).

## BridgeKD_UDA checkpoints (optional, for evaluation)

Official BridgeKD_UDA MiT-B0 checkpoint: see the [BridgeKD_UDA README](../README.md) for Google Drive link.

Your own training outputs are saved under `work_dirs/` and are also excluded from git.

---

## Train baseline (no knowledge distillation)

Baseline configs train a single model end-to-end without the two-stage KD pipeline.

### Prerequisites

1. Weights in `pretrained/` (see above).
2. Datasets prepared under `data/` — follow [data/README.md](../data/README.md).

### Baseline configs

| Config | Backbone | Notes |
|--------|----------|-------|
| `configs/duda/gtaHR2csHR_mic_hrda_s0.py` | MiT-B5 | Full-size teacher baseline |
| `configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py` | MiT-B0 | Lightweight student baseline |

### Run training

```bash
# MiT-B5 baseline (teacher size)
python run_experiments.py --config configs/duda/gtaHR2csHR_mic_hrda_s0.py

# MiT-B0 baseline (student size, no KD)
python run_experiments.py --config configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py
```

Outputs are saved to `work_dirs/local-basic/<run_name>/`.

### Evaluation after training

```bash
bash test.sh work_dirs/<experiment_folder>
```
