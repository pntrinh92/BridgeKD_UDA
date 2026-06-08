# BridgeKD UDA

Lightweight unsupervised domain adaptation for semantic segmentation via two-stage knowledge distillation, built on [DUDA](https://github.com/beomseokg/DUDA), [MIC](https://github.com/lhoyer/MIC), [HRDA](https://github.com/lhoyer/HRDA), and [DAFormer](https://github.com/lhoyer/DAFormer).

**Task:** GTA5 → Cityscapes (19-class semantic segmentation)  
**Method:** Teacher (MiT-B5) distills knowledge to lightweight student (MiT-B0/B1/B2/B4) in two stages: KD pre-adaptation + inconsistency-weighted fine-tuning.

Large assets are **not included in git**:
- datasets under `data/`
- training checkpoints under `work_dirs/`
- ImageNet / UDA weights under `pretrained/*.pth`

See [data/README.md](data/README.md) and [pretrained/README.md](pretrained/README.md) for download instructions.

---

## Results (GTA5 → Cityscapes val)

| Model | Backbone | mIoU | Config |
|-------|----------|------|--------|
| BridgeKD UDA (Stage 2) | MiT-B0 | **71.71** | `gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency` |
| BridgeKD UDA (Stage 1) | MiT-B0 | 68.03 | `gtaHR2csHR_mic_hrda_s2_kd_mitb0` |

Pretrained Stage 2 checkpoint available in `pretrained/`:

```bash
bash test.sh work_dirs/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency_a2ec4
```

---

## 1. Environment

```bash
conda create -n duda python=3.8 -y
conda activate duda

pip install -r requirements_fixed.txt -f https://download.pytorch.org/whl/torch_stable.html
pip install mmcv-full==1.3.7 -f https://download.openmmlab.com/mmcv/dist/cu110/torch1.7.0/index.html
pip install -e .
```

The pinned environment is a legacy CUDA 11.0 / PyTorch 1.7.1 stack. Install
`mmcv-full` from the OpenMMLab wheel index above; a plain
`pip install mmcv-full==1.3.7` may build from source and fail with errors such
as `nvcc fatal: Unsupported gpu architecture 'compute_1.'`.

This stack does not support Blackwell GPUs (RTX PRO 5000, etc.). Use an Ampere-or-older GPU, or the Blackwell workaround below.

### Blackwell GPU workaround

On machines with only Blackwell GPUs, use the `torch_bw` conda environment
which provides PyTorch CUDA 12.8 kernels for `sm_120`.

```bash
conda activate torch_bw
pip install "setuptools<70" wheel
pip install mmcv==1.7.2 --no-deps --no-build-isolation
pip install addict yapf==0.31.0 pyyaml packaging opencv-python
pip install timm==0.3.2 kornia==0.5.8 matplotlib prettytable scipy pandas seaborn cityscapesscripts gdown tqdm humanfriendly
pip install -e . --no-deps
```

Then run training:

```bash
python run_experiments.py --config configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py --ngpus 1
```

---

## 2. Prepare data and weights

### Datasets

Follow [data/README.md](data/README.md):

```bash
python tools/setup_gta_data.py --gta-dir data/gta --convert-labels
python tools/convert_datasets/cityscapes.py data/cityscapes --nproc 8
```

### Pretrained backbones

Follow [pretrained/README.md](pretrained/README.md) and place `mit_b0.pth` … `mit_b5.pth` in `pretrained/`.

---

## 3. Training pipeline

UDA training uses **two stages**.

### Stage 1 — KD pre-adaptation (teacher B5 → student)

| Config | Student |
|--------|---------|
| `configs/duda/gtaHR2csHR_mic_hrda_s2_kd_mitb0.py` | MiT-B0 |
| `configs/duda/gtaHR2csHR_mic_hrda_s2_kd_mitb1.py` | MiT-B1 |
| `configs/duda/gtaHR2csHR_mic_hrda_s2_kd_mitb2.py` | MiT-B2 |
| `configs/duda/gtaHR2csHR_mic_hrda_s2_kd_mitb4.py` | MiT-B4 |

```bash
python run_experiments.py --config configs/duda/gtaHR2csHR_mic_hrda_s2_kd_mitb1.py
```

Output: `work_dirs/local-basic/<run_name>/iter_20000.pth`

### Stage 2 — Fine-tuning with inconsistency-weighted loss

1. Compute class inconsistency from stage-1 log:

```bash
python inconsistency.py --log work_dirs/local-basic/<stage1_run>/2026....log.json
```

2. Insert normalized weights into `mmseg/models/uda/dacs.py` for your student backbone.

3. Update checkpoint paths in the fine-tuning config:

`configs/duda/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency.py`

4. Run:

```bash
python run_experiments.py --config configs/duda/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency.py
```

### Baselines (no KD)

- `configs/duda/gtaHR2csHR_mic_hrda_s0.py` — MiT-B5
- `configs/duda/gtaHR2csHR_mic_hrda_s0_mitb0.py` — MiT-B0

---

## 4. Evaluation

```bash
bash test.sh work_dirs/<experiment_folder>
```

Example (official DUDA MiT-B0 result, mIoU **71.71** on Cityscapes val):

```bash
bash test.sh work_dirs/gtaHR2csHR_mic_hrda_s0_two_step_kd_mitb0_pretrained_inconsistency_a2ec4
```

---

## Project structure

```text
BridgeKD_UDA/
├── configs/duda/          # experiment configs
├── mmseg/                 # model, dataset, UDA code
├── tools/                 # train/test/data scripts
├── data/README.md         # dataset setup guide (data not in git)
├── pretrained/README.md   # weight download guide
├── inconsistency.py       # class inconsistency from training logs
├── run_experiments.py     # launch training
└── test.sh                # evaluation script
```

---