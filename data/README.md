# Dataset directory

This folder is not tracked in git. Download and prepare datasets locally.

## GTA (source domain)

1. Download image/label packages from the [GTA dataset page](https://download.visinf.tu-darmstadt.de/data/from_games/).
2. Extract under `data/gta/` so you have `images/` and `labels/`.
3. Convert labels to Cityscapes trainIds:

```bash
python tools/setup_gta_data.py --gta-dir data/gta --convert-labels
```

Or:

```bash
python tools/convert_datasets/gta.py data/gta --nproc 8
```

## Cityscapes (target domain)

1. Download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip` from [Cityscapes](https://www.cityscapes-dataset.com/downloads/).
2. Extract under `data/cityscapes/`.
3. Convert annotations:

```bash
python tools/convert_datasets/cityscapes.py data/cityscapes --nproc 8
```

## Expected layout

```text
data/
├── gta/
│   ├── images/
│   ├── labels/
│   ├── sample_class_stats.json
│   └── samples_with_class.json
└── cityscapes/
    ├── leftImg8bit/
    ├── gtFine/
    ├── train.txt
    ├── val.txt
    └── test.txt
```
