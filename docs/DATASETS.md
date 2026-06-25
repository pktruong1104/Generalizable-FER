# Dataset Notes

This project reproduces the CAFE pipeline with the datasets that are available
locally. The paper evaluates more datasets, but only these splits are included
in this workspace.

## Label Space

All training and evaluation scripts use the seven RAF-DB/CAFE classes:

| Id | Label |
| --- | --- |
| 1 | surprise |
| 2 | fear |
| 3 | disgust |
| 4 | happiness |
| 5 | sadness |
| 6 | anger |
| 7 | neutral |

Internally PyTorch uses zero-based class ids, but all CSV files keep one-based
labels for readability.

## Available Data

| Dataset | Role | Train | Validation | Test | Loader name |
| --- | --- | ---: | ---: | ---: | --- |
| RAF-DB | Main paper-style reproduction | 12,271 | - | 3,068 | `rafdb` |
| FERPlus | Available paper dataset | 58,379 | 7,341 | 3,543 | `ferplus` |
| ExpW-derived | Bonus dataset outside the core paper setup | 67,858 | - | 16,964 | `expw` |

FERPlus originally has eight folders. The `contempt` class is ignored because
the CAFE/RAF-DB protocol uses seven expressions.

ExpW is converted through `data/Expw/label_mapping.csv`. The current split is
class-imbalanced, especially for `happiness`, so it is best presented as a
bonus generalization/fine-tuning experiment rather than the main reproduction
number.

## Local Layout

```text
data/RAF-DB/
  DATASET/train/1..7/*.jpg
  DATASET/test/1..7/*.jpg
  train_labels.csv
  test_labels.csv

data/FERPlus/
  train/{angry,contempt,disgust,fear,happy,neutral,sad,suprise}/*.png
  validation/{...}/*.png
  test/{...}/*.png

data/Expw/
  *.png
  train_labels.csv
  test_labels.csv
  metadata.csv
  label_mapping.csv
  summary.txt
```

## Commands

Check the local setup:

```bash
python code/check_cafe_setup.py
```

Train RAF-DB:

```bash
python code/train_rafdb.py \
  --dataset rafdb \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --clip-model models/ViT-B-32.pt \
  --output-dir runs/cafe_rafdb \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Train FERPlus:

```bash
python code/train_rafdb.py \
  --dataset ferplus \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --clip-model models/ViT-B-32.pt \
  --output-dir runs/cafe_ferplus \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Train ExpW bonus:

```bash
python code/train_rafdb.py \
  --dataset expw \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --clip-model models/ViT-B-32.pt \
  --output-dir runs/cafe_expw \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Evaluate one checkpoint across the available datasets:

```bash
python code/evaluate_multi.py \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --datasets rafdb,ferplus,expw \
  --clip-model models/ViT-B-32.pt \
  --head linear
```

## Report Positioning

- Main reproduction: train and test on RAF-DB, then compare with the paper and
  explain any gap by data availability, preprocessing, seed, GPU, and schedule.
- Paper-dataset extension: train/evaluate FERPlus or use it for cross-dataset
  evaluation.
- Bonus: include ExpW as an additional dataset outside the paper's core
  experimental table.
