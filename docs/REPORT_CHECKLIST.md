# Course Report Checklist

Use this checklist to connect the repository to the course requirements.

## Theory

- Textbook topic: face recognition / biometric recognition pipeline.
- SOTA paper: "Generalizable Facial Expression Recognition", ECCV 2024.
- Motivation: FER models overfit one dataset and degrade under domain gap.
- Core idea: keep CLIP fixed, learn an expression mask with a ResNet branch,
  then classify masked CLIP face features.
- Technical link to the textbook: both use feature extraction and
  classification, but the paper replaces hand-designed or closed-set features
  with foundation-model features and a learned task-specific mask.

## Source Code Analysis

Key files to discuss:

| File | What to explain |
| --- | --- |
| `code/generalizable_fer/model.py` | CLIP feature, ResNet mask branch, masked feature, classifier head, auxiliary channel losses |
| `code/generalizable_fer/datasets.py` | RAF-DB, FERPlus, ExpW loaders and seven-class label mapping |
| `code/train_rafdb.py` | Training loop, losses, scheduler, checkpoints, metrics logging |
| `code/evaluate_multi.py` | Cross-dataset evaluation protocol |
| `code/demo_image.py` / `code/demo_webcam.py` | Demo inference pipeline |

Important implementation notes:

- CLIP is frozen during CAFE training.
- The trainable part is the ResNet mask branch and classifier layers.
- The released-code reproduction uses `--head linear`; channel separation is
  still present in the auxiliary loss.
- Removing the mask branch turns the method closer to plain CLIP/linear
  classification and weakens the paper's main contribution.
- Removing the auxiliary channel losses can reduce the intended separation of
  expression-related channels.

## Experiments

Recommended experiments:

| Experiment | Dataset flag | Purpose |
| --- | --- | --- |
| Main reproduction | `--dataset rafdb` | Reproduce the available paper-style setup |
| Paper-dataset extension | `--dataset ferplus` | Train/evaluate on the second available paper dataset |
| Cross-dataset evaluation | `--eval-datasets rafdb,ferplus,expw` | Measure generalization gap |
| Bonus | `--dataset expw` | Extra dataset outside the core paper setup |

Kaggle full run:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset rafdb \
  --epochs 60 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```

Files to include in the report appendix:

```text
/kaggle/working/runs/cafe_rafdb/
  config.json
  metrics.csv
  cross_dataset_eval.csv
  ours_best.pth
  ours_final.pth
```

## Result Discussion

When comparing with the paper, explicitly state:

- Only RAF-DB and FERPlus are available from the paper datasets in this
  workspace.
- Other paper datasets are not reproduced because access was not available.
- Differences may come from dataset availability, preprocessing/alignment,
  hardware, random seed, training length, and the released-code implementation.
- ExpW is a bonus experiment, not a direct paper-table reproduction.

## Demo

Use the trained CAFE checkpoint:

```bash
python code/demo_image.py \
  --image outputs/child.jpg \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --clip-model models/ViT-B-32.pt \
  --mode cafe \
  --head linear
```

For webcam:

```bash
python code/demo_webcam.py \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --clip-model models/ViT-B-32.pt \
  --mode cafe \
  --head linear
```
