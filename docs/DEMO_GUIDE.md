# Generalizable-FER demo guide

This repository is the official code skeleton for the ECCV 2024 paper
"Generalizable Facial Expression Recognition". The original source is very
close to a notebook/training script and expects external datasets and weights.
The added demo layer keeps the original code intact and adds reproducible entry
points for the course project.

## What is reproduced

- Frozen CLIP ViT-B/32 image encoder for general face features.
- ResNet-18 mask branch that learns a sigmoid mask over CLIP features.
- CAFE-style masked feature classifier.
- Channel-group logits and channel-diverse auxiliary loss for training.
- RAF-DB, FERPlus, and ExpW training/evaluation scripts.
- Image and webcam demos.

## Quick setup

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda env create -f environment.yml
conda activate nhandang
```

If `nhandang` already exists, run:

```bash
conda env update -n nhandang -f environment.yml --prune
conda activate nhandang
```

The first run downloads CLIP ViT-B/32 to `~/.cache/clip`.
The provided environment uses CPU PyTorch. Use the official PyTorch CUDA Conda
command instead if the demo machine has an NVIDIA GPU.

## Demo without trained CAFE weights

This mode uses CLIP zero-shot prompts. It is useful for an immediate live demo
when the trained CAFE checkpoint is not available yet.

```bash
python code/demo_image.py --image path/to/face.jpg --mode zeroshot
python code/demo_webcam.py --mode zeroshot --camera 0
```

The output image is written to `outputs/<image_name>_fer.jpg`.

## Demo with a trained CAFE checkpoint

Put checkpoints under `checkpoints/`, for example:

```text
checkpoints/
  resnet18_msceleb.pth
  ours_best.pth
```

Download the MS-Celeb-1M ResNet-18 backbone:

```bash
python code/download_msceleb_resnet18.py
```

Then run:

```bash
python code/demo_image.py \
  --image path/to/face.jpg \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --mode cafe \
  --head linear

python code/demo_webcam.py \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --mode cafe \
  --head linear
```

If the saved CAFE checkpoint already contains the ResNet branch weights, the
`--backbone-checkpoint` argument is optional for inference.

## Dataset setup

This repo uses the datasets available for the course project:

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
```

Dataset names:

- `rafdb`: main reproduction dataset from the paper.
- `ferplus`: available paper dataset for training or cross-dataset evaluation.
- `expw`: extra dataset for the course bonus experiment.

The CAFE model uses seven classes:

```text
1 surprise
2 fear
3 disgust
4 happiness
5 sadness
6 anger
7 neutral
```

FERPlus has an extra `contempt` class. It is ignored by the loader so all
experiments use the same seven-class label space.

Run:

```bash
python code/check_cafe_setup.py
```

## Training and evaluation

Train the main RAF-DB reproduction:

```bash
python code/download_msceleb_resnet18.py

python code/train_rafdb.py \
  --dataset rafdb \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_rafdb \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Evaluate one checkpoint on all available datasets:

```bash
python code/evaluate_multi.py \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --datasets rafdb,ferplus,expw \
  --head linear
```

Train FERPlus:

```bash
python code/train_rafdb.py \
  --dataset ferplus \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_ferplus \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Train the ExpW bonus experiment:

```bash
python code/train_rafdb.py \
  --dataset expw \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_expw \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Each training run writes:

```text
runs/<run_name>/
  ours_best.pth
  ours_final.pth
  config.json
  metrics.csv
  cross_dataset_eval.csv
```

## Course report mapping

- Motivation: common FER models overfit one dataset and fail under domain gap.
- Main idea: keep CLIP fixed for generalizable features, learn a lightweight
  expression mask, and regularize channel groups by expression class.
- Source-code analysis:
  - `code/generalizable_fer/model.py`: CAFE model, sigmoid mask,
    channel-group logits, channel-diverse loss.
  - `code/generalizable_fer/datasets.py`: RAF-DB, FERPlus, and ExpW loaders.
  - `code/train_rafdb.py`: training loop and hyperparameters.
  - `code/evaluate_multi.py`: cross-dataset evaluation.
  - `code/demo_image.py`, `code/demo_webcam.py`: demo entry points.
- Experiment notes: exact paper numbers require every original paper dataset,
  the same train/test splits, face-aligned images, CLIP checkpoint, ResNet face
  pretraining, random seed, GPU, and schedule. This project can claim a
  faithful reproduction on the available paper datasets and a bonus evaluation
  on ExpW.

## Kaggle

Create/update `Generalizable-FER-kaggle.zip`, upload it as a Kaggle Dataset,
then run:

```python
!mkdir -p /kaggle/working/gfer
!unzip -q /kaggle/input/<your-dataset-name>/Generalizable-FER-kaggle.zip -d /kaggle/working/gfer

!python /kaggle/working/gfer/kaggle_train.py \
  --dataset rafdb \
  --epochs 60 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```
