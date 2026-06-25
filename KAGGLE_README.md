# Kaggle Training Package

This package is self-contained for CAFE training:

- `code/`: train/evaluate/demo code
- `data/`: RAF-DB, FERPlus, and ExpW-derived splits
- `checkpoints/resnet18_msceleb.pth`: face-pretrained ResNet-18 backbone
- `models/ViT-B-32.pt`: CLIP ViT-B/32 checkpoint
- `kaggle_train.py`: Kaggle-friendly entrypoint

Dataset names used by the scripts:

- `rafdb`: main paper-style reproduction dataset.
- `ferplus`: second available paper dataset. `contempt` is ignored to keep the
  seven CAFE/RAF-DB labels.
- `expw`: extra dataset for the course bonus experiment.

## Kaggle Notebook

1. Upload `Generalizable-FER-kaggle.zip` as a Kaggle Dataset.
2. Create a Kaggle Notebook and enable GPU.
3. Add the uploaded dataset to the notebook.
4. Unzip the package into the writable working directory:

```python
!mkdir -p /kaggle/working/gfer
!unzip -q /kaggle/input/<your-dataset-name>/Generalizable-FER-kaggle.zip -d /kaggle/working/gfer
```

5. Run training:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset rafdb \
  --epochs 5 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```

If the dataset path is different, run:

```python
!find /kaggle/input -name Generalizable-FER-kaggle.zip
```

Then use the printed path.

Outputs are saved under:

```text
/kaggle/working/runs/cafe_rafdb/
  ours_best.pth
  ours_final.pth
  config.json
  metrics.csv
  cross_dataset_eval.csv
```

The Kaggle entrypoint trains the released-code variant: CAFE masked CLIP
features with a linear classifier head, while channel separation is used in the
auxiliary loss.

## Quick Smoke Test

Use this before a full run:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset rafdb \
  --epochs 1 \
  --batch-size 32 \
  --workers 2 \
  --device cuda \
  --max-train-samples 512 \
  --max-test-samples 128
```

## Full Paper-Style Run

The paper uses a longer schedule. Start with:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset rafdb \
  --epochs 60 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```

If Kaggle GPU memory is tight, reduce `--batch-size` to `32`.

## Train Another Dataset

FERPlus:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset ferplus \
  --epochs 60 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```

ExpW bonus experiment:

```python
!python /kaggle/working/gfer/kaggle_train.py \
  --dataset expw \
  --epochs 60 \
  --batch-size 64 \
  --workers 2 \
  --device cuda \
  --eval-datasets rafdb,ferplus,expw
```

To evaluate an existing checkpoint only:

```python
!python /kaggle/working/gfer/code/evaluate_multi.py \
  --checkpoint /kaggle/working/runs/cafe_rafdb/ours_best.pth \
  --datasets rafdb,ferplus,expw \
  --clip-model /kaggle/working/gfer/models/ViT-B-32.pt \
  --head linear \
  --device cuda \
  --output-csv /kaggle/working/runs/cafe_rafdb/cross_dataset_eval.csv
```

## Download Artifacts

After training, package the files needed for demo/report:

```python
!python /kaggle/working/gfer/code/package_artifacts.py \
  --run-dir /kaggle/working/runs/cafe_rafdb \
  --output /kaggle/working/cafe_rafdb_artifacts.zip

from IPython.display import FileLink
FileLink("/kaggle/working/cafe_rafdb_artifacts.zip")
```
