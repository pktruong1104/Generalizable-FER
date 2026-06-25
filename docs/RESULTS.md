# Final Local Results

The current trained checkpoint is:

```text
runs/cafe_rafdb/ours_best.pth
```

It was trained on RAF-DB with the CAFE reproduction pipeline.

## Checkpoint

| Field | Value |
| --- | --- |
| Dataset | RAF-DB |
| Head | `linear` |
| Epoch saved | 54 |
| Best epoch | 54 |
| Best RAF-DB test accuracy | 0.885267 |

## Cross-Dataset Evaluation

From `runs/cafe_rafdb/cross_dataset_eval.csv`:

| Train dataset | Test dataset | Split | Samples | Accuracy | Loss |
| --- | --- | --- | ---: | ---: | ---: |
| RAF-DB | RAF-DB | test | 3,068 | 0.885267 | 0.403248 |
| RAF-DB | FERPlus | test | 3,543 | 0.628563 | 1.041982 |
| RAF-DB | ExpW-derived | test | 16,964 | 0.123438 | 3.023431 |

Interpretation for the report:

- RAF-DB is the main reproduction result.
- FERPlus is a cross-dataset test on another available paper dataset.
- ExpW is a bonus dataset. Its low score should be discussed as a domain and
  label-distribution gap; the current checkpoint was not trained on ExpW.

## Demo Check

Image demo command:

```bash
python code/demo_image.py \
  --image outputs/child.jpg \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --clip-model models/ViT-B-32.pt \
  --mode cafe \
  --head linear \
  --device cpu \
  --top-k 3 \
  --save-output outputs/child_cafe_rafdb.jpg
```

Observed top prediction:

```text
happiness=0.867
```
