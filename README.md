# Generalizable-FER
Official implementation of the ECCV2024 paper: Generalizable Facial Expression Recognition

## Abstract
SOTA facial expression recognition (FER) methods fail on test sets that have domain gaps with the train set. Recent domain adaptation FER methods need to acquire labeled or unlabeled samples of target domains to fine-tune the FER model, which might be infeasible in real-world deployment. In this paper, we aim to improve the zero-shot generalization ability of FER methods on different unseen test sets using only one train set. Inspired by how humans first detect faces and then select expression features, we propose a novel FER pipeline to extract expression-related features from any given face images. Our method is based on the generalizable face features extracted by large models like CLIP. However, it is non-trivial to adapt the general features of CLIP for specific tasks like FER. To preserve the generalization ability of CLIP and the high precision of the FER model, we design a novel approach that learns sigmoid masks based on the fixed CLIP face features to extract expression features. To further improve the generalization ability on unseen test sets, we separate the channels of the learned masked features according to the expression classes to directly generate logits and avoid using the FC layer to reduce overfitting. We also introduce a channel-diverse loss to make the learned masks separated. Extensive experiments on five different FER datasets verify that our method outperforms SOTA FER methods by large margins.

## Framework
![](https://github.com/zyh-uaiaaaa/Generalizable-FER/blob/main/assets/framework.png)

## Results
![](https://github.com/zyh-uaiaaaa/Generalizable-FER/blob/main/assets/results.png)

## Demo-ready reproduction

This copy now includes clean demo/training entry points in addition to the
original paper code.

### Available datasets in this repo

The course-project reproduction uses the datasets that are available locally:

- `rafdb`: RAF-DB, one of the paper datasets and the main reproduction split.
- `ferplus`: FERPlus, another paper dataset available for training or
  cross-dataset evaluation. The original FERPlus `contempt` class is ignored so
  the model keeps the seven RAF-DB/CAFE classes.
- `expw`: ExpW-derived split for the bonus experiment outside the paper's core
  setup.

All scripts accept `--dataset rafdb|ferplus|expw`. See `docs/DATASETS.md` for
counts, label mapping, and recommended commands.

Install dependencies with Conda:

```shell
source ~/anaconda3/etc/profile.d/conda.sh
conda env create -f environment.yml
conda activate nhandang
```

If `nhandang` already exists, update it instead:

```shell
conda env update -n nhandang -f environment.yml --prune
```

Run a quick image demo without a trained CAFE checkpoint:

```shell
python code/demo_image.py --image path/to/face.jpg --mode zeroshot
```

Run a webcam demo:

```shell
python code/demo_webcam.py --mode zeroshot --camera 0
```

Run the CAFE model when you have trained/downloaded weights:

```shell
python code/demo_image.py \
  --image path/to/face.jpg \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --mode cafe \
  --head linear
```

Train and evaluate on RAF-DB:

```shell
python code/check_cafe_setup.py
python code/download_msceleb_resnet18.py

python code/train_rafdb.py \
  --dataset rafdb \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_rafdb \
  --head linear

python code/evaluate_rafdb.py \
  --dataset rafdb \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --head linear
```

Evaluate the same checkpoint across all local datasets:

```shell
python code/evaluate_multi.py \
  --checkpoint runs/cafe_rafdb/ours_best.pth \
  --datasets rafdb,ferplus,expw \
  --head linear
```

Train the bonus ExpW experiment:

```shell
python code/train_rafdb.py \
  --dataset expw \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_expw \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

Train FERPlus:

```shell
python code/train_rafdb.py \
  --dataset ferplus \
  --backbone-checkpoint checkpoints/resnet18_msceleb.pth \
  --output-dir runs/cafe_ferplus \
  --head linear \
  --epochs 60 \
  --batch-size 64
```

See `docs/DEMO_GUIDE.md` for the course-project mapping, expected data layout,
and what can/cannot be claimed when using the zero-shot fallback.

**Citation**

If you find our code useful, please consider citing our paper:

```shell
@inproceedings{zhang2024generalizable,
  title={Generalizable Facial Expression Recognition},
  author={Zhang, Yuhang and Zheng, Xiuqi and Liang, Chenyi and Hu, Jiani and Deng, Weihong},
  booktitle={Computer Vision--ECCV 2024: 18th European Conference, Milan, Italy, September 29--October 4, 2024, Proceedings},
  year={2024}
}
```
