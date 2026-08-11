# MV-Net

PyTorch implementation of **MV-Net: Multi-View Distillation with
Disagreement-Aware Correction for Missing-Modality Brain Tumor
Segmentation**.

## Data layouts

```text
MICCAI_BraTS_2018_Data_Training/
  HGG/Brats18_.../
    Brats18_..._flair.nii.gz
    Brats18_..._t1.nii.gz
    Brats18_..._t1ce.nii.gz
    Brats18_..._t2.nii.gz
    Brats18_..._seg.nii.gz
  LGG/...
```
train

```bash
python train.py --config configs/brats2018.yaml
```

Evaluate all three final checkpoints:

```bash
python evaluate.py --config configs/brats2018.yaml --fold all \
  --checkpoint-root outputs/brats2018_mvnet
```

