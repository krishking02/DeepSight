# DeepSight: Retinal Disease Classification using EfficientNet-B3

[![Paper](https://img.shields.io/badge/IEEE%202025-Under%20Review-yellow)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)]()
[![Python](https://img.shields.io/badge/Python-3.9%2B-green)]()

> Under Review at **IEEE 2025**

## Overview

DeepSight is a deep learning framework for automated retinal disease classification from fundus images. The system combines **EfficientNet-B3** as a feature backbone with a custom **Attention Pooling** mechanism that selectively focuses on diagnostically relevant retinal regions, improving robustness on imbalanced clinical datasets.

## Architecture

```
Input Fundus Image (300x300)
        |
  EfficientNet-B3 Backbone (ImageNet pretrained)
        |
  Attention Pooling (spatial weighting over feature map)
        |
  Classifier: Linear -> SiLU -> Dropout -> Linear -> SiLU -> Dropout -> Output
        |
  Output: Normal / Diabetic Retinopathy / Other
```

## Key Design Choices

- **EfficientNet-B3 backbone** — optimal accuracy/efficiency trade-off for medical imaging
- **Attention Pooling** — learns to focus on diagnostically relevant spatial regions instead of naive global average pooling
- **Weighted Random Sampling** — handles severe class imbalance in clinical retinal datasets
- **Label Smoothing** — reduces overconfidence on noisy medical labels
- **Cosine Annealing LR** — stable convergence over long training runs

## Classes

| Class | Description |
|-------|-------------|
| Normal | Healthy retina |
| Diabetic Retinopathy | Diabetes-related retinal vessel damage |
| Other | Glaucoma, Cataract, Age-related Macular Degeneration |

## Dataset

[ODIR-5K](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k) — Ocular Disease Intelligent Recognition dataset with 6,392 retinal fundus images across multiple disease categories.

## Training

```bash
pip install -r requirements.txt
python src/train.py --data_dir data/retinal --epochs 40
```

## Visualizations

![Training Curves](results/deepsight_curves.png)
![Confusion Matrix](results/deepsight_cm.png)

## Citation

```bibtex
@article{gobbilla2025deepsight,
  title={DeepSight: Retinal Disease Classification using EfficientNet-B3},
  author={Gobbilla, Jaya Krishna},
  journal={IEEE},
  year={2025},
  note={Under Review}
}
```
