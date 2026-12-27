# Face Classification and Verification using CNN (HW2P2)

**Student / Author:** Chaudhary Babar Ali (`2022-CE-38-A1`)  
**Course:** 11-785 Introduction to Deep Learning — Homework 2 Part 2 (Image Recognition and Verification)

## Overview

This repository contains the implementation and report for **Face Classification and Verification** using a custom Convolutional Neural Network (CNN) built from scratch in PyTorch:

1. **Face Classification:** Classify `112 × 112` face images across **8,631 identities**.
2. **Face Verification:** Determine whether two face images belong to the same person (including unseen identities) by comparing L2-normalized **512-D embeddings** via cosine similarity, evaluated using Accuracy, Equal Error Rate (EER), AUC, and TPR at fixed FPR thresholds.

## Repository Contents

| File | Description |
| :--- | :--- |
| [`s26-hw2p2-face-classification-verification.ipynb`](./s26-hw2p2-face-classification-verification.ipynb) | Full two-phase PyTorch + ArcFace training, validation, and verification notebook |
| [`2022-CE-38-A1-HW2P2.pdf`](./2022-CE-38-A1-HW2P2.pdf) | Exported PDF of the assignment notebook |
| [`HW2P2_Writeup_F24.pdf`](./HW2P2_Writeup_F24.pdf) | Official assignment writeup and specification |

## Dataset & Augmentations

- **Source:** Kaggle competition `11785-hw-2-p-2-face-verification-spring-2026` (`cls_data` for classification across 8,631 classes; `ver_data` with `val_pairs.txt` / `test_pairs.txt` for pair verification).
- **Image Size:** `112 × 112` RGB, normalized with mean `0.5` and std `0.5` per channel.
- **Training Augmentations:**
  - `RandomHorizontalFlip(p=0.5)`
  - `ColorJitter(brightness=0.2, contrast=0.2)`
  - `RandomRotation(degrees=10)`
  - `RandomErasing(p=0.1)`

## Model Architecture

Implemented from scratch with base PyTorch layers (under the **30M parameter budget**):

- **Backbone:** Custom **ResNet-50** built from `Bottleneck` residual blocks (`1×1`, `3×3`, `1×1` convolutions with projection shortcuts) in `[3, 4, 6, 3]` stage layout, followed by `AdaptiveAvgPool2d((1, 1))` and `Flatten`.
- **Embedding Head:** `Linear(2048, 512) → BatchNorm1d(512)` producing a 512-dimensional face embedding.
- **Two Variants:**
  - `Network`: includes `Linear(512, 8631)` classification head for Phase 1.
  - `NetworkPhase2`: drops the classification head and returns only the 512-D embeddings for Phase 2 ArcFace fine-tuning and verification.

## Two-Phase Training Strategy

| Phase | Loss | Optimizer & LR | Scheduler | Key Validation Metrics |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 (Classification)** | `CrossEntropyLoss` | `SGD` (`lr=0.1`, `momentum=0.9`, `wd=5e-4`) | `CosineAnnealingLR` (25 epochs) | **Cls Acc:** `95.25%` · **Veri Acc:** `98.10%` (Epoch 25) |
| **Phase 2 (ArcFace Fine-Tuning)** | `ArcFaceLoss` (`margin=28.6°`, `scale=64.0`) | `SGD` (`lr=0.01`, `momentum=0.9`, `wd=5e-4`) | `CosineAnnealingLR` | **EER:** `0.1772` · **AUC:** `90.54` (Epoch 10) |

Both phases use mixed-precision training (`torch.amp.autocast` and `GradScaler`) and Weights & Biases (`wandb`) checkpointing.

## Running the Notebook

1. Configure your environment credentials (Colab, Kaggle, or PSC Bridges-2):
   ```bash
   export KAGGLE_API_TOKEN="<your-kaggle-token>"
   export WANDB_API_KEY="<your-wandb-api-key>"
   ```
2. Update `config['data_root']` and `config['checkpoint_dir']` to match your environment.
3. Run Phase 1 (`Network`) to train the classifier, then Phase 2 (`NetworkPhase2`) to fine-tune embeddings with `ArcFaceLoss` and generate `submission.csv` for verification pairs.
