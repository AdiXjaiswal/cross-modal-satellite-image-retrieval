# Cross-Modal Satellite Image Retrieval — Project Documentation

> **Project**: Cross-Modal Satellite Image Retrieval  
> **Version**: 0.1.0  
> **Python**: ≥ 3.13  
> **Primary Framework**: PyTorch 2.9.1  
> **Last Updated**: September 17, 2026

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [Dataset](#3-dataset)
   - 3.1 [Source & Composition](#31-source--composition)
   - 3.2 [Metadata CSV](#32-metadata-csv)
   - 3.3 [Train / Validation / Test Split](#33-train--validation--test-split)
4. [Data Preprocessing & Normalization Pipeline](#4-data-preprocessing--normalization-pipeline)
   - 4.1 [Sentinel-2 (Optical) Preprocessing](#41-sentinel-2-optical-preprocessing)
   - 4.2 [Sentinel-1 (SAR) Preprocessing](#42-sentinel-1-sar-preprocessing)
   - 4.3 [Z-Score Normalization](#43-z-score-normalization)
   - 4.4 [Synchronized Data Augmentation](#44-synchronized-data-augmentation)
   - 4.5 [PyTorch Dataset & DataLoader](#45-pytorch-dataset--dataloader)
5. [Model Architecture](#5-model-architecture)
   - 5.1 [High-Level Architecture](#51-high-level-architecture)
   - 5.2 [Backbone 1: Dual-Stream ResNet-18](#52-backbone-1-dual-stream-resnet-18)
   - 5.3 [Backbone 2: Multi-Modal Vision Transformer (ViT)](#53-backbone-2-multi-modal-vision-transformer-vit)
   - 5.4 [Backbone 3: DOFA (Dynamic One-For-All)](#54-backbone-3-dofa-dynamic-one-for-all)
   - 5.5 [Projection Head](#55-projection-head)
   - 5.6 [L2 Normalization](#56-l2-normalization)
   - 5.7 [CrossModalFeatureExtractor (Unified Wrapper)](#57-crossmodalfeatureextractor-unified-wrapper)
6. [Contrastive Loss Function](#6-contrastive-loss-function)
   - 6.1 [Symmetric InfoNCE (CLIP-Style) Loss](#61-symmetric-infonce-clip-style-loss)
   - 6.2 [Learnable Logit Scale Parameter](#62-learnable-logit-scale-parameter)
7. [Training Pipeline](#7-training-pipeline)
   - 7.1 [Optimizer & Scheduler](#71-optimizer--scheduler)
   - 7.2 [Mixed Precision Training (AMP)](#72-mixed-precision-training-amp)
   - 7.3 [Multi-GPU DataParallel](#73-multi-gpu-dataparallel)
   - 7.4 [Gradient Clipping](#74-gradient-clipping)
   - 7.5 [Training Loop](#75-training-loop)
   - 7.6 [Checkpointing Strategy](#76-checkpointing-strategy)
   - 7.7 [Hyperparameter Summary](#77-hyperparameter-summary)
8. [Evaluation & Retrieval Metrics](#8-evaluation--retrieval-metrics)
   - 8.1 [Recall@K (R@1, R@5, R@10)](#81-recallk-r1-r5-r10)
   - 8.2 [Mean Reciprocal Rank (MRR)](#82-mean-reciprocal-rank-mrr)
   - 8.3 [Evaluation Procedure](#83-evaluation-procedure)
9. [Training Results](#9-training-results)
   - 9.1 [ResNet Backbone (Best Performer)](#91-resnet-backbone-best-performer)
10. [Vector Database (FAISS)](#10-vector-database-faiss)
    - 10.1 [Why FAISS?](#101-why-faiss)
    - 10.2 [VectorStore Implementation](#102-vectorstore-implementation)
    - 10.3 [Collection Persistence](#103-collection-persistence)
11. [Deployment Pipeline](#11-deployment-pipeline)
    - 11.1 [Inference Flow](#111-inference-flow)
    - 11.2 [Checkpoint Loading](#112-checkpoint-loading)
    - 11.3 [Building the Vector Index](#113-building-the-vector-index)
    - 11.4 [Query & Retrieval](#114-query--retrieval)
    - 11.5 [Planned Deployment Architecture](#115-planned-deployment-architecture)
12. [Project Structure](#12-project-structure)
13. [Dependencies](#13-dependencies)
14. [How to Run](#14-how-to-run)

---

## 1. Project Overview

This project builds an end-to-end **Cross-Modal Satellite Image Retrieval System**. A user can upload or select a query satellite image — either **Optical (Sentinel-2)** or **SAR (Sentinel-1)** — and retrieve the **Top-K most similar images** from the opposite modality (or the same modality) stored in a FAISS vector database.

The core innovation is training a shared embedding space where images from fundamentally different sensor modalities (passive optical vs. active microwave radar) are mapped to nearby points if they depict the same geographic location.

---

## 2. Problem Statement & Motivation

Earth observation programmes such as **Sentinel-1 (SAR)** and **Sentinel-2 (Optical)** generate petabytes of satellite imagery daily. These sensors capture the Earth's surface in fundamentally different ways:

| Property | Sentinel-2 (Optical) | Sentinel-1 (SAR) |
|---|---|---|
| **Sensor Type** | Passive (reflected sunlight) | Active (microwave pulses) |
| **Bands Used** | R, G, B, NIR (4 bands) | VV, VH polarization (2 bands) |
| **Weather Dependence** | Cloud-affected | All-weather, day/night |
| **Data Representation** | Surface reflectance (0–10000) | Backscatter in decibels (dB) |
| **Visual Appearance** | Human-interpretable RGB | Grainy, radar-specific textures |

Because the two modalities encode **very different physical phenomena**, a scene that looks visually similar in optical imagery can appear completely different in SAR imagery. This **heterogeneity gap** makes it difficult to build a single retrieval system that can search across both types of data.

**Our solution**: Train a deep neural network using **contrastive learning** so that paired optical and SAR patches of the **same geographic location** are mapped to nearby points in a shared 512-dimensional embedding space.

---

## 3. Dataset

### 3.1 Source & Composition

- **Published on Kaggle**: [Paired Optical-SAR Sentinel-1/2 Images](https://www.kaggle.com/datasets/dozeradi007/paired-optical-sar-sentinel-12-images)
- **Total Size**: ~3.77 GB
- **Patch Resolution**: 256 × 256 pixels per patch
- **Patches per Scene**: 16
- **Optical Format**: 4-band GeoTIFF (R, G, B, NIR) — Sentinel-2 Surface Reflectance
- **SAR Format**: 2-band GeoTIFF (VV, VH) — Sentinel-1 GRD backscatter in decibels

Each optical patch is **paired** with a corresponding SAR patch captured at the same geographic location (with a small time difference between the two acquisitions).

### 3.2 Metadata CSV

The dataset ships with a `metadata.csv` that contains:

| Column | Description |
|---|---|
| `patch_id` | Unique identifier for each patch (e.g., `cell_01754_p0000`) |
| `optical_path` | Filesystem path to the Sentinel-2 `.tiff` file |
| `sar_path` | Filesystem path to the Sentinel-1 `.tiff` file |
| `split` | One of `train`, `val`, or `test` |
| `longitude` / `latitude` | Geographic coordinates of the patch center |
| `parent_scene` | Parent scene identifier |
| `time_difference` | Temporal gap between S1 and S2 acquisitions |

### 3.3 Train / Validation / Test Split

Based on the ResNet training notebook output:

| Split | Patches |
|---|---|
| **Train** | 3,412 |
| **Validation** | 696 |
| **Test** | ~696 (similar to val) |

Splits are defined at the scene level (not patch level) to prevent data leakage — all 16 patches from a single scene go into the same split.

---

## 4. Data Preprocessing & Normalization Pipeline

All preprocessing is implemented in `datasets/dataset.py` via the `PairedSatelliteDataset` class.

### 4.1 Sentinel-2 (Optical) Preprocessing

Sentinel-2 Surface Reflectance values range from 0 to ~10,000. They are first converted to a [0, 1] range by dividing by the **reflectance scale factor**:

```python
S2_REFLECTANCE_SCALE = 10000.0
optical = raw_bands.astype(np.float32) / S2_REFLECTANCE_SCALE
```

This produces a float32 tensor with 4 channels: **Red, Green, Blue, NIR**.

### 4.2 Sentinel-1 (SAR) Preprocessing

Sentinel-1 backscatter values are in decibels (dB), typically ranging from about −50 dB to +20 dB. A **min-max normalization** is applied to map them to [0, 1]:

```python
S1_DB_MIN, S1_DB_MAX = -50.0, 20.0
sar = (raw_sar - S1_DB_MIN) / (S1_DB_MAX - S1_DB_MIN)
sar = np.clip(sar, 0.0, 1.0)
```

- The `−50` floor matches the no-data floor from the data export pipeline.
- Clipping prevents out-of-range artifacts.

This produces a float32 tensor with 2 channels: **VV, VH**.

### 4.3 Z-Score Normalization

After the initial scaling, both modalities are further normalized to **zero-mean, unit-variance** using pre-computed per-channel statistics. This is critical for stable gradient flow and preventing either modality from dominating the loss.

```python
# Sentinel-2 Optical (4 channels)
S2_MEAN = [0.13, 0.14, 0.15, 0.25]
S2_STD  = [0.08, 0.08, 0.09, 0.12]

# Sentinel-1 SAR (2 channels)
S1_MEAN = [0.45, 0.40]
S1_STD  = [0.18, 0.15]
```

Applied as:
```python
optical = (optical - S2_MEAN) / S2_STD   # shape: (4, 256, 256)
sar     = (sar     - S1_MEAN) / S1_STD   # shape: (2, 256, 256)
```

**Why Z-score is needed**: Without normalization, the vastly different raw value ranges of optical reflectance vs. SAR backscatter would cause imbalanced gradient magnitudes, making contrastive alignment unstable.

**Verified output ranges** (from ResNet training notebook):
- Optical: min = −2.083, max = 4.080, mean ≈ −0.592
- SAR: min = −2.667, max = 3.146, mean ≈ 0.442

### 4.4 Synchronized Data Augmentation

Data augmentation is applied **only to the training set** (`augment=True`). Crucially, the same spatial transformation is applied to **both** the optical and SAR images in each pair to preserve geographic alignment:

1. **Random Horizontal Flip** (50% probability): Both modalities flipped identically.
2. **Random Vertical Flip** (50% probability): Both modalities flipped identically.
3. **Random 90° Rotation** (k ∈ {0, 1, 2, 3}): Both modalities rotated by the same angle.

```python
if self.augment:
    if torch.rand(1).item() < 0.5:
        optical = torch.flip(optical, dims=[-1])
        sar     = torch.flip(sar,     dims=[-1])
    if torch.rand(1).item() < 0.5:
        optical = torch.flip(optical, dims=[-2])
        sar     = torch.flip(sar,     dims=[-2])
    k_rot = torch.randint(0, 4, (1,)).item()
    if k_rot > 0:
        optical = torch.rot90(optical, k_rot, dims=[-2, -1])
        sar     = torch.rot90(sar,     k_rot, dims=[-2, -1])
```

**Why synchronized**: If augmentations were applied independently, the optical and SAR images would depict different spatial orientations of the same scene, breaking the contrastive pairing.

### 4.5 PyTorch Dataset & DataLoader

The `get_dataloaders()` factory function creates three `DataLoader` instances:

| DataLoader | Shuffle | Augment | `drop_last` |
|---|---|---|---|
| Train | Yes | Yes | Yes |
| Validation | No | No | No |
| Test | No | No | No |

Key DataLoader settings:
- `pin_memory=True` — speeds up CPU-to-GPU data transfer.
- `drop_last=True` (train only) — ensures consistent batch sizes for the contrastive loss, which requires a full (B × B) similarity matrix.

---

## 5. Model Architecture

### 5.1 High-Level Architecture

The system uses a **dual-stream architecture** with a shared or paired backbone, followed by modality-specific projection heads:

```
Optical Image (4ch)  →  [Backbone (optical stream)]  →  [Optical Projection Head]  →  L2-Norm  →  512-D Embedding
                                                                                                           ↓
                                                                                                   Shared Embedding Space
                                                                                                           ↑
SAR Image (2ch)      →  [Backbone (SAR stream)]      →  [SAR Projection Head]      →  L2-Norm  →  512-D Embedding
```

Three backbone architectures are supported, selectable via the `backbone_type` parameter.

### 5.2 Backbone 1: Dual-Stream ResNet-18

**File**: `models/resnet_backbone.py`

A custom **ResNet-18–style** CNN encoder adapted for arbitrary input channels. This is the **best performing** backbone for this project.

**Why ResNet for satellite patches?**

- Satellite patches are relatively small (256 × 256) and the dataset is modest (~3,400 training samples).
- ResNet's **spatial inductive biases** (convolutions, pooling) help it generalize well from fewer samples.
- Vision Transformers tend to **overfit** on datasets of this size due to their lack of spatial inductive bias.

**Architecture details**:

```
DualResNetBackbone
├── optical_encoder (ResNetEncoder, in_chans=4)
│   ├── conv1:   Conv2d(4 → 64, k=7, s=2, p=3)  + BN + ReLU
│   ├── maxpool: MaxPool2d(k=3, s=2, p=1)
│   ├── layer1:  2× BasicBlock(64 → 64,   s=1)
│   ├── layer2:  2× BasicBlock(64 → 128,  s=2)
│   ├── layer3:  2× BasicBlock(128 → 256, s=2)
│   ├── layer4:  2× BasicBlock(256 → 384, s=2)
│   └── avgpool: AdaptiveAvgPool2d → flatten → (B, 384)
│
└── sar_encoder (ResNetEncoder, in_chans=2)
    └── [identical structure with 2 input channels]
```

- **Separate encoders** for each modality, allowing each stream to learn modality-specific low-level features (e.g., texture patterns in SAR vs. color gradients in optical).
- **BasicBlock** uses standard residual connections: `out = F.relu(BN(conv2(ReLU(BN(conv1(x))))) + shortcut(x))`.
- Output dimension is **384**, matching the embedding dimension used by the ViT and DOFA backbones for consistency.

### 5.3 Backbone 2: Multi-Modal Vision Transformer (ViT)

**File**: `models/vit_backbone.py`

A custom ViT backbone tailored for cross-modal satellite imagery. It uses **dedicated patch embedding layers** for each modality but a **shared Transformer encoder**.

**Key components**:

1. **PatchEmbedding**: Splits a `(B, C, 256, 256)` image into non-overlapping 16×16 patches, projecting each patch to the embedding dimension via a single `Conv2d(C, embed_dim, kernel_size=16, stride=16)`. This produces `(256/16)² = 256` patch tokens.

2. **Separate Patch Projections**: `optical_patch_embed` (4 → 384) and `sar_patch_embed` (2 → 384) handle the different channel counts.

3. **Shared Transformer Encoder**: 6-layer `nn.TransformerEncoder` with:
   - `d_model=384`, `nhead=6`, `dim_feedforward=1536` (4× MLP ratio)
   - `norm_first=True` (Pre-LayerNorm for stable training)
   - GELU activation
   - Dropout = 0.1

4. **CLS Token + Positional Embeddings**: A learnable `[CLS]` token is prepended to the patch sequence, and learnable positional embeddings (257 × 384) are added. The `[CLS]` token's final representation (index 0) serves as the global image representation.

5. **Weight Initialization**: Truncated normal (`std=0.02`) for linear layers, Kaiming normal for Conv2d layers.

### 5.4 Backbone 3: DOFA (Dynamic One-For-All)

**File**: `models/dofa.py`  
**Reference**: "DOFA: Dynamic One-For-All Network for Building Foundation Models in Remote Sensing" (Zhu et al., 2024)

DOFA is a **remote sensing foundation model** that uses a **Dynamic Waveband Embedder** to generate patch projection weights dynamically from continuous physical wavelengths.

**Key innovation — DynamicWavelengthEmbedder**:

Instead of fixed Conv2d patch projections, DOFA generates the convolutional kernel weights on-the-fly from the physical wavelength of each spectral band:

1. **Input wavelengths** (in nanometers):
   - Sentinel-2: Blue=490nm, Green=560nm, Red=665nm, NIR=842nm
   - Sentinel-1: VV & VH at C-band ≈ 55,000,000nm (5.5 cm)

2. **Fourier Feature Encoding**: Wavelengths are log-scaled and projected through sinusoidal frequency bases spanning `10^1` to `10^8`, producing a 64-dimensional Fourier feature vector per band.

3. **Hypernetwork MLP**: The Fourier features are fed through a 3-layer MLP (`64 → 256 → 512 → embed_dim × patch_size²`) to produce the convolutional weights.

4. **Per-channel Convolution**: Each spectral band is individually convolved with its dynamically generated weights, and the outputs are summed to produce the final patch tokens.

```python
# For each channel c in [0, C):
out_c = F.conv2d(x[:, c:c+1], dynamic_weights[c], stride=patch_size)
patch_tokens += out_c
```

**Why DOFA matters**: It enables a single backbone to handle any combination of spectral bands and sensor modalities without retraining or modifying the architecture — important for deploying with future sensors.

After patch embedding, DOFA uses the same Transformer encoder structure as the ViT backbone (CLS token, positional embeddings, 6-layer encoder).

### 5.5 Projection Head

**File**: `models/feature_extractor.py` — `ProjectionHead`

A 2-layer MLP that maps backbone representations to the final embedding space:

```
Linear(384 → 512)  →  LayerNorm(512)  →  GELU  →  Dropout(0.1)  →  Linear(512 → 512)
```

**Separate projection heads** for optical and SAR allow each modality to learn an independent non-linear mapping into the common space. Using LayerNorm (instead of BatchNorm) is preferred for contrastive learning as it doesn't create implicit batch-level dependencies.

### 5.6 L2 Normalization

All output embeddings are L2-normalized to the unit hypersphere:

```python
norm_embedding = F.normalize(proj_feat, p=2, dim=-1)
```

**Why this matters for deployment**: When vectors are L2-normalized, **cosine similarity equals dot product**. This allows us to use `FAISS IndexFlatIP` (Inner Product index) for exact cosine similarity search, which is both simpler and faster than computing cosine similarity explicitly.

### 5.7 CrossModalFeatureExtractor (Unified Wrapper)

**File**: `models/feature_extractor.py`

This is the top-level `nn.Module` that wraps everything together. It:

1. Instantiates the selected backbone (`resnet`, `vit`, or `dofa`)
2. Creates two `ProjectionHead` instances (optical + SAR)
3. Provides `forward(optical_x, sar_x)` for training (returns both embeddings)
4. Provides `extract_features(x, modality)` for inference (returns one embedding)
5. Implements `save_checkpoint()` / `load_checkpoint()` for model persistence

---

## 6. Contrastive Loss Function

### 6.1 Symmetric InfoNCE (CLIP-Style) Loss

**File**: `models/feature_extractor.py` — `SymmetricInfoNCELoss`

The model is trained with **Symmetric InfoNCE Loss**, identical to the loss used in OpenAI's CLIP. Given a batch of B paired (optical, SAR) embeddings:

1. **Compute similarity matrix**: `logits = (opt_embeddings @ sar_embeddings.T) × scale` → a (B × B) matrix where `logits[i][j]` is the scaled cosine similarity between optical image `i` and SAR image `j`.

2. **Ground truth**: The diagonal elements are the correct matches — optical[i] should match SAR[i]. So the labels are simply `[0, 1, 2, ..., B-1]`.

3. **Two cross-entropy losses**:
   - **Optical→SAR**: Each optical embedding tries to identify its matching SAR embedding among all B candidates.
   - **SAR→Optical**: Each SAR embedding tries to identify its matching optical embedding among all B candidates.

4. **Final loss**: `(loss_opt2sar + loss_sar2opt) / 2`

```python
logits = torch.matmul(opt_embeddings, sar_embeddings.T) * scale
labels = torch.arange(B, device=device)

loss_opt_to_sar = F.cross_entropy(logits, labels)
loss_sar_to_opt = F.cross_entropy(logits.T, labels)
loss = (loss_opt_to_sar + loss_sar_to_opt) / 2.0
```

### 6.2 Learnable Logit Scale Parameter

The temperature/scale is a **learnable parameter** (following CLIP):

```python
self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))  # init ~ 2.659 -> scale ~ 14.28
```

The actual scale used is `exp(logit_scale)`, clamped to `[1.0, 100.0]` to prevent:
- **Too large** (>100): gradient explosion from extreme logit magnitudes
- **Too small** (<1): loss landscape becomes too flat, learning stalls

The logit scale parameter is included in the optimizer and learned jointly with the model weights.

---

## 7. Training Pipeline

### 7.1 Optimizer & Scheduler

- **Optimizer**: `AdamW` with weight decay `1e-4`
  - AdamW decouples weight decay from gradient updates, making regularization more effective with adaptive learning rates.
  - Both model parameters **and** the loss function's logit scale parameter are optimized together.

- **Scheduler**: `CosineAnnealingLR`
  - Learning rate decays from the initial value to `eta_min=1e-6` following a cosine curve over `T_max=EPOCHS`.
  - This provides a warm start (high LR for fast convergence early) followed by gradual refinement (low LR for fine-tuning later).

### 7.2 Mixed Precision Training (AMP)

The Kaggle training notebooks use **Automatic Mixed Precision (AMP)** with `torch.amp.autocast("cuda")` and `torch.amp.GradScaler`:

```python
scaler = torch.amp.GradScaler("cuda")

with torch.amp.autocast("cuda"):
    opt_emb, sar_emb = model(optical, sar)
    loss = loss_fn(opt_emb, sar_emb)

scaler.scale(loss).backward()
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
scaler.step(optimizer)
scaler.update()
```

**Why AMP**: Tesla T4 GPUs have dedicated Tensor Cores that compute FP16 matrix multiplications ~3x faster than FP32. AMP automatically chooses FP16 where safe, keeping loss computation and gradient accumulation in FP32 for numerical stability.

### 7.3 Multi-GPU DataParallel

When multiple GPUs are detected (e.g., Kaggle's T4 x 2 environment), the model is wrapped in `nn.DataParallel`:

```python
if gpu_count > 1:
    model = nn.DataParallel(base_model)
```

DataParallel automatically splits each batch across GPUs and aggregates gradients. With a batch size of 64 and 2 GPUs, each GPU processes 32 samples per step.

### 7.4 Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

Gradient norms are clipped to a maximum of 1.0 to prevent **gradient explosion**, which can occur with:
- Transformer self-attention layers (quadratic interactions)
- The learnable logit scale parameter (exponential scaling)

### 7.5 Training Loop

The training loop follows a standard per-epoch structure:

```
for each epoch:
    1. Set model to train mode
    2. For each (optical, sar) batch:
       a. Forward pass -> get opt_emb, sar_emb
       b. Compute SymmetricInfoNCELoss
       c. Backward pass (with AMP gradient scaling if enabled)
       d. Clip gradients
       e. Optimizer step
    3. Step the learning rate scheduler
    4. Evaluate on validation set -> compute val loss + retrieval metrics
    5. If average R@1 improves -> save checkpoint
```

### 7.6 Checkpointing Strategy

The best model is saved based on the **average bidirectional R@1**:

```python
avg_r1 = (opt2sar["R@1"] + sar2opt["R@1"]) / 2.0
if avg_r1 > best_val_r1:
    best_val_r1 = avg_r1
    model.save_checkpoint(SAVE_PATH)
```

Checkpoint contents:
```python
{
    "model_state_dict": model.state_dict(),
    "backbone_type": "resnet",
    "output_dim": 512,
    "history": { ... }  # training history dict (in notebook version)
}
```

**Checkpoint files** stored in `models/checkpoints/`:

| File | Backbone | Size |
|---|---|---|
| `best_resnet_model.pt` | ResNet | 62.81 MB |
| `best_resnet_model_2.pt` | ResNet (run 2) | 62.82 MB |
| `best_resnet_model_3.pt` | ResNet (run 3) | 62.82 MB |
| `best_vit_model.pt` | ViT | 46.79 MB |
| `best_dofa_model.pt` | DOFA | 237.47 MB |

### 7.7 Hyperparameter Summary

| Hyperparameter | ResNet (Notebook) | ViT (Notebook) | CLI Default |
|---|---|---|---|
| **Backbone** | `resnet` | `vit` | `vit` |
| **Epochs** | 100 | 20 | 20 |
| **Batch Size** | 64 | 32 | 16 |
| **Learning Rate** | 5e-4 | 3e-4 | 3e-4 |
| **Embed Dim** | 384 | 384 | 384 |
| **Output Dim** | 512 | 512 | 512 |
| **Transformer Depth** | 6 | 6 | 6 |
| **Num Heads** | 6 | 6 | 6 |
| **MLP Ratio** | 4.0 | 4.0 | 4.0 |
| **Dropout** | 0.1 | 0.1 | 0.1 |
| **Weight Decay** | 1e-4 | 1e-4 | 1e-4 |
| **LR Scheduler** | CosineAnnealingLR | CosineAnnealingLR | CosineAnnealingLR |
| **AMP (FP16)** | Yes | No | No |
| **Multi-GPU** | Yes (T4 x 2) | No | No |
| **Gradient Clipping** | 1.0 | No | No |
| **Init Temperature** | 0.07 | 0.07 | 0.07 |

---

## 8. Evaluation & Retrieval Metrics

### 8.1 Recall@K (R@1, R@5, R@10)

**Definition**: The fraction of queries for which the correct match appears in the top-K retrieved results.

For each query embedding `i`:
1. Compute cosine similarity against all database embeddings
2. Rank results by descending similarity
3. Check if the ground-truth match `i` appears within the top K results

```
R@K = (number of queries where ground-truth is in top-K) / N
```

- **R@1**: The most demanding — did the model rank the correct match #1?
- **R@5** / **R@10**: Relaxed variants useful for real-world "user scrolls through results" scenarios.

### 8.2 Mean Reciprocal Rank (MRR)

**Definition**: The average of `1/rank` for the ground-truth match across all queries.

```
MRR = (1/N) * sum(1 / rank_i)
```

MRR rewards higher-ranked correct results more heavily than lower-ranked ones. A perfect system (all matches ranked #1) achieves MRR = 1.0.

### 8.3 Evaluation Procedure

Evaluation is performed **bidirectionally** at each epoch:

1. **Optical -> SAR**: Each optical embedding queries the full SAR embedding database.
2. **SAR -> Optical**: Each SAR embedding queries the full optical embedding database.

The implementation computes a full `(N x N)` similarity matrix via dot product (since embeddings are L2-normalized), then finds the rank of the diagonal (ground-truth pair) in each row:

```python
sim_matrix = np.dot(query_embeddings, database_embeddings.T)  # (N, N)
for i in range(N):
    sorted_indices = np.argsort(sim_matrix[i])[::-1]
    rank = np.where(sorted_indices == i)[0][0] + 1  # 1-indexed
```

---

## 9. Training Results

### 9.1 ResNet Backbone (Best Performer)

Trained on Kaggle with **dual Tesla T4 GPUs** for **100 epochs** with AMP enabled.

**Key milestones**:

| Epoch | Train Loss | Val Loss | Opt->SAR R@1 | SAR->Opt R@1 | Avg R@1 | Notes |
|---|---|---|---|---|---|---|
| 1 | 3.2082 | 4.3007 | 1.3% | 2.7% | 2.0% | Random baseline |
| 10 | 1.0533 | 1.7940 | 13.4% | 17.0% | 15.2% | Rapid learning |
| 20 | 0.6260 | 1.5082 | 24.0% | 25.9% | 25.0% | — |
| 39 | 0.3352 | 1.2202 | 33.0% | 34.9% | 34.0% | Checkpoint saved |
| 52 | 0.2021 | 1.1061 | 38.5% | 40.1% | 39.3% | Checkpoint saved |
| 70 | 0.0989 | 0.9706 | 45.4% | 46.8% | 46.1% | Checkpoint saved |
| 87 | 0.0521 | 0.8589 | 52.0% | 50.3% | 51.2% | Checkpoint saved |
| 98 | 0.0517 | 0.8798 | 51.3% | 51.0% | **51.15%** | **Best checkpoint** |

**Final best results (Epoch 98)**:

| Metric | Optical -> SAR | SAR -> Optical |
|---|---|---|
| **R@1** | 51.3% | 51.0% |
| **R@5** | 79.3% | — |
| **MRR** | 0.639 | — |

**Observations**:
- Train loss converges to near-zero (~0.04) while val loss plateaus around 0.88, indicating some overfitting in later epochs.
- R@1 performance is **roughly symmetric** between the two retrieval directions, validating the symmetric loss formulation.
- The model continues to improve slowly beyond epoch 80, suggesting the cosine annealing scheduler effectively fine-tunes in later epochs.
- **Checkpoint size**: 62.81 MB.

---

## 10. Vector Database (FAISS)

### 10.1 Why FAISS?

[FAISS](https://github.com/facebookresearch/faiss) (Facebook AI Similarity Search) is used because:

1. **Speed**: Optimized C++ with Python bindings for billion-scale nearest neighbor search.
2. **IndexFlatIP**: Exact inner-product (cosine similarity for L2-normalized vectors) — no approximation needed at our scale.
3. **Serialization**: `faiss.write_index()` / `faiss.read_index()` for persistent storage.
4. **CPU-only option**: Works without GPU via `faiss-cpu`, keeping deployment simple.

### 10.2 VectorStore Implementation

**File**: `vector_db/faiss_indexer.py`

The `VectorStore` class provides:

| Method | Purpose |
|---|---|
| `__init__(dimension=512)` | Creates a FAISS `IndexFlatIP` index |
| `add_vectors(vectors, patch_ids)` | Adds L2-normalized embeddings; `patch_ids` links each vector to a row in `metadata.csv` |
| `search(query_vector, top_k=5)` | Returns `(distances, indices, patch_ids)` for the top-K most similar vectors |
| `lookup(patch_ids, metadata_csv_path)` | Resolves a list of `patch_ids` to full rows from `metadata.csv` (returns a DataFrame) |
| `evaluate_retrieval(queries, database, k_list)` | Computes R@K and MRR metrics (static method) |
| `save_collection(save_dir, metadata_csv_path)` | Persists FAISS index, vector matrix, and `config.json` (which includes `index_order`) |
| `load_collection(load_dir)` | Loads a saved collection from disk; restores `index_order` and `metadata_csv_path` from `config.json` |

**No inline metadata**: Patch metadata (paths, coordinates, etc.) is never duplicated into the collection. Instead, `add_vectors()` records `patch_ids` in an `index_order` list that maps each FAISS position back to a row in the project's single `metadata.csv`. The full metadata is fetched on demand via `lookup()`.

**PyTorch/NumPy fallback**: If `faiss` is not installed, the `VectorStore` falls back to pure NumPy dot-product search. This ensures the codebase works in environments where FAISS is unavailable.

**Automatic L2 normalization**: All vectors are re-normalized upon insertion to guarantee that dot product equals cosine similarity.

### 10.3 Collection Persistence

Collections are saved to `vector_db/collections/<collection_name>/`:

```
vector_db/collections/testing_1/
├── config.json   # Collection config + index_order (the patch_id list)
├── index.faiss   # FAISS binary index
└── vectors.npy   # NumPy vector matrix (fallback / direct access)
```

`metadata.json` no longer exists — it was redundant. The `config.json` now holds `index_order`, a flat list of `patch_id` values in FAISS insertion order. This is the only bridge needed between the vector index and `metadata.csv`.

**Example `config.json`**:
```json
{
  "collection_name": "testing_1",
  "dimension": 512,
  "use_faiss": true,
  "count": 276,
  "metadata_csv_path": "H:/cross_modal_dataset/metadata.csv",
  "index_order": ["cell_00001_p0000", "cell_00001_p0001", ...]
}
```

Existing test collections:

| Collection | Vectors | Dimension |
|---|---|---|
| `testing_1` | 276 | 512 |
| `testing_2` | 564 | 512 |
| `testing_3` | — | 512 |

---

## 11. Deployment Pipeline

### 11.1 Inference Flow

At deployment, the trained model is used as a **feature extractor** (no loss computation):

```
1. User uploads a query image (Optical or SAR)
2. Preprocess (normalize + Z-score)
3. model.extract_features(image, modality="optical"|"sar")  ->  512-D vector
4. VectorStore.search(query_vector, top_k=K)  ->  Top-K matches with similarity scores
5. Return matched images + metadata to the user
```

### 11.2 Checkpoint Loading

```python
model = CrossModalFeatureExtractor(
    backbone_type="resnet",  # must match checkpoint
    img_size=256,
    embed_dim=384,
    output_dim=512,
    depth=6,
)
model.load_checkpoint("models/checkpoints/best_resnet_model.pt")
model.eval()
```

The checkpoint stores `backbone_type` and `output_dim`, so the loading code can verify compatibility.

### 11.3 Building the Vector Index

To build the retrieval database, all images in the corpus are embedded and indexed. Pass the `patch_id` of each image so the index can later be cross-referenced with `metadata.csv`:

```python
import pandas as pd

df = pd.read_csv(METADATA_CSV)
store = VectorStore(dimension=512, collection_name="production")

model.eval()
with torch.no_grad():
    for batch_df in df.groupby(df.index // BATCH_SIZE):   # iterate in batches
        rows = batch_df[1]
        opt_tensors = load_and_preprocess(rows["optical_path"].tolist())
        sar_tensors = load_and_preprocess(rows["sar_path"].tolist())

        opt_emb = model.extract_features(opt_tensors, modality="optical")
        sar_emb = model.extract_features(sar_tensors, modality="sar")

        # Link each vector to its patch_id in metadata.csv
        patch_ids = rows["patch_id"].tolist()
        store.add_vectors(opt_emb, patch_ids=patch_ids)
        store.add_vectors(sar_emb, patch_ids=patch_ids)

# index_order is embedded in config.json — no separate metadata.json written
store.save_collection("vector_db/collections/production", metadata_csv_path=METADATA_CSV)
```

### 11.4 Query & Retrieval

`search()` now returns `patch_ids` instead of metadata dicts. Use `lookup()` to get full rows from `metadata.csv` on demand:

```python
store = VectorStore.load_collection("vector_db/collections/production")
# store.metadata_csv_path is automatically restored from config.json

# User uploads an optical query image
query_embedding = model.extract_features(preprocessed_image, modality="optical")
distances, indices, result_patch_ids = store.search(query_embedding, top_k=10)

# Resolve patch_ids -> full metadata rows (paths, coordinates, split, etc.)
results_df = store.lookup(result_patch_ids)

for dist, (_, row) in zip(distances, results_df.iterrows()):
    print(f"Similarity: {dist:.4f} | patch: {row['patch_id']}")
    print(f"  SAR:     {row['sar_path']}")
    print(f"  Optical: {row['optical_path']}")
```

### 11.5 Planned Deployment Architecture

The project directory structure includes scaffolding for a full-stack deployment:

```
backend/      -> API server (e.g., FastAPI) serving the retrieval endpoints
frontend/     -> Web UI for uploading images and browsing results
docker/       -> Containerization configs for reproducible deployment
```

**Planned flow**:

```
[Frontend Web UI]
       | (upload image)
[Backend API Server]
       | (preprocess -> extract features -> FAISS search)
[Vector DB (FAISS)]
       | (top-K results)
[Backend API Server]
       | (return results with images)
[Frontend Web UI]
```

These components are currently empty directories, awaiting implementation.

---

## 12. Project Structure

```
cross-modal-satellite-image-retrieval/
|
├── README.md                       # Project background & overview
├── DOCUMENTATION.md                # This file - full technical documentation
├── main.py                         # Entry point (placeholder)
├── train.py                        # CLI training script
├── pyproject.toml                  # Project metadata & dependencies (uv/pip)
├── requirements.txt                # Pip requirements
├── .python-version                 # Python version pin (3.13)
|
├── datasets/
│   ├── __init__.py
│   ├── dataset.py                  # PairedSatelliteDataset + get_dataloaders()
│   ├── preview.py                  # Visual QC: render patch pairs as PNG
│   └── about_data.md               # Dataset metadata notes
|
├── models/
│   ├── __init__.py                 # Public API exports
│   ├── feature_extractor.py        # CrossModalFeatureExtractor + ProjectionHead + Loss
│   ├── resnet_backbone.py          # DualResNetBackbone (ResNet-18 style)
│   ├── vit_backbone.py             # MultiModalViT (Vision Transformer)
│   ├── dofa.py                     # DOFABackbone (Dynamic One-For-All)
│   └── checkpoints/                # Saved model weights (.pt files)
│       ├── best_resnet_model.pt
│       ├── best_resnet_model_2.pt
│       ├── best_resnet_model_3.pt
│       ├── best_vit_model.pt
│       ├── best_dofa_model.pt
│       └── resent_model_3.csv      # Training history CSV
|
├── vector_db/
│   ├── __init__.py
│   ├── faiss_indexer.py            # VectorStore: FAISS index + retrieval engine
│   └── collections/                # Persisted vector collections
│       ├── testing_1/
│       ├── testing_2/
│       └── testing_3/
|
├── notebooks/
│   ├── resnet_model_training.ipynb # Primary training notebook (100 epochs, T4x2)
│   ├── vit_model_training.ipynb    # ViT backbone training notebook
│   ├── dofa_model_training.ipynb   # DOFA backbone training notebook
│   ├── feature_extractor.ipynb     # Feature extraction & vector retrieval demo
│   ├── evaluate_test_dataset.ipynb # Test set evaluation & visualization
│   └── px_distn_analysis.ipynb     # Pixel distribution analysis
|
├── backend/                        # (Planned) API server
├── frontend/                       # (Planned) Web UI
├── docker/                         # (Planned) Docker configs
├── configs/                        # (Planned) Configuration files
├── evaluation/                     # (Planned) Formal evaluation scripts
├── preprocessing/                  # (Planned) Data preprocessing scripts
└── scratch/                        # Developer scratch scripts
    └── create_notebook.py
```

---

## 13. Dependencies

| Package | Version | Purpose |
|---|---|---|
| `torch` | 2.9.1 | Deep learning framework |
| `torchvision` | 0.24.1 | Image transforms & pretrained models |
| `timm` | 0.9.2 | PyTorch Image Models (ViT utilities) |
| `numpy` | >=2.5.2 | Numerical computing |
| `pandas` | >=3.0.5 | DataFrame operations for metadata |
| `rasterio` | >=1.5.1 | GeoTIFF I/O (reads multi-band satellite imagery) |
| `faiss-cpu` | >=1.15.0 | Vector similarity search engine |
| `matplotlib` | >=3.11.1 | Plotting & visualization |
| `seaborn` | >=0.13.2 | Statistical data visualization |
| `ipykernel` | >=7.3.0 | Jupyter/Kaggle notebook support |

---

## 14. How to Run

### Local Training (CLI)

```bash
python train.py \
    --metadata_csv "path/to/metadata.csv" \
    --backbone resnet \
    --epochs 100 \
    --batch_size 16 \
    --lr 5e-4 \
    --embed_dim 384 \
    --output_dim 512 \
    --depth 6 \
    --save_path "models/checkpoints/best_resnet_model.pt"
```

### Kaggle Training (Notebook)

1. Upload the dataset to Kaggle.
2. Open the appropriate notebook (`resnet_model_training.ipynb`, `vit_model_training.ipynb`, or `dofa_model_training.ipynb`).
3. Set **Accelerator -> GPU T4 x2** in the Kaggle sidebar.
4. Update `DATASET_DIR` and `METADATA_CSV` paths.
5. Click **Run All**.
6. Download the saved checkpoint from `/kaggle/working/`.

### Feature Extraction & Retrieval

Use the `feature_extractor.ipynb` notebook or the Python API:

```python
from models import CrossModalFeatureExtractor
from vector_db import VectorStore

# Load trained model
model = CrossModalFeatureExtractor(backbone_type="resnet", embed_dim=384, output_dim=512)
model.load_checkpoint("models/checkpoints/best_resnet_model.pt")
model.eval()

# Extract features
embedding = model.extract_features(preprocessed_image, modality="optical")

# Search
store = VectorStore.load_collection("vector_db/collections/testing_1")
distances, indices, metadata = store.search(embedding, top_k=5)
```
