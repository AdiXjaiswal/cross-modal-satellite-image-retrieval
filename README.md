# Cross-Modal Satellite Image Retrieval

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.1-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FAISS](https://img.shields.io/badge/FAISS-1.15.0-008080?style=flat)](https://github.com/facebookresearch/faiss)
[![Status](https://img.shields.io/badge/Status-ML%20%26%20VectorDB%20Complete%20(v0.1.0)-success?style=flat)]()

> **Branch Merge Notice**: This branch contains the complete **Machine Learning Core**, **Feature Extraction Pipelines**, **Model Architectures**, and **FAISS Vector Database Engine**. It is ready to be merged into `main` so backend, frontend, and DevOps engineers can build API services and web applications on top of these core modules.

---

## 📌 Background & Heterogeneity Gap

Earth observation programs such as **Sentinel-1 (SAR)** and **Sentinel-2 (Optical)** generate petabytes of satellite imagery daily. However, these sensors record fundamentally different physical phenomena:

* **Sentinel-2 (Optical)**: Passive sensors recording reflected sunlight in visible and near-infrared bands (R, G, B, NIR). High human interpretability, but obscured by cloud cover and night.
* **Sentinel-1 (SAR)**: Active synthetic aperture radar emitting microwave pulses and measuring backscatter (VV, VH polarization). All-weather, day/night operational capability, but produces grainy radar textures.

Because of this **heterogeneity gap**, a scene that looks visually similar in optical imagery appears completely different in SAR imagery. This system bridges that gap by projecting paired Optical and SAR satellite patches of the same geographic location into a **shared 512-dimensional L2-normalized embedding space** using **contrastive deep learning**.

---

## 🚀 Progress & Completed Deliverables

The core machine learning engine and vector search storage are fully implemented, validated, and benchmarked:

### 1. Data Preprocessing & Normalization Pipeline (`datasets/`)
* **GeoTIFF I/O Engine**: Built multi-channel raster reader using `rasterio` for Sentinel-2 (4 bands: Red, Green, Blue, NIR) and Sentinel-1 (2 bands: VV, VH).
* **Modality-Specific Scaling**:
  * Optical: Rescaled from 0–10,000 surface reflectance to `[0, 1]`.
  * SAR: Normalized backscatter from dB range `[-50, 20]` to `[0, 1]` with clipping.
* **Z-Score Normalization**: Applied per-channel mean/std normalization to prevent modality dominance and ensure numerical stability during training.
* **Synchronized Spatial Augmentations**: Implemented joint horizontal/vertical flips and 90° rotations applied simultaneously to both modalities to preserve spatial correspondence.

### 2. Deep Learning Model Architectures (`models/`)
Implemented a unified wrapper (`CrossModalFeatureExtractor`) supporting three interchangeable backbones:
* **Dual-Stream ResNet-18 (`models/resnet_backbone.py`)**: Dedicated residual stream per modality. **(Best Performing Architecture)**.
* **Multi-Modal Vision Transformer (`models/vit_backbone.py`)**: Dedicated patch embedders with a shared 6-layer Transformer encoder (`d_model=384`, `nhead=6`).
* **DOFA - Dynamic One-For-All (`models/dofa.py`)**: Remote sensing foundation model utilizing a `DynamicWavelengthEmbedder` that computes convolution weights on-the-fly from physical waveband inputs (nm).
* **Projection Head & L2 Normalization**: 2-layer MLP (`384 -> 512 -> 512`) with LayerNorm and GELU, outputting L2-normalized unit vectors.

### 3. Contrastive Learning Loss (`models/feature_extractor.py`)
* **Symmetric InfoNCE Loss**: OpenAI CLIP-style dual cross-entropy loss aligning Optical-to-SAR and SAR-to-Optical similarity matrices.
* **Learnable Logit Scale**: Dynamic temperature parameter (`logit_scale`) clamped between 1.0 and 100.0 to prevent gradient explosion.

### 4. Vector Database Engine (`vector_db/`)
* **FAISS VectorStore (`vector_db/faiss_indexer.py`)**: High-performance similarity search engine utilizing `FAISS IndexFlatIP` (Cosine Similarity for unit vectors).
* **Decoupled Metadata Storage**: Maintains an ordered `index_order` list mapping FAISS positions directly to `patch_id` keys in `metadata.csv`, avoiding redundant JSON blobs.
* **Pure PyTorch/NumPy Fallback**: Automatic fallback to dot-product search if FAISS is not installed.
* **Collection Persistence**: `save_collection()` and `load_collection()` for indexing and loading disk-backed vector collections (`vector_db/collections/`).

### 5. Checkpoints & Benchmark Results (`models/checkpoints/`)
Models were trained for up to 100 epochs on Kaggle dual Tesla T4 GPUs with Automatic Mixed Precision (AMP).

| Metric | Optical -> SAR | SAR -> Optical | Average |
|---|---|---|---|
| **Best Recall@1 (R@1)** | **51.3%** | **51.0%** | **51.15%** |
| **Recall@5 (R@5)** | **79.3%** | **79.5%** | — |
| **Mean Reciprocal Rank (MRR)** | **0.639** | — | — |

*Saved Model Weights*:
* `models/checkpoints/best_resnet_model.pt` (62.8 MB) — **Primary deployment target**
* `models/checkpoints/best_vit_model.pt` (46.8 MB)
* `models/checkpoints/best_dofa_model.pt` (237.5 MB)

---

## 🏗 System Architecture & Handoff Guide

```
┌────────────────────────┐      ┌─────────────────────────┐
│ Query Satellite Image  │      │ Target Modality Corpus  │
│ (Optical or SAR GeoTIFF)│      │ (Optical / SAR Patches) │
└───────────┬────────────┘      └────────────┬────────────┘
            │                                │
            ▼                                ▼
┌────────────────────────┐      ┌─────────────────────────┐
│ Feature Extractor      │      │ Vector DB Indexer       │
│ (CrossModalFeatureExt) │      │ (FAISS IndexFlatIP)     │
└───────────┬────────────┘      └────────────┬────────────┘
            │ 512-D Embedding                │ 512-D Indexed Vectors
            └───────────────┬────────────────┘
                            ▼
                ┌───────────────────────┐
                │ FAISS Cosine Search   │
                └───────────┬───────────┘
                            ▼
                ┌───────────────────────┐
                │ Top-K Similar Patches │
                │ + Geo Metadata Lookup │
                └───────────────────────┘
```

---

### 🛠 Guide for Backend Engineers (`backend/`)

The backend API service will sit between the user-facing web app and the ML inference engine.

#### 1. How to Load the Model & Execute Feature Extraction
```python
import torch
import numpy as np
from models import CrossModalFeatureExtractor
from datasets.dataset import S2_MEAN, S2_STD, S1_MEAN, S1_STD

# 1. Initialize & Load Checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CrossModalFeatureExtractor(
    backbone_type="resnet",
    embed_dim=384,
    output_dim=512
).to(device)
model.load_checkpoint("models/checkpoints/best_resnet_model.pt")
model.eval()

# 2. Extract Features from Preprocessed Tensor (Shape: [1, C, 256, 256])
with torch.no_grad():
    # modality: "optical" (4 channels) or "sar" (2 channels)
    query_vector = model.extract_features(image_tensor.to(device), modality="optical")
    # Returns numpy array of shape (1, 512), L2-normalized
```

#### 2. How to Load Vector DB & Execute Search
```python
from vector_db import VectorStore

# Load pre-built FAISS index collection (contains both Optical and SAR embeddings)
store = VectorStore.load_collection("vector_db/collections/real_collection")

# Execute Top-K search
# returns (similarity_scores, faiss_indices, patch_ids)
distances, indices, patch_ids = store.search(query_vector, top_k=5)

# Resolve patch_ids to full metadata records (paths, coordinates, split)
metadata_df = store.lookup(patch_ids)
```

#### 3. Recommended API Endpoint Schema (`backend/`)
We recommend implementing a **FastAPI** service with the following endpoints:
* `POST /api/v1/search`: Accepts query image upload (or `patch_id`), query modality (`optical` | `sar`), target modality (`optical` | `sar`), and `top_k` (default: 5). Returns array of matched images with similarity scores and latitude/longitude metadata.
* `POST /api/v1/index/build`: Admin endpoint to re-index candidate datasets or add new patches into FAISS storage.
* `GET /api/v1/health`: Healthcheck & GPU availability verification.

---

### 💻 Guide for Frontend Engineers (`frontend/`)

The frontend application should provide an intuitive UI for remote sensing analysts and users to query satellite data.

#### Key UI Requirements & Features
1. **Query Input Selector**:
   * Drag-and-drop or upload area for satellite images (GeoTIFF / PNG / JPEG preview).
   * Option to choose a sample patch from the dataset gallery by `patch_id`.
   * Radio button / Toggle for **Query Modality** (`Optical (Sentinel-2)` vs `SAR (Sentinel-1)`).
2. **Search Parameters**:
   * Slider for `Top-K` retrieval count (range: 1 to 20).
   * Modality filter: Retrieve opposite modality (Cross-Modal) or same modality (Intra-Modal).
3. **Results Gallery View**:
   * Display Query Image alongside Top-K retrieved result cards.
   * Visual indicator of **Similarity Score** (e.g. `89.4% Match`).
   * Display spatial metadata for each match: `patch_id`, `latitude`, `longitude`, `parent_scene`, and acquisition time difference.
4. **Image Rendering Helper**:
   * Sentinel-2 GeoTIFFs have 4 bands (RGB + NIR). Render RGB bands (channels 0, 1, 2) for standard preview.
   * Sentinel-1 GeoTIFFs have 2 bands (VV, VH). Render VV backscatter as grayscale or dual-polarization false color.

---

### 🐳 Guide for DevOps & Containerization (`docker/`)

* **Base Environment**: Python 3.13, CUDA 12.x compatible PyTorch.
* **Dependencies**: Listed in `requirements.txt` and `pyproject.toml`.
* **Recommended Docker setup**:
  * `docker/Dockerfile.backend`: Multi-stage build for FastAPI backend server with PyTorch & FAISS-CPU.
  * `docker/Dockerfile.frontend`: Node.js / React / Next.js static build or dev server.
  * `docker-compose.yml`: Mounts volume for `models/checkpoints/` and `vector_db/collections/`.

---

## 📁 Repository Structure

```
cross-modal-satellite-image-retrieval/
├── README.md                       # Project overview & engineering handoff (this file)
├── DOCUMENTATION.md                # Comprehensive technical specification & loss formulas
├── train.py                        # CLI training script (InfoNCE loss, metrics logging)
├── pyproject.toml                  # Dependencies & environment configuration (uv / pip)
├── requirements.txt                # Standard pip requirements
│
├── models/                         # Model Architectures & Feature Extraction
│   ├── feature_extractor.py        # CrossModalFeatureExtractor, ProjectionHead, SymmetricInfoNCELoss
│   ├── resnet_backbone.py          # DualResNetBackbone (Best performing model)
│   ├── vit_backbone.py             # MultiModalViT (Vision Transformer)
│   ├── dofa.py                     # DOFABackbone (Dynamic One-For-All foundation backbone)
│   └── checkpoints/                # Saved model weights (.pt files)
│       ├── best_resnet_model.pt    # Main checkpoint (51.15% Avg R@1)
│       ├── best_vit_model.pt
│       └── best_dofa_model.pt
│
├── datasets/                       # Data Pipeline & Normalization
│   ├── dataset.py                  # PairedSatelliteDataset & get_dataloaders()
│   └── preview.py                  # Visual quality control helper
│
├── vector_db/                      # FAISS Vector Indexing & Search Engine
│   ├── faiss_indexer.py            # VectorStore class (FAISS IndexFlatIP + PyTorch fallback)
│   └── collections/                # Disk-persisted vector collections (testing_1, etc.)
│
├── notebooks/                      # Experiments & Benchmark Notebooks
│   ├── resnet_model_training.ipynb # ResNet-18 training notebook (100 epochs, Kaggle T4x2)
│   ├── feature_extractor.ipynb     # Interactive vector retrieval demo
│   └── evaluate_test_dataset.ipynb # Evaluation metrics visualization
│
├── backend/                        # [OPEN TASK] FastAPI API server implementation
├── frontend/                       # [OPEN TASK] Web application UI implementation
├── docker/                         # [OPEN TASK] Docker container configs
└── configs/                        # [OPEN TASK] Environment & service configuration files
```

---

## ⚡ Quickstart: Local Setup & Demo

### 1. Environment Installation
Using `uv` (recommended) or standard `pip`:

```bash
# Clone the repository
git clone https://github.com/AdiXjaiswal/cross-modal-satellite-image-retrieval.git
cd cross-modal-satellite-image-retrieval

# Create and activate virtual environment
python -m venv .venv
# On Windows PowerShell:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```
> [!IMPORTANT]
> Download the model weights from [Kaggle](https://www.kaggle.com/models/dozeradi007/resnet-model-for-cross-modal-retireval) and move them to `models/checkpoints/`.

### 2. Feature Extraction & Vector Search Demo

> **Note**: The pre-indexed collection `real_collection` (`vector_db/collections/real_collection/`) contains L2-normalized 512-D embeddings for **both Optical and SAR** image patches. You can load it directly from disk for instant cross-modal similarity search.

```python
import torch
import numpy as np
from models import CrossModalFeatureExtractor
from vector_db import VectorStore

# 1. Load Trained Model Checkpoint
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CrossModalFeatureExtractor(backbone_type="resnet", output_dim=512).to(device)
model.load_checkpoint("models/checkpoints/best_resnet_model.pt")
model.eval()

# 2. Load Pre-indexed Vector Collection ('real_collection' with both Optical & SAR embeddings)
store = VectorStore.load_collection("vector_db/collections/real_collection")

# 3. Perform Cross-Modal Query Search
# Example: Query an Optical image tensor (1, 4, 256, 256) to retrieve Top-5 matches in vector DB
query_optical = torch.randn(1, 4, 256, 256).to(device)

with torch.no_grad():
    query_embedding = model.extract_features(query_optical, modality="optical")

# Search FAISS index for Top-5 most similar vectors
distances, indices, matched_patch_ids = store.search(query_embedding, top_k=5)
print("Top-5 Matched Patch IDs:", matched_patch_ids)
print("Cosine Similarity Scores:", distances)

# Resolve matched_patch_ids to full metadata records (paths, coordinates, split)
if store.metadata_csv_path:
    results_df = store.lookup(matched_patch_ids)
    print(results_df[["patch_id", "optical_path", "sar_path"]])
```

### 3. Train CLI Script
```bash
python train.py \
    --metadata_csv "path/to/metadata.csv" \
    --backbone resnet \
    --epochs 100 \
    --batch_size 32 \
    --lr 5e-4 \
    --save_path "models/checkpoints/best_resnet_model.pt"
```

---

## 📄 License & References
* **License**: MIT
* **Reference Papers**:
  * OpenAI CLIP: *Learning Transferable Visual Models From Natural Language Supervision* (Radford et al., 2021)
  * DOFA Foundation Model: *DOFA: Dynamic One-For-All Network for Building Foundation Models in Remote Sensing* (Zhu et al., 2024)
