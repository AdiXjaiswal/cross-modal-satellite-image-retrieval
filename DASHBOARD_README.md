# TerraLink — Dashboard integration
Companion web interface for the original cross-modal satellite retrieval project. The existing model training files, original backend API, index builder, retrieval module, notebooks and vector DB remain unchanged. `backend/dashboard.py` is an **additional integration service** that exposes the dashboard's API contract, reuses the original trained-model architecture and normalization, and builds a fresh FAISS cosine-search index from the configured images and metadata. Team review should decide whether to consolidate the APIs later.

## Local model and dataset
The repository does not distribute checkpoint weights or satellite images. Obtain team-approved files:
- Model: [ResNet model for cross modal retrieval](https://www.kaggle.com/models/dozeradi007/resnet-model-for-cross-modal-retireval). Put the team's selected `best_resnet_model_3.pt` at `backend/checkpoints/best_resnet_model_3.pt`, or set `SATELLITE_CHECKPOINT`.
- Dataset: [Paired Optical-SAR Sentinel-1 & 2-images](https://www.kaggle.com/datasets/dozeradi007/paired-optical-sar-sentinel-12-images). Extract the folder containing the CSV and test/train/val TIFF directories. Set `SATELLITE_DATASET` to that directory.
- For a small pilot, a local `demo_data/` can contain `metadata.csv` and matching TIFFs in e.g. `test/optical/` and `test/sar/`. Files are discovered by patch ID and actual band count. Only one image per modality and patch ID is allowed. Default split is test.
- Images/metadata page indicates CC BY-SA 4.0; model page indicates MIT. Preserve provenance. Do not commit checkpoint binaries, raw imagery, .venv, node_modules, or personal credentials.

## Run the dashboard
The React/Vite source and a small prebuilt frontend are deliberately included so that the local dashboard can run without a Node build step on older supported workstations. If you edit React/CSS, regenerate `frontend/dist` and commit the updated source plus build together.

Use Python 3.12 in an isolated environment on compatible Linux/macOS/Windows. Standard pip setup (official wheel platforms):
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dashboard.txt
```
For Intel macOS Monterey (tested by the dashboard author with the Conda environment, not PyPI), the original `torch==2.9.1` pip pin is incompatible. Use Conda-forge instead:
```bash
conda create -n terralink --override-channels -c conda-forge python=3.12 "pytorch-cpu>=2.10,!=2.14.0,!=2.14.1" numpy pandas rasterio faiss-cpu pillow fastapi uvicorn python-multipart httpx -y
conda activate terralink
```
If an existing `terralink` environment already works, activate it rather than recreating it. The Windows venv activation command is `.\.venv\Scripts\Activate.ps1`. Python 3.12 Linux CPU with torch 2.9.1 and Intel macOS with torch 2.15.0 were tested in initial pilot runs. Only load the team's trusted checkpoint; this application does not accept model file uploads.

From the repository root (macOS/Linux):
```bash
export SATELLITE_DATASET="/absolute/path/to/cross_modal_dataset"
export SATELLITE_CHECKPOINT="/absolute/path/to/best_resnet_model_3.pt"
export SATELLITE_SPLIT=test
python -m uvicorn backend.dashboard:app --host 127.0.0.1 --port 8000
```
If you have populated the default local `demo_data/` and checkpoint paths, the first two exports are optional. The Windows equivalent sets environment variables using PowerShell's `$env:SATELLITE_DATASET`, etc. Wait for startup, then visit http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/docs. This service is for localhost testing; public deployment and authentication are outside this contribution. The original backend can still run separately; do not start both on the same port.

To rebuild the frontend (requires a Node version compatible with the Vite version in `frontend/package-lock.json`):
```bash
cd frontend
npm ci
npm run build
cd ..
```

## Dashboard contract
| UI function | Endpoint |
|---|---|
| Model/index and runtime status | GET /api/health |
| Metadata and active gallery | GET /api/dataset |
| Render actual GeoTIFF preview | GET /api/preview/{pid}/{modality} |
| Raw sample file | GET /api/image/{pid}/{modality} |
| Uploaded image search | POST /api/search?modality=optical&top_k=5 (multipart file) |
| Sample search | POST /api/search/sample/{pid}?modality=sar&top_k=5 |
| Joint embedding PCA | GET /api/embedding |

The dashboard uses same-origin URLs (development Vite proxy, production FastAPI static files). Model/index initialization is measured separately. Actual query stages use measured preprocessing, model inference, FAISS, preview and API handler timings; browser capture also includes HTTP and image decode. Cosine similarity is not a confidence probability. The gallery's active pair/scene count and the pilot status are displayed, not inferred from the full metadata. Map tiles need internet; retrieval and previews work locally.

## Testing and review
With the service running in one terminal, run in a second terminal using the same Python environment:
```bash
python evaluation/test_api.py
python evaluation/benchmark.py --samples 10 --repetitions 3 --top-k 5 --out evaluation/macbook
```
The first script verifies both modalities, ranking and K behavior, error validation, previews, PCA and static serving. The benchmark excludes one warm-up per direction and produces raw CSV and JSON in the chosen output directory. Browser functional test (optional; assumes the 10-pair pilot): install Playwright and Chromium then run `python evaluation/test_browser.py` while the API is running. Use the Performance tab for browser measurement and report CSV export. Full dataset evaluation must use a verified held-out split and representative gallery. Initial 10 pairs are one scene only; pilot Recall@5 is not full-dataset accuracy.

Team review checklist: compare dashboard API with the existing backend; confirm checkpoint and dataset version; build source and run the API tests on a clean clone; test both search directions and image preview in a browser; then review the PR before merging. The original backend and training code are intentionally untouched.
