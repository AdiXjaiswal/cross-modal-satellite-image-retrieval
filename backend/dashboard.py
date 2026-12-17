"""Self-contained measured retrieval service for the research dashboard.
Uses the original checkpoint, preprocessing constants and encoders without retraining.
"""
import csv
import io
import math
import os
import platform
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from threading import Lock

import faiss
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import torch
from PIL import Image
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles

from models.feature_extractor import CrossModalFeatureExtractor
from datasets.dataset import (S2_REFLECTANCE_SCALE, S2_MEAN, S2_STD, S1_DB_MIN, S1_DB_MAX, S1_MEAN, S1_STD)

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("SATELLITE_DATASET", ROOT / "demo_data")).expanduser().resolve()
CHECKPOINT = Path(os.getenv("SATELLITE_CHECKPOINT", ROOT / "backend/checkpoints/best_resnet_model_3.pt")).expanduser().resolve()
SPLIT = os.getenv("SATELLITE_SPLIT", "test")
LIMIT = int(os.getenv("SATELLITE_LIMIT", "0"))
THREADS = int(os.getenv("SATELLITE_THREADS", "4"))
MAX_FILE = 10 * 1024 * 1024
MODALITIES = ("optical", "sar")
LOCK = Lock()


def ms(start):
    return round((perf_counter() - start) * 1000, 3)


def read_image(content: bytes, modality):
    if modality not in MODALITIES:
        raise ValueError("Choose optical or SAR.")
    with MemoryFile(content) as mem:
        with mem.open() as src:
            expected = 4 if modality == "optical" else 2
            if src.driver != "GTiff" or src.count != expected or (src.width, src.height) != (256, 256):
                raise ValueError(f"Expected a 256 × 256 GeoTIFF with {expected} bands for {modality}.")
            arr = src.read().astype(np.float32)
    # Match the original SAR preprocessing lower bound.
    if modality == "sar":
        arr[np.isneginf(arr)] = S1_DB_MIN

    if not np.isfinite(arr).all():
        raise ValueError("The image contains non-finite values.")
    return arr


def normalize(arr, modality):
    if modality == "optical":
        arr = (arr / S2_REFLECTANCE_SCALE - S2_MEAN.numpy()) / S2_STD.numpy()
    else:
        arr = np.clip((arr - S1_DB_MIN) / (S1_DB_MAX - S1_DB_MIN), 0, 1)
        arr = (arr - S1_MEAN.numpy()) / S1_STD.numpy()
    return torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0)


def preview_png(arr, modality):
    # Display-only percentile stretch; model input remains the original normalized TIFF.
    data = arr[:3] if modality == "optical" else arr[:1]
    channels = []
    for band in data:
        lo, hi = np.percentile(band, [2, 98])
        channels.append(np.uint8(np.clip((band-lo)/max(hi-lo, 1e-6), 0, 1)*255))
    image = Image.fromarray(np.stack(channels, -1) if modality == "optical" else channels[0])
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def discover():
    with (DATA / "metadata.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    required = {"patch_id", "split", "longitude", "latitude", "parent_scene_id"}
    if not rows or required - rows[0].keys():
        raise ValueError("metadata.csv is missing required fields.")
    files = {m: {} for m in MODALITIES}
    for p in sorted(DATA.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".tif", ".tiff"):
            continue
        try:
            with rasterio.open(p) as src:
                typ = {4:"optical", 2:"sar"}.get(src.count)
                if typ and (src.width, src.height) == (256, 256):
                    relative = p.relative_to(DATA)
                    # Prefer split-specific directory when present; reject duplicate modality IDs.
                    if p.stem in files[typ]:
                        raise ValueError(f"Duplicate {typ} patch file: {p.stem}")
                    files[typ][p.stem] = p
        except rasterio.errors.RasterioError:
            continue
    records = []
    seen = set()
    for row in rows:
        pid = row["patch_id"]
        if pid in seen:
            raise ValueError(f"Duplicate metadata patch ID: {pid}")
        seen.add(pid)
        if row["split"] != SPLIT or not all(pid in files[m] for m in MODALITIES):
            continue
        geo = [float(row["latitude"]),float(row["longitude"])]
        if not all(math.isfinite(x) for x in geo):
            raise ValueError(f"Invalid coordinates for {pid}")
        records.append({**row, "latitude":geo[0], "longitude":geo[1], "paths":{m:files[m][pid] for m in MODALITIES}})
    if LIMIT:
        records = records[:LIMIT]
    if not records:
        raise ValueError(f"No complete matching TIFF pairs in {DATA} with split {SPLIT}.")
    return rows, records


class Engine:
    def __init__(self):
        started = perf_counter()
        torch.set_num_threads(max(1, THREADS))
        faiss.omp_set_num_threads(max(1, THREADS))
        checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
        self.model = CrossModalFeatureExtractor(backbone_type=checkpoint["backbone_type"], output_dim=checkpoint["output_dim"])
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.backbone = checkpoint["backbone_type"]
        self.dimension = checkpoint["output_dim"]
        self.rows, self.records = discover()
        self.by_id = {r["patch_id"]:r for r in self.records}
        self.indexes = {}
        self.vectors = {}
        for m in MODALITIES:
            vectors = []
            for r in self.records:
                a = read_image(r["paths"][m].read_bytes(), m)
                vectors.append(self.encode(normalize(a, m), m)[0])
            matrix = np.ascontiguousarray(np.stack(vectors), dtype=np.float32)
            faiss.normalize_L2(matrix)
            index = faiss.IndexFlatIP(self.dimension)
            index.add(matrix)
            self.indexes[m] = index
            self.vectors[m] = matrix
        self.initialization_ms = ms(started)

    def encode(self, tensor, modality):
        with torch.inference_mode():
            return np.ascontiguousarray(self.model.extract_features(tensor, modality).numpy(), dtype=np.float32)

    def search(self, content, modality, top_k, filename, known_id=None):
        start = perf_counter()
        with LOCK:
            preprocess_start = perf_counter()
            arr = read_image(content, modality)
            tensor = normalize(arr, modality)
            pre = ms(preprocess_start)
            infer_start = perf_counter()
            embedding = self.encode(tensor, modality)
            faiss.normalize_L2(embedding)
            if not np.isfinite(embedding).all():
                raise ValueError("Model returned an invalid embedding.")
            infer = ms(infer_start)
            target = "sar" if modality == "optical" else "optical"
            search_start = perf_counter()
            scores, indices = self.indexes[target].search(embedding, min(top_k, len(self.records)))
            search = ms(search_start)
            results = []
            for rank,(score,i) in enumerate(zip(scores[0], indices[0]), 1):
                r = self.records[int(i)]
                results.append({**public_record(r), "rank":rank, "similarity":float(np.clip(score,-1,1)), "result_modality":target})
            png_start = perf_counter()
            import base64
            preview = "data:image/png;base64,"+base64.b64encode(preview_png(arr,modality)).decode("ascii")
            preview_time = ms(png_start)
        return {"query":{"filename":filename, "patch_id":known_id, "modality":modality, "preview":preview, "embedding_dimensions":self.dimension},
                "result_modality":target,"count":len(results),"top_k":top_k,"results":results,
                "timing":{"preprocessing_ms":pre,"inference_ms":infer,"search_ms":search,"preview_ms":preview_time,"pipeline_ms":ms(start)}}


def public_record(r):
    pid = r["patch_id"]
    return {**{k:r.get(k) for k in ("patch_id","parent_scene_id","latitude","longitude","split","s1_date","s2_date","time_diff_days")},
            "optical_preview":f"/api/preview/{pid}/optical", "sar_preview":f"/api/preview/{pid}/sar"}


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine()
    yield

app = FastAPI(title="Cross-Modal Satellite Retrieval", lifespan=lifespan)


def engine():
    return app.state.engine


def record(pid):
    r = engine().by_id.get(pid)
    if r is None:
        raise HTTPException(404, "Patch not in active gallery.")
    return r


@app.get("/api/health")
def health():
    e = engine()
    return {"status":"ready","model":e.backbone,"checkpoint":CHECKPOINT.name,"dimensions":e.dimension,"index":"FAISS IndexFlatIP",
            "active_pairs":len(e.records),"active_scenes":len({r["parent_scene_id"] for r in e.records}),
            "metadata_pairs":len(e.rows),"split":SPLIT,"pilot":len(e.records)<sum(r["split"]==SPLIT for r in e.rows),
            "initialization_ms":e.initialization_ms,"device":"CPU","threads":THREADS,"platform":platform.platform(),
            "processor":platform.processor() or platform.machine(),"python":platform.python_version(),"torch":torch.__version__,"faiss":faiss.__version__}


@app.get("/api/dataset")
def dataset():
    e=engine()
    counts = {s:sum(r["split"]==s for r in e.rows) for s in ("train","val","test")}
    return {"total":len(e.rows),"scene_count":len({r["parent_scene_id"] for r in e.rows}),
            "splits":counts,"active_pairs":len(e.records),"active_split":SPLIT,
            "active_scenes":len({r["parent_scene_id"] for r in e.records}),
            "samples":[public_record(r) for r in e.records]}


@app.get("/api/preview/{pid}/{modality}")
def preview(pid:str, modality:str):
    if modality not in MODALITIES:
        raise HTTPException(400,"Invalid modality.")
    r=record(pid)
    return Response(preview_png(read_image(r["paths"][modality].read_bytes(),modality),modality), media_type="image/png", headers={"Cache-Control":"no-store"})


@app.get("/api/image/{pid}/{modality}")
def image(pid:str, modality:str):
    if modality not in MODALITIES: raise HTTPException(400,"Invalid modality.")
    return FileResponse(record(pid)["paths"][modality],filename=f"{pid}_{modality}.tiff",media_type="image/tiff")


def run_search(content, modality, top_k, filename, known_id=None):
    if modality not in MODALITIES:
        raise HTTPException(400,"Modality must be optical or sar.")
    try:
        return engine().search(content,modality,top_k,filename,known_id)
    except (ValueError,rasterio.errors.RasterioError) as exc:
        raise HTTPException(400,str(exc)) from exc


@app.post("/api/search")
async def search(file: UploadFile=File(...), modality:str=Query(...), top_k:int=Query(5,ge=1,le=20)):
    start=perf_counter()
    try:
        if Path(file.filename or "").suffix.lower() not in (".tif",".tiff"):
            raise HTTPException(400,"Upload a .tif or .tiff file.")
        data=await file.read(MAX_FILE+1)
        if not data: raise HTTPException(400,"Empty image.")
        if len(data)>MAX_FILE: raise HTTPException(413,"Image exceeds 10 MB.")
        read_ms=ms(start)
        # Execute CPU-bound inference outside the asynchronous event loop.
        from starlette.concurrency import run_in_threadpool
        response=await run_in_threadpool(run_search,data,modality,top_k,file.filename)
        response["timing"].update(input_read_ms=read_ms,api_handler_ms=ms(start))
        return response
    finally:
        await file.close()


@app.post("/api/search/sample/{pid}")
def search_sample(pid:str, modality:str=Query(...), top_k:int=Query(5,ge=1,le=20)):
    start=perf_counter()
    if modality not in MODALITIES: raise HTTPException(400,"Invalid modality.")
    r=record(pid)
    path=r["paths"][modality]
    data=path.read_bytes()
    read_ms=ms(start)
    response=run_search(data,modality,top_k,path.name,pid)
    response["timing"].update(input_read_ms=read_ms,api_handler_ms=ms(start))
    return response


@app.get("/api/embedding")
def embedding():
    e=engine()
    # Fit one PCA projection to both modality vectors to retain a common plane.
    values=np.concatenate([e.vectors[m] for m in MODALITIES],axis=0)
    centered=values-values.mean(axis=0)
    _,_,vt=np.linalg.svd(centered,full_matrices=False)
    xy=centered@vt[:2].T
    return {"method":"joint PCA", "points":[{"patch_id":r["patch_id"],"modality":m,"x":float(xy[j*len(e.records)+i,0]),"y":float(xy[j*len(e.records)+i,1])}
        for j,m in enumerate(MODALITIES) for i,r in enumerate(e.records)]}

DIST=ROOT/"frontend/dist"
if DIST.is_dir():
    app.mount("/",StaticFiles(directory=DIST,html=True),name="dashboard")
