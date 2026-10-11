from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from backend.inference import generate_embedding
from backend.retrieval import retrieve_similar_images

app = FastAPI(title="Satellite Image Retrieval API")

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
ALLOWED_EXTENSIONS = {".tif", ".tiff"}


async def read_upload(file: UploadFile) -> tuple[str, bytes]:
    """Validate an upload and read it within the configured size limit."""
    try:
        filename = file.filename or ""
        extension = Path(filename).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail="Upload a multispectral TIFF (.tif or .tiff) image.",
            )

        content = await file.read(MAX_FILE_SIZE + 1)

        if not content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty.",
            )

        if len(content) > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=413,
                detail="File size must be 10 MB or less.",
            )

        return filename, content
    finally:
        await file.close()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "message": "Satellite Image Retrieval API is running",
    }


@app.post("/upload-image")
async def upload_image(file: UploadFile = File(...)):
    filename, content = await read_upload(file)

    return {
        "message": "Image received and validated successfully.",
        "filename": filename,
        "size_bytes": len(content),
        "status": "ready_for_processing",
        "note": "This endpoint validates the upload only. Use /search for retrieval.",
    }


@app.post("/search")
async def search_similar_images(
    file: UploadFile = File(...),
    modality: str = Query(
        ...,
        description="Uploaded image modality: optical or sar",
    ),
    top_k: int = Query(5, ge=1, le=20),
):
    if modality not in ("optical", "sar"):
        raise HTTPException(
            status_code=400,
            detail="modality must be 'optical' or 'sar'.",
        )

    filename, content = await read_upload(file)

    try:
        embedding = generate_embedding(content, modality)
        results = retrieve_similar_images(
            query_embedding=embedding,
            modality=modality,
            top_k=top_k,
        )
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "query": {
            "filename": filename,
            "modality": modality,
            "embedding_dimensions": len(embedding),
        },
        "result_modality": "sar" if modality == "optical" else "optical",
        "count": len(results),
        "results": results,
    }
