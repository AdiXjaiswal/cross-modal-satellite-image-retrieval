
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = (
    PROJECT_ROOT
    / "backend"
    / "vector_store"
    / "full_train_index"
)

VECTORS_PATH = INDEX_PATH / "vectors.npy"
INDEX_ORDER_PATH = INDEX_PATH / "index_order.json"
INDEX_METADATA_PATH = INDEX_PATH / "metadata.csv"

_vectors = None
_index_order = None
_metadata = None


def load_resources():
    """Load the backend-specific embedding index once."""
    global _vectors, _index_order, _metadata

    if _vectors is None:
        if not VECTORS_PATH.is_file():
            raise FileNotFoundError(
                f"Vector file not found: {VECTORS_PATH}"
            )

        if not INDEX_ORDER_PATH.is_file():
            raise FileNotFoundError(
                f"Index ID file not found: {INDEX_ORDER_PATH}"
            )

        if not INDEX_METADATA_PATH.is_file():
            raise FileNotFoundError(
                f"Index metadata not found: {INDEX_METADATA_PATH}"
            )

        vectors = np.load(VECTORS_PATH).astype(
            np.float32, copy=False
        )

        with INDEX_ORDER_PATH.open(
            "r", encoding="utf-8"
        ) as file:
            index_order = json.load(file)

        metadata = pd.read_csv(INDEX_METADATA_PATH)

        if vectors.ndim != 2:
            raise ValueError("Vectors must be a 2D matrix.")

        if vectors.shape[1] != 512:
            raise ValueError(
                f"Expected 512-D vectors, got {vectors.shape[1]}."
            )

        if len(vectors) != len(index_order):
            raise ValueError(
                "Vector count does not match index ID count."
            )

        if len(set(index_order)) != len(index_order):
            raise ValueError("Index contains duplicate IDs.")

        required_columns = {
            "patch_id",
            "optical_path",
            "sar_path",
            "split",
            "longitude",
            "latitude",
        }

        missing = required_columns - set(metadata.columns)

        if missing:
            raise ValueError(
                f"Metadata is missing columns: {sorted(missing)}"
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Index contains invalid vector values.")

        metadata = metadata.drop_duplicates(
            subset=["patch_id"]
        ).set_index("patch_id", drop=False)

        _vectors = vectors
        _index_order = index_order
        _metadata = metadata

    return _vectors, _index_order, _metadata


def retrieve_similar_images(
    query_embedding,
    modality: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Optical query -> SAR results.
    SAR query -> optical results.
    """
    if modality not in ("optical", "sar"):
        raise ValueError("Modality must be 'optical' or 'sar'.")

    if not isinstance(top_k, int) or isinstance(top_k, bool):
        raise ValueError("top_k must be an integer.")

    if not 1 <= top_k <= 20:
        raise ValueError("top_k must be between 1 and 20.")

    vectors, index_order, metadata = load_resources()

    query = np.asarray(
        query_embedding, dtype=np.float32
    ).reshape(-1)

    if query.size != vectors.shape[1]:
        raise ValueError(
            f"Expected {vectors.shape[1]} embedding values; "
            f"received {query.size}."
        )

    if not np.isfinite(query).all():
        raise ValueError("Query embedding contains invalid values.")

    query_norm = np.linalg.norm(query)

    if query_norm == 0:
        raise ValueError("Query embedding has zero magnitude.")

    query = query / query_norm

    target_suffix = "_sar" if modality == "optical" else "_opt"
    result_modality = "sar" if modality == "optical" else "optical"

    candidate_indices = []
    candidate_rows = []

    for index, vector_id in enumerate(index_order):
        vector_id = str(vector_id)

        if not vector_id.endswith(target_suffix):
            continue

        patch_id = vector_id[:-len(target_suffix)]

        if patch_id not in metadata.index:
            continue

        row = metadata.loc[patch_id]

        optical_path = Path(str(row["optical_path"]))
        sar_path = Path(str(row["sar_path"]))

        if not optical_path.is_file() or not sar_path.is_file():
            continue

        candidate_indices.append(index)
        candidate_rows.append(row)

    if not candidate_indices:
        return []

    candidate_vectors = vectors[candidate_indices]
    norms = np.linalg.norm(candidate_vectors, axis=1)
    valid = norms > 0

    candidate_vectors = candidate_vectors[valid]
    norms = norms[valid]
    candidate_rows = [
        row
        for row, is_valid in zip(candidate_rows, valid)
        if is_valid
    ]

    if len(candidate_vectors) == 0:
        return []

    similarities = (candidate_vectors / norms[:, None]) @ query
    ranked_indices = np.argsort(similarities)[::-1][:top_k]

    results = []

    for rank_index in ranked_indices:
        row = candidate_rows[int(rank_index)]

        results.append({
            "patch_id": str(row["patch_id"]),
            "similarity": float(similarities[rank_index]),
            "query_modality": modality,
            "result_modality": result_modality,
            "optical_path": str(row["optical_path"]),
            "sar_path": str(row["sar_path"]),
            "split": str(row["split"]),
            "longitude": float(row["longitude"]),
            "latitude": float(row["latitude"]),
        })

    return results