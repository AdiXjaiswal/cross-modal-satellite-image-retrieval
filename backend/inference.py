
from pathlib import Path
from typing import Literal

import numpy as np
import rasterio
import torch
from rasterio.io import MemoryFile

from datasets.dataset import (
    S2_REFLECTANCE_SCALE,
    S1_DB_MIN,
    S1_DB_MAX,
    S2_MEAN,
    S2_STD,
    S1_MEAN,
    S1_STD,
)
from models.feature_extractor import CrossModalFeatureExtractor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "backend" / "checkpoints" / "resnet_pilot.pt"

_model = None


def load_model():
    """Load the existing model checkpoint once."""
    global _model

    if _model is None:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )

        model = CrossModalFeatureExtractor(
            backbone_type=checkpoint["backbone_type"],
            output_dim=checkpoint["output_dim"],
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True,
        )
        model.eval()
        _model = model

    return _model


def generate_embedding(
    image_bytes: bytes,
    modality: Literal["optical", "sar"],
) -> list[float]:
    """Convert a multispectral TIFF into a 512-D embedding."""

    if modality not in ("optical", "sar"):
        raise ValueError("Modality must be 'optical' or 'sar'.")

    expected_bands = 4 if modality == "optical" else 2

    # Read TIFF directly from memory; no temporary image file is needed.
    with MemoryFile(image_bytes) as memory_file:
        with memory_file.open() as image:
            if image.count != expected_bands:
                raise ValueError(
                    f"{modality} image must have {expected_bands} bands; "
                    f"received {image.count}."
                )

            if image.width != 256 or image.height != 256:
                raise ValueError(
                    "Image must be 256 x 256 pixels."
                )

            array = image.read().astype(np.float32)

    # Apply the same scaling and normalization as the dataset pipeline.
    if modality == "optical":
        array = array / S2_REFLECTANCE_SCALE
        array = (array - S2_MEAN.numpy()) / S2_STD.numpy()
    else:
        array = (array - S1_DB_MIN) / (S1_DB_MAX - S1_DB_MIN)
        array = np.clip(array, 0.0, 1.0)
        array = (array - S1_MEAN.numpy()) / S1_STD.numpy()

    if not np.isfinite(array).all():
        raise ValueError("Image contains invalid numeric values.")

    tensor = torch.from_numpy(
        np.ascontiguousarray(array)
    ).unsqueeze(0)

    model = load_model()

    with torch.inference_mode():
        embedding = model.extract_features(
            tensor,
            modality=modality,
        )

    return embedding[0].cpu().tolist()