
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets.dataset import PairedSatelliteDataset
from backend.inference import load_model, CHECKPOINT_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "backend" / "vector_store" / "train_index"


def build_index(limit: int, output_dir: Path, overwrite: bool = False):
    if limit < 1:
        raise ValueError("--limit must be at least 1.")

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT_PATH}"
        )

    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. "
                "Choose another directory or use --overwrite."
            )

    metadata_path = PROJECT_ROOT / "metadata_local.csv"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    dataset = PairedSatelliteDataset(
        str(metadata_path),
        split="train",
        augment=False,
    )

    count = min(limit, len(dataset))
    model = load_model()
    model.eval()

    vectors = []
    index_order = []

    with torch.inference_mode():
        for i in range(count):
            optical, sar = dataset[i]
            optical_embedding, sar_embedding = model(
                optical.unsqueeze(0),
                sar.unsqueeze(0),
            )

            for suffix, embedding in (
                ("_opt", optical_embedding),
                ("_sar", sar_embedding),
            ):
                vector = embedding[0].cpu().numpy().astype(np.float32)

                if vector.shape != (512,):
                    raise ValueError(
                        f"Expected 512-D embedding, got {vector.shape}"
                    )
                if not np.isfinite(vector).all():
                    raise ValueError(
                        f"Non-finite embedding for dataset row {i}"
                    )

                vectors.append(vector)
                patch_id = str(dataset.df.iloc[i]["patch_id"])
                index_order.append(patch_id + suffix)

            if (i + 1) % 1 == 0:
                print(f"Processed {i + 1}/{count} image pairs")

    matrix = np.stack(vectors).astype(np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "vectors.npy", matrix)

    with (output_dir / "index_order.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(index_order, f, indent=2)

    selected_metadata = dataset.df.iloc[:count].copy()
    selected_metadata.to_csv(output_dir / "metadata.csv", index=False)

    manifest = {
        "collection_name": "backend_train_index",
        "split": "train",
        "patch_count": count,
        "vector_count": len(index_order),
        "dimension": 512,
        "backbone": "resnet",
        "checkpoint": str(CHECKPOINT_PATH),
    }
    with (output_dir / "manifest.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(manifest, f, indent=2)

    print("\nIndex build complete.")
    print("Output directory:", output_dir)
    print("Patch pairs:", count)
    print("Vector matrix:", matrix.shape)
    print("Index IDs:", len(index_order))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Build a separate cross-modal embedding index."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=2,
        help="Number of training pairs to process (default: 2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing files in the selected output directory.",
    )
    args = parser.parse_args()

    build_index(args.limit, args.output_dir, args.overwrite)