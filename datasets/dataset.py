"""
PyTorch Dataset + DataLoader for paired Sentinel-2 optical / Sentinel-1 SAR
patches. Reads directly from metadata.csv and split into separate train/val/test sets.
"""

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader


# Normalization constants — modality-specific, not a generic dtype scale
S2_REFLECTANCE_SCALE = 10000.0       # Sentinel-2 SR reflectance is roughly 0-10000
S1_DB_MIN, S1_DB_MAX = -50.0, 20.0    # matches the -50 no-data floor from the export pipeline


class PairedSatelliteDataset(Dataset):
    def __init__(self, metadata_csv, split, augment=False):
        df = pd.read_csv(metadata_csv)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    @staticmethod
    def _load(path):
        with rasterio.open(path) as src:
            return src.read()  # (bands, H, W)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        optical = self._load(row["optical_path"]).astype(np.float32) / S2_REFLECTANCE_SCALE

        sar = self._load(row["sar_path"]).astype(np.float32)
        sar = (sar - S1_DB_MIN) / (S1_DB_MAX - S1_DB_MIN)
        sar = np.clip(sar, 0.0, 1.0)

        optical = torch.from_numpy(optical)  # (C, H, W) float32
        sar = torch.from_numpy(sar)

        if self.augment:
            # One shared random decision applied to BOTH tensors — flipping
            # them independently would break optical/SAR spatial alignment.
            if torch.rand(1).item() < 0.5:
                optical = torch.flip(optical, dims=[-1])
                sar = torch.flip(sar, dims=[-1])
            if torch.rand(1).item() < 0.5:
                optical = torch.flip(optical, dims=[-2])
                sar = torch.flip(sar, dims=[-2])

        return optical, sar


def get_dataloaders(metadata_csv, batch_size=16, num_workers=4):
    train_ds = PairedSatelliteDataset(metadata_csv, split="train", augment=True)
    val_ds = PairedSatelliteDataset(metadata_csv, split="val", augment=False)
    test_ds = PairedSatelliteDataset(metadata_csv, split="test", augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_dataloaders("H:/cross_modal_dataset/metadata.csv", batch_size=8)
    optical_batch, sar_batch = next(iter(train_loader))
    print("optical:", optical_batch.shape, optical_batch.dtype,
          optical_batch.min().item(), optical_batch.max().item())
    print("sar:", sar_batch.shape, sar_batch.dtype,
          sar_batch.min().item(), sar_batch.max().item())