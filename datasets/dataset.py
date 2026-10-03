"""
PyTorch Dataset + DataLoader for paired Sentinel-2 optical / Sentinel-1 SAR
patches. Reads directly from metadata.csv and split into separate train/val/test sets.
"""

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset, DataLoader


# Normalization constants — modality-specific Z-score statistics
S2_REFLECTANCE_SCALE = 10000.0       # Sentinel-2 SR reflectance is roughly 0-10000
S1_DB_MIN, S1_DB_MAX = -50.0, 20.0    # matches the -50 no-data floor from the export pipeline

# Channel Z-score mean & std statistics
S2_MEAN = torch.tensor([0.13, 0.14, 0.15, 0.25]).view(4, 1, 1)
S2_STD  = torch.tensor([0.08, 0.08, 0.09, 0.12]).view(4, 1, 1)
S1_MEAN = torch.tensor([0.45, 0.40]).view(2, 1, 1)
S1_STD  = torch.tensor([0.18, 0.15]).view(2, 1, 1)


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

        optical = torch.from_numpy(optical)  # (4, H, W)
        sar = torch.from_numpy(sar)          # (2, H, W)

        # Apply spatial data augmentations synchronized across modalities
        if self.augment:
            if torch.rand(1).item() < 0.5:
                optical = torch.flip(optical, dims=[-1])
                sar = torch.flip(sar, dims=[-1])
            if torch.rand(1).item() < 0.5:
                optical = torch.flip(optical, dims=[-2])
                sar = torch.flip(sar, dims=[-2])
            # Synchronized 90-degree rotations
            k_rot = torch.randint(0, 4, (1,)).item()
            if k_rot > 0:
                optical = torch.rot90(optical, k_rot, dims=[-2, -1])
                sar = torch.rot90(sar, k_rot, dims=[-2, -1])

        # Z-score normalization for zero-mean unit-variance
        optical = (optical - S2_MEAN) / S2_STD
        sar = (sar - S1_MEAN) / S1_STD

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