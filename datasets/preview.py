"""
Quick visual QC only — renders a patch pair as viewable PNGs.
Does not modify or touch the actual dataset files; this is purely to let you
eyeball whether a patch looks sane. Run:

    python preview_patch.py dataset/train/optical/cell_00001_p0000.tiff dataset/train/sar/cell_00001_p0000.tiff
"""

import numpy as np
import matplotlib.pyplot as plt
import rasterio


def stretch_to_uint8(arr, low_pct=2, high_pct=98):
    """Percentile stretch a single band to 0-255 for display."""
    valid = arr[np.isfinite(arr)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo, hi = np.percentile(valid, [low_pct, high_pct])
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.uint8)
    clean = np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo)
    out = np.clip((clean - lo) / (hi - lo) * 255, 0, 255)
    return out.astype(np.uint8)


def plot_optical(ax, path):
    with rasterio.open(path) as src:
        arr = src.read()  # bands: R, G, B, NIR (per config.S2_BANDS order)
    rgb = np.stack([stretch_to_uint8(arr[i]) for i in range(3)], axis=-1)  # R, G, B
    ax.imshow(rgb)
    ax.set_title("Optical RGB")
    ax.axis("off")


def plot_sar(ax, path):
    with rasterio.open(path) as src:
        arr = src.read()  # bands: VV, VH (already in dB after the pipeline fix)
    vv = stretch_to_uint8(arr[0])
    ax.imshow(vv, cmap="gray")
    ax.set_title("SAR VV")
    ax.axis("off")

def img_info(path):
    with rasterio.open(path) as src:
        arr = src.read()
    print("shape: ", arr.shape, "dtype: ", arr.dtype)
    print("has NaN: ", np.isnan(arr).any(), " | NaN count:", np.isnan(arr).sum())
    print("min/max (finite only): ", np.nanmin(arr), np.nanmax(arr))
    print("mean: ", arr.mean())

if __name__ == "__main__":
    optical_path="H:/cross_modal_dataset/train/optical/cell_01754_p0000.tiff"
    sar_path = "H:/cross_modal_dataset/train/sar/cell_01754_p0000.tiff"

    img_info(sar_path)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    plot_optical(axes[0], optical_path)
    plot_sar(axes[1], sar_path)

    plt.tight_layout()
    plt.show()