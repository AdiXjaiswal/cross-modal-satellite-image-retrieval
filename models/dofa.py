"""
DOFA (Dynamic One-For-All) Backbone for Multi-Modal Earth Observation.
Reference: "DOFA: Dynamic One-For-All Network for Building Foundation Models in Remote Sensing" (Zhu et al., 2024)

DOFA uses a Dynamic Waveband Embedder to generate patch projection weights dynamically
from continuous physical wavelengths (nanometers for optical, microwave band for SAR).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Standard wavelength center values in nanometers
DEFAULT_WAVELENGTHS = {
    # Sentinel-2 4-Band Optical (in nm)
    "optical_4b": [490.0, 560.0, 665.0, 842.0],  # B2 (Blue), B3 (Green), B4 (Red), B8 (NIR)
    
    # Sentinel-1 2-Band SAR (C-band ~5.5cm = 55,000,000 nm)
    "sar_2b": [55000000.0, 55000000.0],  # VV, VH backscatter
}


class DynamicWavelengthEmbedder(nn.Module):
    """
    Hypernetwork that projects scalar physical wavelengths into 
    patch embedding convolutional weights (embed_dim, 1, patch_size, patch_size).
    """
    def __init__(self, patch_size=16, embed_dim=384, fourier_dim=64):
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.fourier_dim = fourier_dim

        # Logarithmic frequency scales for multi-octave wavelength encoding
        # (spans nanometers ~400nm up to microwave ~5.5cm = 5.5e7 nm)
        B_freqs = torch.pow(10.0, torch.linspace(1, 8, fourier_dim // 2))
        self.register_buffer("B_freqs", B_freqs)

        weight_dim = embed_dim * patch_size * patch_size
        self.mlp = nn.Sequential(
            nn.Linear(fourier_dim, 256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.GELU(),
            nn.Linear(512, weight_dim),
        )

    def _get_fourier_features(self, wavelengths):
        # wavelengths: Tensor of shape (C,)
        # Output: (C, fourier_dim)
        log_wl = torch.log10(wavelengths.clamp(min=100.0)).unsqueeze(-1)  # (C, 1)
        freq_proj = log_wl * self.B_freqs.unsqueeze(0) * (2 * math.pi)     # (C, fourier_dim//2)
        fourier = torch.cat([torch.sin(freq_proj), torch.cos(freq_proj)], dim=-1)  # (C, fourier_dim)
        return fourier

    def forward(self, x, wavelengths):
        """
        x: (B, C, H, W)
        wavelengths: List or 1D Tensor of shape (C,) representing wavelengths in nm
        Returns: patch embeddings (B, num_patches, embed_dim)
        """
        B, C, H, W = x.shape
        if not isinstance(wavelengths, torch.Tensor):
            wavelengths = torch.tensor(wavelengths, dtype=torch.float32, device=x.device)
        else:
            wavelengths = wavelengths.to(x.device, dtype=torch.float32)

        # Generate weights per channel
        fourier_feats = self._get_fourier_features(wavelengths)  # (C, fourier_dim)
        weights = self.mlp(fourier_feats)                        # (C, embed_dim * P * P)
        weights = weights.view(C, self.embed_dim, 1, self.patch_size, self.patch_size)  # (C, E, 1, P, P)

        patch_tokens = 0
        P = self.patch_size
        for c in range(C):
            w_c = weights[c]   # (E, 1, P, P) -> (out_channels=E, in_channels=1, P, P)
            x_c = x[:, c:c+1]  # (B, 1, H, W)
            out_c = F.conv2d(x_c, w_c, stride=P)  # (B, E, H_p, W_p)
            patch_tokens = patch_tokens + out_c

        patch_tokens = patch_tokens.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return patch_tokens


class DOFABackbone(nn.Module):
    """
    DOFA (Dynamic One-For-All) Vision Transformer Backbone.
    Dynamically projects Optical & SAR data using physical band wavelengths.
    """
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
    ):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.dynamic_embed = DynamicWavelengthEmbedder(
            patch_size=patch_size, embed_dim=embed_dim
        )

        num_patches = (img_size // patch_size) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward_features(self, x, wavelengths=None, modality="optical"):
        if wavelengths is None:
            if modality == "optical":
                wavelengths = DEFAULT_WAVELENGTHS["optical_4b"]
            elif modality == "sar":
                wavelengths = DEFAULT_WAVELENGTHS["sar_2b"]

        x = self.dynamic_embed(x, wavelengths)  # (B, num_patches, embed_dim)

        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.transformer(x)
        x = self.norm(x)
        return x

    def forward(self, x, wavelengths=None, modality="optical"):
        features = self.forward_features(x, wavelengths=wavelengths, modality=modality)
        return features[:, 0]  # CLS token representation
