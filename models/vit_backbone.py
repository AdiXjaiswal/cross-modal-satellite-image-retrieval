"""
Multi-Modal Vision Transformer (ViT) Backbone.
Supports separate input stems for Optical (e.g. 4 bands: R, G, B, NIR)
and SAR (e.g. 2 bands: VV, VH) while using a shared or modular ViT transformer encoder.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    """Split image into patches and project to embedding dimension."""
    def __init__(self, img_size=256, patch_size=16, in_chans=4, embed_dim=384):
        super().__init__()
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.grid_size = (self.img_size[0] // self.patch_size[0], self.img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, H_p, W_p)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class MultiModalViT(nn.Module):
    """
    Vision Transformer Backbone tailored for Cross-Modal Satellite Imagery.
    Features dedicated Patch Embedding projections for Optical (S2) and SAR (S1)
    and a shared Transformer Encoder backbone for modality-invariant representation.
    """
    def __init__(
        self,
        img_size=256,
        patch_size=16,
        optical_chans=4,
        sar_chans=2,
        embed_dim=384,
        depth=6,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim

        # Dedicated patch projections for different channel counts
        self.optical_patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, in_chans=optical_chans, embed_dim=embed_dim
        )
        self.sar_patch_embed = PatchEmbedding(
            img_size=img_size, patch_size=patch_size, in_chans=sar_chans, embed_dim=embed_dim
        )

        num_patches = self.optical_patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=dropout)

        # Transformer Encoder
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
        self.apply(self._init_module_weights)

    def _init_module_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward_features(self, x, modality="optical"):
        """Extract patch tokens + CLS token using the specified modality stem."""
        if modality == "optical":
            x = self.optical_patch_embed(x)
        elif modality == "sar":
            x = self.sar_patch_embed(x)
        else:
            raise ValueError(f"Unknown modality: '{modality}'. Expected 'optical' or 'sar'.")

        B = x.shape[0]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        x = self.transformer(x)
        x = self.norm(x)
        return x

    def forward(self, x, modality="optical"):
        """Returns the pooled [CLS] feature representation."""
        features = self.forward_features(x, modality=modality)
        return features[:, 0]  # CLS token representation
