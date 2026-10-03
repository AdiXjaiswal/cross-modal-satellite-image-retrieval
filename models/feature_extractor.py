"""
Cross-Modal Feature Extractor and Contrastive Alignment Model.
Maps Sentinel-2 Optical and Sentinel-1 SAR images into a unified L2-normalized embedding space.
"""

import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from .vit_backbone import MultiModalViT
from .dofa import DOFABackbone
from .resnet_backbone import DualResNetBackbone


class ProjectionHead(nn.Module):
    """2-layer MLP projection head with LayerNorm to project transformer/CNN representations."""
    def __init__(self, in_dim=384, hidden_dim=512, out_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class SymmetricInfoNCELoss(nn.Module):
    """
    Symmetric Contrastive Loss (InfoNCE / CLIP loss).
    Optimizes both Optical-to-SAR and SAR-to-Optical similarity alignment
    using a learnable logit scale parameter (OpenAI CLIP formulation).
    """
    def __init__(self, init_temperature=0.07):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temperature)))

    def forward(self, opt_embeddings, sar_embeddings):
        """
        opt_embeddings: (B, D) L2-normalized
        sar_embeddings: (B, D) L2-normalized
        """
        B = opt_embeddings.shape[0]
        # Clamp logit scale between 1.0 (temp=1.0) and 100.0 (temp=0.01) to prevent gradient explosion
        scale = torch.exp(self.logit_scale).clamp(min=1.0, max=100.0)

        # Similarity matrix: (B, B) where sim[i, j] = cos_sim(opt[i], sar[j]) * scale
        logits = torch.matmul(opt_embeddings, sar_embeddings.T) * scale
        labels = torch.arange(B, device=opt_embeddings.device)

        loss_opt_to_sar = F.cross_entropy(logits, labels)
        loss_sar_to_opt = F.cross_entropy(logits.T, labels)

        return (loss_opt_to_sar + loss_sar_to_opt) / 2.0


class CrossModalFeatureExtractor(nn.Module):
    """
    Unified Cross-Modal Feature Extractor for Satellite Image Retrieval.
    
    Supports 'resnet', 'dofa', or 'vit' backbones.
    Extracts L2-normalized embeddings of dimension `output_dim` (e.g. 512)
    suitable for direct indexing in vector databases like FAISS.
    """
    def __init__(
        self,
        backbone_type="resnet",
        img_size=256,
        patch_size=16,
        optical_chans=4,
        sar_chans=2,
        embed_dim=384,
        output_dim=512,
        depth=6,
        num_heads=6,
        dropout=0.1,
    ):
        super().__init__()
        self.backbone_type = backbone_type.lower()
        self.output_dim = output_dim

        if self.backbone_type == "resnet":
            self.backbone = DualResNetBackbone(
                optical_chans=optical_chans,
                sar_chans=sar_chans,
                embed_dim=embed_dim,
            )
        elif self.backbone_type == "vit":
            self.backbone = MultiModalViT(
                img_size=img_size,
                patch_size=patch_size,
                optical_chans=optical_chans,
                sar_chans=sar_chans,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                dropout=dropout,
            )
        elif self.backbone_type == "dofa":
            self.backbone = DOFABackbone(
                img_size=img_size,
                patch_size=patch_size,
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unsupported backbone_type: '{backbone_type}'. Choose 'resnet', 'dofa', or 'vit'.")

        # Modality projection heads mapping backbone features -> normalized output space
        self.optical_proj = ProjectionHead(in_dim=embed_dim, hidden_dim=output_dim, out_dim=output_dim)
        self.sar_proj = ProjectionHead(in_dim=embed_dim, hidden_dim=output_dim, out_dim=output_dim)

    def extract_features(self, x, modality="optical"):
        """
        Extract L2-normalized feature embedding for a single batch of images.
        x: Tensor of shape (B, C, H, W)
        modality: "optical" or "sar"
        Returns: (B, output_dim) normalized embedding tensor
        """
        cls_feat = self.backbone(x, modality=modality)

        if modality == "optical":
            proj_feat = self.optical_proj(cls_feat)
        elif modality == "sar":
            proj_feat = self.sar_proj(cls_feat)
        else:
            raise ValueError(f"Unknown modality: '{modality}'. Expected 'optical' or 'sar'.")

        # L2 normalize so cosine similarity equals dot product (ideal for FAISS IndexFlatIP)
        norm_embedding = F.normalize(proj_feat, p=2, dim=-1)
        return norm_embedding

    def forward(self, optical_x, sar_x):
        """
        Pairwise forward pass during contrastive training.
        Returns L2-normalized (opt_embeddings, sar_embeddings).
        """
        opt_emb = self.extract_features(optical_x, modality="optical")
        sar_emb = self.extract_features(sar_x, modality="sar")
        return opt_emb, sar_emb

    def save_checkpoint(self, filepath):
        """Save model checkpoint for transferring between training (e.g. Kaggle) and deployment."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        torch.save({
            "model_state_dict": self.state_dict(),
            "backbone_type": self.backbone_type,
            "output_dim": self.output_dim,
        }, filepath)
        print(f"Checkpoint saved to {filepath}")

    def load_checkpoint(self, filepath, map_location="cpu"):
        """Load trained model checkpoint."""
        checkpoint = torch.load(filepath, map_location=map_location)
        self.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded model checkpoint from {filepath}")
