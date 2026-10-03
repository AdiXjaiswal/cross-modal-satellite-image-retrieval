"""
Training Script for Cross-Modal Satellite Image Retrieval.
Trains ViT or DOFA backbones using Symmetric InfoNCE Contrastive Loss.
Evaluates validation Recall@K and MRR metrics and saves checkpoints.
"""

import argparse
import os
import time
import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from datasets.dataset import get_dataloaders
from models.feature_extractor import CrossModalFeatureExtractor, SymmetricInfoNCELoss
from vector_db.faiss_indexer import VectorStore


def evaluate(model, val_loader, device):
    """Compute validation loss and cross-modal retrieval metrics (R@1, R@5, R@10, MRR)."""
    model.eval()
    loss_fn = SymmetricInfoNCELoss().to(device)

    opt_embed_list = []
    sar_embed_list = []
    total_loss = 0.0

    with torch.no_grad():
        for optical, sar in val_loader:
            optical = optical.to(device)
            sar = sar.to(device)

            opt_emb, sar_emb = model(optical, sar)
            loss = loss_fn(opt_emb, sar_emb)
            total_loss += loss.item() * optical.size(0)

            opt_embed_list.append(opt_emb.cpu())
            sar_embed_list.append(sar_emb.cpu())

    avg_loss = total_loss / len(val_loader.dataset)
    all_opt = torch.cat(opt_embed_list, dim=0)
    all_sar = torch.cat(sar_embed_list, dim=0)

    # Retrieval metrics: Optical query -> SAR database
    opt2sar_metrics = VectorStore.evaluate_retrieval(all_opt, all_sar, k_list=(1, 5, 10))

    # Retrieval metrics: SAR query -> Optical database
    sar2opt_metrics = VectorStore.evaluate_retrieval(all_sar, all_opt, k_list=(1, 5, 10))

    return avg_loss, opt2sar_metrics, sar2opt_metrics


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # DataLoader initialization
    train_loader, val_loader, test_loader = get_dataloaders(
        metadata_csv=args.metadata_csv,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    print(f"Data loaded: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val patches.")

    # Model & Loss Function
    model = CrossModalFeatureExtractor(
        backbone_type=args.backbone,
        img_size=256,
        embed_dim=args.embed_dim,
        output_dim=args.output_dim,
        depth=args.depth,
    ).to(device)

    loss_fn = SymmetricInfoNCELoss().to(device)

    optimizer = optim.AdamW(
        list(model.parameters()) + list(loss_fn.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_r1 = -1.0

    print(f"\n--- Starting Training ({args.backbone.upper()} Backbone) for {args.epochs} Epochs ---")

    for epoch in range(1, args.epochs + 1):
        model.train()
        start_time = time.time()
        running_loss = 0.0

        for batch_idx, (optical, sar) in enumerate(train_loader):
            optical = optical.to(device)
            sar = sar.to(device)

            optimizer.zero_grad()
            opt_emb, sar_emb = model(optical, sar)
            loss = loss_fn(opt_emb, sar_emb)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * optical.size(0)

        scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_loss, opt2sar, sar2opt = evaluate(model, val_loader, device)
        elapsed = time.time() - start_time

        avg_r1 = (opt2sar["R@1"] + sar2opt["R@1"]) / 2.0

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Opt->SAR R@1: {opt2sar['R@1']*100:.1f}%, R@5: {opt2sar['R@5']*100:.1f}%, MRR: {opt2sar['MRR']:.3f} | "
            f"SAR->Opt R@1: {sar2opt['R@1']*100:.1f}%"
        )

        if avg_r1 > best_val_r1:
            best_val_r1 = avg_r1
            model.save_checkpoint(args.save_path)

    print(f"\nTraining Complete! Best average validation R@1: {best_val_r1*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Cross-Modal Satellite Image Retrieval Model")
    parser.add_argument("--metadata_csv", type=str, default="H:/cross_modal_dataset/metadata.csv", help="Path to metadata.csv")
    parser.add_argument("--backbone", type=str, default="vit", choices=["vit", "dofa"], help="Model backbone type")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--embed_dim", type=int, default=384, help="Transformer embedding dimension")
    parser.add_argument("--output_dim", type=int, default=512, help="FAISS vector dimension")
    parser.add_argument("--depth", type=int, default=6, help="Transformer encoder depth")
    parser.add_argument("--num_workers", type=int, default=0, help="DataLoader num_workers")
    parser.add_argument("--save_path", type=str, default="models/best_cross_modal_model.pt", help="Checkpoint save path")

    args = parser.parse_args()
    train(args)
