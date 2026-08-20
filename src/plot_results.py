"""
Generates plots for the README / portfolio writeup:
  1. ROC curve with the EER point marked
  2. Histogram of genuine vs impostor pair distances

Usage:
    python plot_results.py --checkpoint ../checkpoints/best_model.pt --csv ../data/pairs_test.csv --out_dir ../reports
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.append(os.path.dirname(__file__))
from dataset import SignaturePairDataset
from model import SiameseNet
from evaluate import distances_and_labels, compute_eer, compute_roc_auc
from torch.utils.data import DataLoader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    ap.add_argument("--csv", default="../data/pairs_test.csv")
    ap.add_argument("--out_dir", default="../reports")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.checkpoint, map_location=device)
    model = SiameseNet(embedding_dim=ckpt["embedding_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    ds = SignaturePairDataset(args.csv)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    distances, labels = distances_and_labels(model, loader, device)

    eer, eer_thresh = compute_eer(distances, labels)
    roc_auc, fpr, tpr = compute_roc_auc(distances, labels)

    # ROC curve
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    plt.xlabel("False Positive Rate (forgery accepted as genuine)")
    plt.ylabel("True Positive Rate (genuine correctly accepted)")
    plt.title(f"ROC Curve (EER={eer:.3f})")
    plt.legend()
    plt.tight_layout()
    roc_path = os.path.join(args.out_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()

    # Distance distribution
    plt.figure(figsize=(6, 4))
    plt.hist(distances[labels == 1], bins=30, alpha=0.6, label="Genuine pairs")
    plt.hist(distances[labels == 0], bins=30, alpha=0.6, label="Impostor pairs")
    plt.axvline(eer_thresh, color="black", linestyle="--", label=f"EER threshold ({eer_thresh:.2f})")
    plt.xlabel("Embedding distance")
    plt.ylabel("Count")
    plt.title("Genuine vs Impostor Distance Distribution")
    plt.legend()
    plt.tight_layout()
    dist_path = os.path.join(args.out_dir, "distance_distribution.png")
    plt.savefig(dist_path, dpi=150)
    plt.close()

    print(f"Saved: {roc_path}")
    print(f"Saved: {dist_path}")
    print(f"EER={eer:.4f}  ROC-AUC={roc_auc:.4f}")


if __name__ == "__main__":
    main()
