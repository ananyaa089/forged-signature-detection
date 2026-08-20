"""
Trains the Siamese signature verification network and checkpoints the
best model based on validation EER (Equal Error Rate) -- the standard
metric in biometric/signature verification (the operating point where
false-accept-rate == false-reject-rate; lower is better).

Usage:
    python train.py --data_dir ../data --epochs 20 --batch_size 32 \
        --out_dir ../checkpoints

Compute note: this is intentionally CPU-friendly for smoke testing (small
model, small batches). For a real training run on the full pair set, use
a GPU (see notebooks/train_on_colab.ipynb) and bump epochs/batch_size up.
"""
import argparse
import json
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(__file__))
from dataset import SignaturePairDataset
from model import SiameseNet, ContrastiveLoss
from evaluate import compute_eer, distances_and_labels


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for img_a, img_b, label in loader:
        img_a, img_b, label = img_a.to(device), img_b.to(device), label.to(device)
        optimizer.zero_grad()
        emb_a, emb_b = model(img_a, img_b)
        loss = criterion(emb_a, emb_b, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * img_a.size(0)
    return total_loss / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../data", help="dir with pairs_train.csv / pairs_val.csv")
    ap.add_argument("--out_dir", default="../checkpoints")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--margin", type=float, default=1.0)
    ap.add_argument("--embedding_dim", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--limit_train", type=int, default=None,
                     help="Optional cap on number of training pairs (useful for a quick smoke test)")
    ap.add_argument("--limit_val", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = SignaturePairDataset(os.path.join(args.data_dir, "pairs_train.csv"))
    val_ds = SignaturePairDataset(os.path.join(args.data_dir, "pairs_val.csv"))

    if args.limit_train:
        train_ds.df = train_ds.df.sample(
            n=min(args.limit_train, len(train_ds.df)), random_state=42
        ).reset_index(drop=True)
    if args.limit_val:
        val_ds.df = val_ds.df.sample(
            n=min(args.limit_val, len(val_ds.df)), random_state=42
        ).reset_index(drop=True)

    print(f"Train pairs: {len(train_ds)}  Val pairs: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.num_workers)

    model = SiameseNet(embedding_dim=args.embedding_dim).to(device)
    criterion = ContrastiveLoss(margin=args.margin)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_eer = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)

        distances, labels = distances_and_labels(model, val_loader, device)
        val_eer, val_threshold = compute_eer(distances, labels)

        elapsed = time.time() - t0
        print(f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} "
              f"| val_EER={val_eer:.4f} | val_threshold={val_threshold:.4f} | {elapsed:.1f}s")

        history.append({"epoch": epoch, "train_loss": train_loss,
                         "val_eer": val_eer, "val_threshold": val_threshold})

        if val_eer < best_eer:
            best_eer = val_eer
            torch.save({
                "model_state_dict": model.state_dict(),
                "embedding_dim": args.embedding_dim,
                "threshold": val_threshold,
                "val_eer": val_eer,
            }, os.path.join(args.out_dir, "best_model.pt"))
            print(f"  -> new best model saved (val_EER={val_eer:.4f})")

    with open(os.path.join(args.out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nDone. Best val EER: {best_eer:.4f}. Checkpoint: {args.out_dir}/best_model.pt")


if __name__ == "__main__":
    main()
