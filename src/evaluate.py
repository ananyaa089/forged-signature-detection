"""
Evaluation utilities for the Siamese signature verification model.

Equal Error Rate (EER) is the standard metric for verification/biometric
systems: it's the point on the ROC curve where the false-accept rate
(forgeries wrongly accepted as genuine) equals the false-reject rate
(genuine signatures wrongly rejected). Lower EER = better. It's more
informative than plain accuracy here because it doesn't depend on
picking a threshold first -- the threshold falls out of the EER
computation itself, and that's the threshold you actually deploy with.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_curve, auc

sys.path.append(os.path.dirname(__file__))


@torch.no_grad()
def distances_and_labels(model, loader, device):
    model.eval()
    all_dist = []
    all_labels = []
    for img_a, img_b, label in loader:
        img_a, img_b = img_a.to(device), img_b.to(device)
        emb_a, emb_b = model(img_a, img_b)
        dist = torch.nn.functional.pairwise_distance(emb_a, emb_b)
        all_dist.append(dist.cpu().numpy())
        all_labels.append(label.numpy())
    return np.concatenate(all_dist), np.concatenate(all_labels)


def compute_eer(distances, labels):
    """
    labels: 1 = genuine pair (small distance expected), 0 = impostor pair.
    We treat "genuine" as the positive class and use -distance as the
    score (so higher score = more likely genuine), which is what
    roc_curve expects.
    """
    scores = -distances
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr

    idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[idx] + fnr[idx]) / 2.0
    eer_score_threshold = thresholds[idx]
    eer_distance_threshold = -eer_score_threshold  # convert back to distance space
    return float(eer), float(eer_distance_threshold)


def compute_roc_auc(distances, labels):
    scores = -distances
    fpr, tpr, _ = roc_curve(labels, scores)
    return float(auc(fpr, tpr)), fpr, tpr


def evaluate_checkpoint(checkpoint_path, csv_path, batch_size=32, device=None):
    from dataset import SignaturePairDataset
    from model import SiameseNet
    from torch.utils.data import DataLoader

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = SiameseNet(embedding_dim=ckpt["embedding_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    ds = SignaturePairDataset(csv_path)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    distances, labels = distances_and_labels(model, loader, device)
    eer, eer_threshold = compute_eer(distances, labels)
    roc_auc, fpr, tpr = compute_roc_auc(distances, labels)

    threshold = ckpt.get("threshold", eer_threshold)
    preds = (distances < threshold).astype(int)  # predict "genuine" if distance below threshold
    accuracy = float((preds == labels).mean())

    return {
        "n_pairs": len(labels),
        "eer": eer,
        "eer_threshold": eer_threshold,
        "deployed_threshold": float(threshold),
        "roc_auc": roc_auc,
        "accuracy_at_deployed_threshold": accuracy,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="../checkpoints/best_model.pt")
    ap.add_argument("--csv", default="../data/pairs_test.csv")
    ap.add_argument("--batch_size", type=int, default=32)
    args = ap.parse_args()

    results = evaluate_checkpoint(args.checkpoint, args.csv, args.batch_size)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
