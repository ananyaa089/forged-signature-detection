"""
Builds a writer-independent train/val/test split of the CEDAR signature
dataset and generates image pairs (genuine-genuine / genuine-forgery) for
Siamese network training.

WHY WRITER-INDEPENDENT SPLIT MATTERS
-------------------------------------
A signature verification model should generalize to signers it has never
seen before -- that's the real-world use case. If you split randomly at
the *pair* or *image* level, signatures from the same writer end up in
both train and test, and the model can partly just memorize per-writer
ink statistics instead of learning what forgery looks like. That inflates
accuracy numbers and doesn't reflect real performance.

Here we split at the *writer* level first (e.g. 35 writers train / 10 val
/ 10 test), and every pair is built only from images within its split.
No writer appears in more than one split.

USAGE
-----
    python prepare_pairs.py --data_dir /path/to/signatures --out_dir ./data \
        --max_pos_per_writer 100 --max_neg_per_writer 100
"""
import argparse
import os
import random
import re
from collections import defaultdict
from itertools import combinations

import pandas as pd


def index_writers(data_dir):
    """Scan full_org/full_forg and group image paths by writer id."""
    org_dir = os.path.join(data_dir, "full_org")
    forg_dir = os.path.join(data_dir, "full_forg")

    genuine = defaultdict(list)
    forged = defaultdict(list)

    org_re = re.compile(r"original_(\d+)_(\d+)\.png$")
    forg_re = re.compile(r"forgeries_(\d+)_(\d+)\.png$")

    for fname in os.listdir(org_dir):
        m = org_re.match(fname)
        if m:
            writer = m.group(1)
            genuine[writer].append(os.path.join(org_dir, fname))

    for fname in os.listdir(forg_dir):
        m = forg_re.match(fname)
        if m:
            writer = m.group(1)
            forged[writer].append(os.path.join(forg_dir, fname))

    writers = sorted(set(genuine.keys()) & set(forged.keys()), key=int)
    return writers, genuine, forged


def split_writers(writers, val_frac=0.18, test_frac=0.18, seed=42):
    rng = random.Random(seed)
    writers = list(writers)
    rng.shuffle(writers)

    n = len(writers)
    n_test = max(1, int(round(n * test_frac)))
    n_val = max(1, int(round(n * val_frac)))

    test_writers = writers[:n_test]
    val_writers = writers[n_test:n_test + n_val]
    train_writers = writers[n_test + n_val:]

    assert not (set(train_writers) & set(val_writers) & set(test_writers))
    return train_writers, val_writers, test_writers


def build_pairs_for_writer(writer, genuine_imgs, forged_imgs, max_pos, max_neg, seed):
    """label=1 -> genuine/genuine pair (same person, both real)
       label=0 -> genuine/forged pair (impostor pair)"""
    rng = random.Random(seed + int(writer))
    rows = []

    pos_candidates = list(combinations(genuine_imgs, 2))
    rng.shuffle(pos_candidates)
    pos_candidates = pos_candidates[:max_pos]
    for a, b in pos_candidates:
        rows.append({"img_a": a, "img_b": b, "label": 1, "writer": writer})

    neg_candidates = [(g, f) for g in genuine_imgs for f in forged_imgs]
    rng.shuffle(neg_candidates)
    neg_candidates = neg_candidates[:max_neg]
    for g, f in neg_candidates:
        rows.append({"img_a": g, "img_b": f, "label": 0, "writer": writer})

    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True,
                     help="Path to the CEDAR 'signatures' folder (contains full_org/full_forg)")
    ap.add_argument("--out_dir", default="./data")
    ap.add_argument("--max_pos_per_writer", type=int, default=100,
                     help="Cap genuine-genuine pairs per writer (276 possible from C(24,2))")
    ap.add_argument("--max_neg_per_writer", type=int, default=100,
                     help="Cap genuine-forgery pairs per writer (576 possible)")
    ap.add_argument("--val_frac", type=float, default=0.18)
    ap.add_argument("--test_frac", type=float, default=0.18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    writers, genuine, forged = index_writers(args.data_dir)
    print(f"Found {len(writers)} writers with both genuine and forged samples.")

    train_w, val_w, test_w = split_writers(
        writers, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
    )
    print(f"Writer split -> train: {len(train_w)}, val: {len(val_w)}, test: {len(test_w)}")
    print("Test writers (held out entirely from training):", test_w)

    splits = {"train": train_w, "val": val_w, "test": test_w}
    for split_name, split_writers_list in splits.items():
        rows = []
        for w in split_writers_list:
            rows.extend(build_pairs_for_writer(
                w, genuine[w], forged[w],
                args.max_pos_per_writer, args.max_neg_per_writer, args.seed
            ))
        df = pd.DataFrame(rows)
        out_path = os.path.join(args.out_dir, f"pairs_{split_name}.csv")
        df.to_csv(out_path, index=False)
        print(f"{split_name}: {len(df)} pairs "
              f"({(df.label == 1).sum()} genuine / {(df.label == 0).sum()} forged) -> {out_path}")

    # Save writer split itself for reproducibility / auditing
    with open(os.path.join(args.out_dir, "writer_split.txt"), "w") as f:
        f.write("train: " + ",".join(train_w) + "\n")
        f.write("val: " + ",".join(val_w) + "\n")
        f.write("test: " + ",".join(test_w) + "\n")


if __name__ == "__main__":
    main()
