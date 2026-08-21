#!/usr/bin/env python3
"""
make_splits.py

Splits cleaned corpus into train/val/test splits (90/5/5 ratio by default)
with a fixed random seed. Streams directly to disk to minimize memory usage.

Usage:
    python scripts/make_splits.py --lang hindi
    python scripts/make_splits.py --lang assamese
"""

import argparse
import os
import random
import time
from pathlib import Path

SEED = 42
TRAIN_RATIO, VAL_RATIO = 0.90, 0.05


def make_splits(lang, max_lines=None, train_ratio=0.90, val_ratio=0.05, seed=42):
    project_root = Path(__file__).resolve().parent.parent
    cleaned_path = project_root / lang / "cleaned" / "cleaned.txt"
    out_dir = project_root / lang / "cleaned"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not cleaned_path.exists():
        print(f"[!] Error: Cleaned file not found at {cleaned_path}")
        return

    # Pass 1: count lines
    print(f"[{lang.upper()}] Counting total lines in {cleaned_path}...")
    start_time = time.time()
    total_lines = 0
    with open(cleaned_path, "r", encoding="utf-8", errors="ignore") as f:
        for _ in f:
            total_lines += 1

    if total_lines == 0:
        print(f"[!] Cleaned file {cleaned_path} is empty!")
        return

    if max_lines and max_lines < total_lines:
        n = max_lines
        print(f"[{lang.upper()}] Capping to {n:,} lines out of {total_lines:,}")
    else:
        n = total_lines
        print(f"[{lang.upper()}] Processing all {n:,} cleaned lines")

    indices = list(range(n))
    random.seed(seed)
    random.shuffle(indices)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    # 0=train, 1=val, 2=test
    split_id = bytearray(n)
    for i in range(n_train, n_train + n_val):
        split_id[indices[i]] = 1
    for i in range(n_train + n_val, n):
        split_id[indices[i]] = 2

    train_f = open(out_dir / "train.txt", "w", encoding="utf-8")
    val_f = open(out_dir / "val.txt", "w", encoding="utf-8")
    test_f = open(out_dir / "test.txt", "w", encoding="utf-8")
    targets = [train_f, val_f, test_f]
    names = ["train", "val", "test"]
    split_counts = [0, 0, 0]

    # Pass 2: Stream lines directly to split files
    print(f"[{lang.upper()}] Streaming lines into train/val/test splits...")
    with open(cleaned_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f):
            if line_idx >= n:
                break
            sid = split_id[line_idx]
            targets[sid].write(line)
            split_counts[sid] += 1

    for f in targets:
        f.close()

    elapsed = time.time() - start_time
    print(f"\n[✓] [{lang.upper()}] Splits created in {elapsed:.2f}s:")
    for name, cnt in zip(names, split_counts):
        path = out_dir / f"{name}.txt"
        print(f"    {name:<6}: {cnt:>10,} lines ({100*cnt/n:.1f}%) -> {path}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Split cleaned corpus into train/val/test splits.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"], help="Target language")
    parser.add_argument("--max_lines", type=int, default=None, help="Optional line limit")
    parser.add_argument("--train_ratio", type=float, default=0.90, help="Train split fraction")
    parser.add_argument("--val_ratio", type=float, default=0.05, help="Validation split fraction")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    make_splits(args.lang, args.max_lines, args.train_ratio, args.val_ratio, args.seed)


if __name__ == "__main__":
    main()
