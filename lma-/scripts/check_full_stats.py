#!/usr/bin/env python3
"""
check_full_stats.py

Scans every raw file for both languages, calculates/estimates total word count,
classifies each file as manual or downloaded, and prints a comprehensive summary
with manual % and progress toward the target.

Usage:
    python scripts/check_full_stats.py
    python scripts/check_full_stats.py --exact   # Exact word count (scans full files)
"""

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

MANUAL_MARKERS = [
    "wikipedia_scrape", "as_wikipedia", "news_bulk", "wikisource",
    "wikinews", "wikibooks", "wikiquote", "wikiversity", "kavitakosh",
    "gadyakosh", "archive_org", "aswiki_dump", "deep_news", "massive",
]

SAMPLE_LINES = 100000


def classify(filename):
    lower = filename.lower()
    for marker in MANUAL_MARKERS:
        if marker in lower:
            return "manual"
    return "downloaded"


def count_file_stats(args_tuple):
    """Worker function to count lines and words in a file."""
    path, exact = args_tuple
    file_size = os.path.getsize(path)
    if file_size == 0:
        return os.path.basename(path), classify(os.path.basename(path)), 0, 0

    if exact:
        total_lines = 0
        exact_words = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                total_lines += 1
                exact_words += len(line.split())
        return os.path.basename(path), classify(os.path.basename(path)), total_lines, exact_words
    else:
        sample_words = 0
        sample_bytes = 0
        sample_count = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                sample_count += 1
                sample_words += len(line.split())
                sample_bytes += len(line.encode("utf-8"))
                if sample_count >= SAMPLE_LINES:
                    break
        if sample_bytes == 0 or sample_count == 0:
            return os.path.basename(path), classify(os.path.basename(path)), 0, 0
        bytes_per_word = sample_bytes / sample_words if sample_words > 0 else 1
        estimated_total_words = int(file_size / bytes_per_word)
        avg_bytes_per_line = sample_bytes / sample_count
        estimated_total_lines = int(file_size / avg_bytes_per_line)
        return os.path.basename(path), classify(os.path.basename(path)), estimated_total_lines, estimated_total_words


def scan_language(lang, exact=False, executor=None):
    project_root = Path(__file__).resolve().parent.parent
    raw_dir = project_root / lang / "raw"
    files = sorted([
        str(f) for f in raw_dir.glob("*.txt")
        if "checkpoint" not in f.name.lower()
        and "failed_batches" not in f.name.lower()
        and not f.name.startswith(".")
    ])

    print(f"\n{'='*75}")
    print(f"  {lang.upper()} CORPUS STATISTICS ({'EXACT' if exact else 'ESTIMATED'})")
    print(f"{'='*75}")

    manual_total, downloaded_total = 0, 0
    rows = []

    task_args = [(f, exact) for f in files]
    if executor:
        results = list(executor.map(count_file_stats, task_args))
    else:
        results = [count_file_stats(arg) for arg in task_args]

    for fname, kind, lines, words in results:
        rows.append((fname, kind, lines, words))
        if kind == "manual":
            manual_total += words
        else:
            downloaded_total += words

    print(f"{'File':<40} {'Kind':<12} {'Lines':>10} {'Words':>16}")
    print("-" * 82)
    for fname, kind, lines, words in rows:
        print(f"{fname:<40} {kind:<12} {lines:>10,} {words:>16,}")

    grand_total = manual_total + downloaded_total
    pct_manual = 100 * manual_total / grand_total if grand_total else 0

    print("-" * 82)
    print(f"{'MANUAL TOTAL':<52} {manual_total:>16,}")
    print(f"{'DOWNLOADED TOTAL':<52} {downloaded_total:>16,}")
    print(f"{'GRAND TOTAL':<52} {grand_total:>16,}")
    print(f"{'MANUAL %':<52} {pct_manual:>15.1f}%")
    print(f"{'TARGET':<52} {'500,000,000':>16}")
    print(f"{'PROGRESS TO 500M':<52} {100*grand_total/500_000_000:>15.1f}%")

    return manual_total, downloaded_total


def main():
    parser = argparse.ArgumentParser(description="Check full dataset statistics for both languages in parallel.")
    parser.add_argument("--exact", action="store_true", help="Perform exact word counting instead of sampling")
    args = parser.parse_args()

    with ProcessPoolExecutor() as executor:
        hi_manual, hi_downloaded = scan_language("hindi", exact=args.exact, executor=executor)
        as_manual, as_downloaded = scan_language("assamese", exact=args.exact, executor=executor)

    print(f"\n{'='*75}")
    print("  OVERALL SUMMARY")
    print(f"{'='*75}")
    print(f"Hindi:    Manual = {hi_manual:>12,} | Downloaded = {hi_downloaded:>12,} | Total = {hi_manual+hi_downloaded:>12,} | Manual% = {100*hi_manual/(hi_manual+hi_downloaded) if (hi_manual+hi_downloaded) else 0:.1f}%")
    print(f"Assamese: Manual = {as_manual:>12,} | Downloaded = {as_downloaded:>12,} | Total = {as_manual+as_downloaded:>12,} | Manual% = {100*as_manual/(as_manual+as_downloaded) if (as_manual+as_downloaded) else 0:.1f}%")
    print("=" * 75 + "\n")


if __name__ == "__main__":
    main()
