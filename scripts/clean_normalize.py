#!/usr/bin/env python3
"""
clean_normalize.py

High-performance, parallel dataset cleaning and normalization pipeline.
- Unicode NFC normalization
- Text fixing (ftfy)
- Target script character ratio filtering
- Minimum line length filtering
- Deduplication using fast hashing
- Multi-core multiprocessing for massive throughput across all CPU cores

Usage:
    python scripts/clean_normalize.py --lang hindi --workers 20
    python scripts/clean_normalize.py --lang assamese --workers 20
"""

import argparse
import glob
import os
import sys
import time
import unicodedata
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from tqdm import tqdm

try:
    import ftfy
except ImportError:
    ftfy = None

try:
    import xxhash
    def fast_hash(text):
        return xxhash.xxh64(text.encode("utf-8")).intdigest()
except ImportError:
    import hashlib
    def fast_hash(text):
        return hashlib.md5(text.encode("utf-8")).digest()


# Script Unicode Ranges
SCRIPT_RANGES = {
    "hindi": [(0x0900, 0x097F)],       # Devanagari
    "assamese": [(0x0980, 0x09FF)],    # Bengali-Assamese
}

MIN_LINE_CHARS = 5
SCRIPT_RATIO_THRESHOLD = 0.4


def in_target_script(ch, ranges):
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in ranges)


def script_ratio(line, ranges):
    alpha = [c for c in line if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if in_target_script(c, ranges)) / len(alpha)


def clean_line_worker(line, ranges):
    """Clean a single line: fix text, NFC normalize, whitespace collapse, script check."""
    if ftfy is not None:
        line = ftfy.fix_text(line)
    line = unicodedata.normalize("NFC", line)
    line = " ".join(line.split())
    if len(line) < MIN_LINE_CHARS:
        return None
    if script_ratio(line, ranges) < SCRIPT_RATIO_THRESHOLD:
        return None
    return line


def process_chunk(chunk, ranges):
    """Worker function to process a chunk of raw lines in parallel."""
    results = []
    for raw_line in chunk:
        cleaned = clean_line_worker(raw_line, ranges)
        if cleaned is not None:
            h = fast_hash(cleaned)
            results.append((cleaned, h))
        else:
            results.append((None, None))
    return results


MANUAL_MARKERS = [
    "wikipedia_scrape", "as_wikipedia", "news_bulk", "wikisource",
    "wikinews", "wikibooks", "wikiquote", "wikiversity", "kavitakosh",
    "gadyakosh", "archive_org", "aswiki_dump", "deep_news", "massive",
]


def classify(filename):
    lower = filename.lower()
    for marker in MANUAL_MARKERS:
        if marker in lower:
            return "manual"
    return "downloaded"


def stream_chunks(file_paths, chunk_size=50000, max_lines_downloaded=None):
    """Yield chunks of raw lines from a list of files."""
    chunk = []
    for path in file_paths:
        fname = os.path.basename(path)
        is_manual = classify(fname) == "manual"
        line_limit = None if is_manual else max_lines_downloaded
        lines_read = 0
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                chunk.append(line)
                lines_read += 1
                if len(chunk) >= chunk_size:
                    yield chunk
                    chunk = []
                if line_limit is not None and lines_read >= line_limit:
                    break
    if chunk:
        yield chunk


def main():
    parser = argparse.ArgumentParser(description="Parallel cleaning & normalization for monolingual corpora.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"], help="Target language")
    parser.add_argument("--raw_dir", type=str, default=None, help="Directory containing raw .txt files")
    parser.add_argument("--out_dir", type=str, default=None, help="Directory to save cleaned text")
    parser.add_argument("--workers", type=int, default=None, help="Number of parallel worker processes")
    parser.add_argument("--chunk_size", type=int, default=50000, help="Line chunk size per process task")
    parser.add_argument("--max_lines_downloaded", type=int, default=None, help="Max lines per downloaded file to cap at")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    lang = args.lang
    ranges = SCRIPT_RANGES[lang]

    raw_dir = Path(args.raw_dir) if args.raw_dir else (project_root / lang / "raw")
    out_dir = Path(args.out_dir) if args.out_dir else (project_root / lang / "cleaned")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cleaned.txt"

    workers = args.workers or max(1, cpu_count() - 2)

    raw_files = sorted([
        str(f) for f in raw_dir.glob("*.txt")
        if "checkpoint" not in f.name.lower()
        and "failed_batches" not in f.name.lower()
        and not f.name.startswith(".")
    ])

    print(f"\n[{lang.upper()}] Starting Parallel Clean & Normalize")
    print(f"  Raw directory:  {raw_dir}")
    print(f"  Output file:    {out_path}")
    print(f"  Found files:    {len(raw_files)} ({', '.join(Path(f).name for f in raw_files)})")
    print(f"  Parallel cores: {workers}")
    if args.max_lines_downloaded:
        print(f"  Downloaded cap: {args.max_lines_downloaded:,} lines per file")

    if not raw_files:
        print(f"[!] No raw files found in {raw_dir}")
        return

    seen_hashes = set()
    n_total = 0
    n_kept = 0
    n_filtered = 0
    n_dupes = 0
    start_time = time.time()

    worker_fn = partial(process_chunk, ranges=ranges)

    with open(out_path, "w", encoding="utf-8") as out_f:
        with Pool(processes=workers) as pool:
            # Stream chunks through the pool with imap
            chunks = stream_chunks(raw_files, chunk_size=args.chunk_size, max_lines_downloaded=args.max_lines_downloaded)
            for chunk_results in pool.imap(worker_fn, chunks, chunksize=2):
                chunk_lines_to_write = []
                for cleaned, h in chunk_results:
                    n_total += 1
                    if cleaned is None:
                        n_filtered += 1
                    elif h in seen_hashes:
                        n_dupes += 1
                    else:
                        seen_hashes.add(h)
                        chunk_lines_to_write.append(cleaned)
                        n_kept += 1

                if chunk_lines_to_write:
                    out_f.write("\n".join(chunk_lines_to_write) + "\n")

                if n_total % 200000 == 0:
                    elapsed = time.time() - start_time
                    rate = n_total / elapsed if elapsed > 0 else 0
                    print(f"  Processed {n_total:,} lines ({rate:,.0f} lines/sec) | Kept: {n_kept:,} | Dupes: {n_dupes:,} | Filtered: {n_filtered:,}")

    total_time = time.time() - start_time
    print(f"\n[{lang.upper()}] Cleaning Complete in {total_time:.2f}s!")
    print(f"  Total Lines Read: {n_total:,}")
    print(f"  Kept Lines:       {n_kept:,} ({100*n_kept/n_total:.1f}%)" if n_total else "  No lines read")
    print(f"  Duplicates:       {n_dupes:,} ({100*n_dupes/n_total:.1f}%)" if n_total else "")
    print(f"  Filtered (junk):  {n_filtered:,} ({100*n_filtered/n_total:.1f}%)" if n_total else "")
    print(f"  Output saved to:  {out_path}\n")


if __name__ == "__main__":
    main()
