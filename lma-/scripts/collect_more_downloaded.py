"""
collect_more_downloaded.py

Streams additional public downloaded corpora for both languages:
  - Sangraha Verified split (AI4Bharat) -- Hindi and Assamese
  - FineWeb2 (HuggingFace) -- Assamese config
  - HPLT2.0 -- Assamese, filtered

Usage:
    python collect_more_downloaded.py --lang hindi --source sangraha_verified
    python collect_more_downloaded.py --lang assamese --source sangraha_verified
    python collect_more_downloaded.py --lang assamese --source fineweb2
    python collect_more_downloaded.py --lang assamese --source hplt2
"""
import argparse
import os
from datasets import load_dataset

LANG_DIRS = {"hindi": "hindi", "assamese": "assamese"}
LANG_CODES = {"hindi": "hin_Deva", "assamese": "asm_Beng"}
SANGRAHA_CODES = {"hindi": "hin", "assamese": "asm"}


def existing_line_count(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def stream_to_file(ds, text_field, out_path, max_docs=None):
    already = existing_line_count(out_path)
    print(f"Resuming '{out_path}': {already:,} lines already written.", flush=True)
    print("Attempting to fetch first row (this may take a while to resolve shards)...", flush=True)
    mode = "a" if already else "w"
    n, skipped = 0, 0
    with open(out_path, mode, encoding="utf-8") as f:
        for row in ds:
            if n == 0 and skipped == 0:
                print(f"First row received: keys={list(row.keys())}", flush=True)
            if skipped < already:
                skipped += 1
                continue
            text = row[text_field].strip().replace("\n", " ")
            if text:
                f.write(text + "\n")
                n += 1
            if n % 20000 == 0 and n > 0:
                f.flush()
                print(f"  ...wrote {already + n:,} total lines so far")
            if max_docs and n >= max_docs:
                break
    print(f"Done. Wrote {n:,} new lines ({already + n:,} total) to {out_path}")


def collect_sangraha_verified(lang, max_docs=None):
    out_dir = os.path.join("..", LANG_DIRS[lang], "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"sangraha_verified_{lang}.txt")
    ds = load_dataset("ai4bharat/sangraha", "verified",
                       split=SANGRAHA_CODES[lang], streaming=True)
    stream_to_file(ds, "text", out_path, max_docs)


def collect_fineweb2(lang, max_docs=None):
    out_dir = os.path.join("..", LANG_DIRS[lang], "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"fineweb2_{lang}.txt")
    # FineWeb2 uses FLORES-style language codes, e.g. "asm_Beng"
    ds = load_dataset("HuggingFaceFW/fineweb-2", name=LANG_CODES[lang],
                       split="train", streaming=True)
    stream_to_file(ds, "text", out_path, max_docs)


def collect_hplt2(lang, max_docs=None):
    out_dir = os.path.join("..", LANG_DIRS[lang], "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"hplt2_{lang}.txt")
    ds = load_dataset("HPLT/HPLT2.0_cleaned", name=LANG_CODES[lang],
                       split="train", streaming=True)
    stream_to_file(ds, "text", out_path, max_docs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"])
    parser.add_argument("--source", required=True,
                         choices=["sangraha_verified", "fineweb2", "hplt2"])
    parser.add_argument("--max_docs", type=int, default=None)
    args = parser.parse_args()

    if args.source == "sangraha_verified":
        collect_sangraha_verified(args.lang, args.max_docs)
    elif args.source == "fineweb2":
        collect_fineweb2(args.lang, args.max_docs)
    elif args.source == "hplt2":
        collect_hplt2(args.lang, args.max_docs)
