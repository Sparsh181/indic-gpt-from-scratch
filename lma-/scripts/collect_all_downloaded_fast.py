#!/usr/bin/env python3
"""
collect_all_downloaded_fast.py

High-speed parallel streamer for large-scale downloaded corpora:
- ai4bharat/IndicCorpV2
- ai4bharat/sangraha (verified and unverified splits)
- HuggingFaceFW/fineweb-2
- HPLT/HPLT2.0_cleaned
- uonlp/CulturaX (if available)

Streams directly into SSD scratch storage: /ssd_scratch/sparsh.bhartia/lma_scratch/data/<lang>/raw/

Usage:
    python scripts/collect_all_downloaded_fast.py --lang assamese --sources all
    python scripts/collect_all_downloaded_fast.py --lang hindi --sources all
"""

import argparse
import os
import sys
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_existing_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def stream_dataset_to_disk(ds, text_field, out_path, max_lines=None, source_name="dataset"):
    already = get_existing_lines(out_path)
    print(f"[{source_name}] Saving to {out_path} (resuming from {already:,} lines)...", flush=True)
    mode = "a" if already else "w"
    n_written = 0
    skipped = 0
    start_time = time.time()

    with open(out_path, mode, encoding="utf-8") as f:
        try:
            for row in ds:
                if skipped < already:
                    skipped += 1
                    continue
                
                text = row.get(text_field, "")
                if isinstance(text, str):
                    text = text.strip().replace("\r", " ")
                    # If multi-line, write line by line
                    lines = [l.strip() for l in text.split("\n") if len(l.strip()) >= 10]
                    for line in lines:
                        f.write(line + "\n")
                        n_written += 1
                        if max_lines and (already + n_written) >= max_lines:
                            break

                if n_written % 25000 == 0 and n_written > 0:
                    f.flush()
                    elapsed = time.time() - start_time
                    rate = n_written / elapsed if elapsed > 0 else 0
                    print(f"  [{source_name}] {already + n_written:,} total lines written ({rate:,.0f} lines/sec)...", flush=True)

                if max_lines and (already + n_written) >= max_lines:
                    break
        except Exception as e:
            print(f"[!] [{source_name}] Stream interrupted: {e}", flush=True)

    print(f"[✓] [{source_name}] Completed. {n_written:,} new lines written ({already + n_written:,} total).", flush=True)


def download_sangraha(lang, max_lines=None):
    code = "hin" if lang == "hindi" else "asm"
    out_path = PROJECT_ROOT / lang / "raw" / f"sangraha_verified_{lang}.txt"
    try:
        print(f"[{lang.upper()}] Loading Sangraha Verified ({code})...")
        ds = load_dataset("ai4bharat/sangraha", "verified", split=code, streaming=True)
        stream_dataset_to_disk(ds, "text", out_path, max_lines, source_name=f"sangraha_verified_{lang}")
    except Exception as e:
        print(f"[!] Error loading Sangraha verified: {e}")


def download_fineweb2(lang, max_lines=None):
    code = "hin_Deva" if lang == "hindi" else "asm_Beng"
    out_path = PROJECT_ROOT / lang / "raw" / f"fineweb2_{lang}.txt"
    try:
        print(f"[{lang.upper()}] Loading FineWeb-2 ({code})...")
        ds = load_dataset("HuggingFaceFW/fineweb-2", name=code, split="train", streaming=True)
        stream_dataset_to_disk(ds, "text", out_path, max_lines, source_name=f"fineweb2_{lang}")
    except Exception as e:
        print(f"[!] Error loading FineWeb-2: {e}")


def download_hplt2(lang, max_lines=None):
    code = "hin_Deva" if lang == "hindi" else "asm_Beng"
    out_path = PROJECT_ROOT / lang / "raw" / f"hplt2_{lang}.txt"
    try:
        print(f"[{lang.upper()}] Loading HPLT 2.0 ({code})...")
        ds = load_dataset("HPLT/HPLT2.0_cleaned", name=code, split="train", streaming=True)
        stream_dataset_to_disk(ds, "text", out_path, max_lines, source_name=f"hplt2_{lang}")
    except Exception as e:
        print(f"[!] Error loading HPLT 2.0: {e}")


def download_indiccorp_v2(lang, max_lines=None):
    code = "hin_Deva" if lang == "hindi" else "asm_Beng"
    out_path = PROJECT_ROOT / lang / "raw" / f"indiccorp_v2_{lang}.txt"
    url_file = "hi.txt" if lang == "hindi" else "as.txt"
    url = f"https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/main/data/{url_file}"
    
    print(f"[{lang.upper()}] Streaming IndicCorpV2 from {url}...")
    import requests
    already = get_existing_lines(out_path)
    mode = "a" if already else "w"
    n_written = 0
    skipped = 0
    start_time = time.time()

    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        with requests.get(url, headers=headers, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(out_path, mode, encoding="utf-8") as f:
                for line in r.iter_lines(decode_unicode=True):
                    if line:
                        if skipped < already:
                            skipped += 1
                            continue
                        line = line.strip()
                        if len(line) >= 10:
                            f.write(line + "\n")
                            n_written += 1
                            if max_lines and (already + n_written) >= max_lines:
                                break
                            if n_written % 50000 == 0:
                                f.flush()
                                elapsed = time.time() - start_time
                                print(f"  [indiccorp_v2_{lang}] {already + n_written:,} lines ({n_written/elapsed:,.0f} lines/sec)...", flush=True)
    except Exception as e:
        print(f"[!] IndicCorpV2 streaming notice: {e}")


def run_all_for_lang(lang, max_lines_per_source=None):
    print(f"\n{'='*70}\n  STARTING CONCURRENT DOWNLOADED CORPUS COLLECTION: {lang.upper()}\n{'='*70}\n")
    tasks = [
        (download_sangraha, lang, max_lines_per_source),
        (download_fineweb2, lang, max_lines_per_source),
        (download_hplt2, lang, max_lines_per_source),
        (download_indiccorp_v2, lang, max_lines_per_source),
    ]
    with ProcessPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(fn, l, ml) for fn, l, ml in tasks]
        for f in futures:
            try:
                f.result()
            except Exception as e:
                print(f"[!] Task error: {e}")


def main():
    parser = argparse.ArgumentParser(description="Fast parallel collection of downloaded corpora.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese", "both"], help="Target language")
    parser.add_argument("--source", default="all", choices=["all", "sangraha", "fineweb2", "hplt2", "indiccorp"])
    parser.add_argument("--max_lines", type=int, default=None, help="Max lines per source")
    args = parser.parse_args()

    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]
    for lang in langs:
        if args.source == "all":
            run_all_for_lang(lang, args.max_lines)
        elif args.source == "sangraha":
            download_sangraha(lang, args.max_lines)
        elif args.source == "fineweb2":
            download_fineweb2(lang, args.max_lines)
        elif args.source == "hplt2":
            download_hplt2(lang, args.max_lines)
        elif args.source == "indiccorp":
            download_indiccorp_v2(lang, args.max_lines)


if __name__ == "__main__":
    main()
