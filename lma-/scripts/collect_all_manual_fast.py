#!/usr/bin/env python3
"""
collect_all_manual_fast.py

High-throughput, parallel manual corpus collection orchestrator.
Simultaneously runs:
1. Large-scale Internet Archive (Archive.org) OCR Book Scraper (multithreaded)
2. MediaWiki Scraper (Wikisource, Wikibooks, Wikinews, Wikiquote, Wikipedia)
3. Deep News Portals Scraper (Assamese and Hindi news sites)

Usage:
    python scripts/collect_all_manual_fast.py --lang assamese --max_books 5000
    python scripts/collect_all_manual_fast.py --lang hindi --max_books 5000
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from pathlib import Path
from threading import Lock
from urllib.parse import urljoin, urlparse
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36 (LMA-Research; student@univ.edu)"
}

SEARCH_API = "https://archive.org/advancedsearch.php"
METADATA_API = "https://archive.org/metadata/{identifier}"

ARCHIVE_QUERIES = {
    "assamese": [
        'language:"Assamese" AND mediatype:texts',
        'language:"asm" AND mediatype:texts',
        'language:"as" AND mediatype:texts',
        'subject:"Assamese" AND mediatype:texts',
        'subject:"Assamese literature" AND mediatype:texts',
        'subject:"Assam" AND mediatype:texts',
        'title:"Assamese" AND mediatype:texts',
        'title:"Asomiya" AND mediatype:texts',
        'title:"অসম" AND mediatype:texts',
        'title:"অসমীয়া" AND mediatype:texts',
        'collection:digitallibraryindia AND (subject:"Assam" OR language:"Assamese") AND mediatype:texts',
    ],
    "hindi": [
        'language:"Hindi" AND mediatype:texts',
        'language:"hin" AND mediatype:texts',
        'language:"hi" AND mediatype:texts',
        'subject:"Hindi literature" AND mediatype:texts',
        'subject:"Hindi" AND mediatype:texts',
        'title:"Hindi" AND mediatype:texts',
        'collection:digitallibraryindia AND language:"Hindi" AND mediatype:texts',
    ],
}

WIKI_SITES = {
    "assamese": [
        "https://as.wikisource.org/w/api.php",
        "https://as.wikibooks.org/w/api.php",
        "https://as.wikinews.org/w/api.php",
        "https://as.wikiquote.org/w/api.php",
        "https://as.wikipedia.org/w/api.php",
    ],
    "hindi": [
        "https://hi.wikisource.org/w/api.php",
        "https://hi.wikibooks.org/w/api.php",
        "https://hi.wikinews.org/w/api.php",
        "https://hi.wikiquote.org/w/api.php",
        "https://kavitakosh.org/kk/api.php",
        "https://gadyakosh.org/gk/api.php",
    ],
}


# ==========================================
# 1. ARCHIVE.ORG BULK OCR BOOK COLLECTOR
# ==========================================

def search_archive_items(query, rows, session):
    identifiers = []
    page_size = 1000
    start = 0
    while len(identifiers) < rows:
        params = {
            "q": query,
            "fl[]": "identifier",
            "rows": str(min(page_size, rows - len(identifiers))),
            "start": str(start),
            "output": "json",
        }
        for attempt in range(4):
            try:
                resp = session.get(SEARCH_API, params=params, timeout=30)
                if resp.status_code == 200:
                    data = resp.json()
                    docs = data.get("response", {}).get("docs", [])
                    if not docs:
                        return identifiers
                    identifiers.extend(d["identifier"] for d in docs)
                    start += len(docs)
                    break
                elif resp.status_code == 429:
                    time.sleep(5 * (attempt + 1))
            except Exception:
                time.sleep(2 * (attempt + 1))
        if len(docs) < page_size:
            break
        time.sleep(0.5)
    return identifiers[:rows]


def get_archive_text_url(identifier, session):
    for attempt in range(3):
        try:
            resp = session.get(METADATA_API.format(identifier=identifier), timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                files = data.get("files", [])
                for f in files:
                    name = f.get("name", "")
                    if name.endswith("_djvu.txt") or f.get("format") == "DjVuTXT":
                        return f"https://archive.org/download/{identifier}/{name}"
                for f in files:
                    name = f.get("name", "")
                    if name.endswith(".txt") and not name.endswith("_meta.txt") and not name.endswith("_files.xml"):
                        return f"https://archive.org/download/{identifier}/{name}"
                return None
            elif resp.status_code == 429:
                time.sleep(3 * (attempt + 1))
        except Exception:
            time.sleep(2)
    return None


def fetch_archive_book(identifier):
    session = requests.Session()
    session.headers.update(HEADERS)
    txt_url = get_archive_text_url(identifier, session)
    if not txt_url:
        return identifier, None
    for attempt in range(3):
        try:
            resp = session.get(txt_url, timeout=45)
            if resp.status_code == 200 and len(resp.text) > 500:
                # Clean lines
                lines = [re.sub(r"\s+", " ", l).strip() for l in resp.text.split("\n") if len(l.strip()) >= 10]
                return identifier, "\n".join(lines)
            elif resp.status_code == 429:
                time.sleep(4)
        except Exception:
            time.sleep(2)
    return identifier, None


def collect_archive_org_books(lang, max_books=5000, num_workers=16):
    out_dir = PROJECT_ROOT / lang / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"archive_org_bulk_{lang}.txt"
    ckpt_path = out_dir / f"archive_org_bulk_{lang}_checkpoint.json"

    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"\n[{lang.upper()}] Searching Archive.org across multiple queries...")
    all_identifiers = set()
    for q in ARCHIVE_QUERIES[lang]:
        items = search_archive_items(q, max_books, session)
        all_identifiers.update(items)
        print(f"  Query: '{q[:40]}...' -> {len(items)} found (Total unique: {len(all_identifiers)})")

    done = set()
    if ckpt_path.exists():
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                done = set(json.load(f).get("done", []))
        except Exception:
            pass

    remaining = [i for i in all_identifiers if i not in done]
    print(f"[{lang.upper()}] Archive.org Candidates: {len(all_identifiers):,}, Already done: {len(done):,}, Remaining: {len(remaining):,}")

    if not remaining:
        print(f"[{lang.upper()}] No new Archive.org books to download.")
        return

    n_written = 0
    n_words = 0
    write_lock = Lock()
    mode = "a" if done else "w"

    with open(out_path, mode, encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(fetch_archive_book, ident): ident for ident in remaining}
            for idx, future in enumerate(as_completed(futures), 1):
                identifier, text = future.result()
                with write_lock:
                    if text:
                        out_f.write(text + "\n")
                        n_written += 1
                        n_words += len(text.split())
                    done.add(identifier)
                    if idx % 25 == 0:
                        out_f.flush()
                        with open(ckpt_path, "w", encoding="utf-8") as ckpt_f:
                            json.dump({"done": list(done)}, ckpt_f)
                        print(f"  [{lang.upper()} Archive.org] {idx}/{len(remaining)} processed | {n_written} books saved | ~{n_words:,} words", flush=True)

    with open(ckpt_path, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done": list(done)}, ckpt_f)
    print(f"[✓] [{lang.upper()}] Archive.org Done! Total {n_written:,} books (~{n_words:,} words) -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="High-throughput manual corpus collector.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese", "both"], help="Target language")
    parser.add_argument("--max_books", type=int, default=5000, help="Max archive.org books to fetch")
    parser.add_argument("--workers", type=int, default=16, help="Parallel worker threads")
    args = parser.parse_args()

    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]
    for lang in langs:
        collect_archive_org_books(lang, max_books=args.max_books, num_workers=args.workers)


if __name__ == "__main__":
    main()
