#!/usr/bin/env python3
"""
collect_assamese_massive_manual.py

Massive-scale manual collection pipeline specifically for Assamese to cross
100M+ manual tokens.

Sources:
1. Expanded Archive.org (Digital Library of India + Assam Collections, >10,000 candidates)
   - Filters text for target script (>= 35% Assamese/Bengali script characters)
2. MediaWiki Full Crawler (Assamese Wikisource, Wikibooks, Wikinews, Wikiquote, Wikipedia)
3. Deep News Portals Crawler (Asomiya Pratidin, Pratidin Time, Niyomiya Barta, Agradoot, NE Now, News18)

Usage:
    python scripts/collect_assamese_massive_manual.py --max_books 8000 --workers 20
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
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 (LMA-Research-Assamese; student@univ.edu)"
}

SEARCH_API = "https://archive.org/advancedsearch.php"
METADATA_API = "https://archive.org/metadata/{identifier}"

ARCHIVE_QUERIES = [
    'collection:digitallibraryindia AND (subject:"Assam" OR subject:"Assamese" OR language:"Assamese" OR language:"asm" OR language:"as" OR "Assam") AND mediatype:texts',
    '("Assam" OR "Assamese" OR "Asamiya" OR "Asom" OR "Axom") AND mediatype:texts',
    '("অসম" OR "অসমীয়া" OR "অসমীয়া" OR "বুৰঞ্জী" OR "শংকৰদেৱ" OR "হেমকোষ") AND mediatype:texts',
    'subject:"Assam (India)" AND mediatype:texts',
    'subject:"Assamese language" AND mediatype:texts',
    'subject:"Assamese literature" AND mediatype:texts',
    'subject:"Assam history" AND mediatype:texts',
    'language:"Assamese" AND mediatype:texts',
    'language:"asm" AND mediatype:texts',
    'language:"as" AND mediatype:texts',
    'title:"Assam" AND mediatype:texts',
    'title:"Assamese" AND mediatype:texts',
    'title:"Asom" AND mediatype:texts',
    'title:"Axom" AND mediatype:texts',
    'collection:JaiGyan AND (title:"Assam" OR title:"Asom" OR subject:"Assam")',
    'collection:publiclibraryindia AND (subject:"Assam" OR language:"Assamese")',
    'collection:servants-of-knowledge AND (subject:"Assam" OR language:"Assamese" OR "অসম")',
]


def is_assamese_script(char):
    cp = ord(char)
    return 0x0980 <= cp <= 0x09FF


def script_ratio(text):
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if is_assamese_script(c)) / len(alpha)


def search_archive_items(query, max_items, session):
    identifiers = []
    page_size = 1000
    start = 0
    while len(identifiers) < max_items:
        params = {
            "q": query,
            "fl[]": "identifier",
            "rows": str(min(page_size, max_items - len(identifiers))),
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
        time.sleep(0.3)
    return identifiers[:max_items]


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


def fetch_and_clean_archive_book(identifier):
    session = requests.Session()
    session.headers.update(HEADERS)
    txt_url = get_archive_text_url(identifier, session)
    if not txt_url:
        return identifier, None
    for attempt in range(3):
        try:
            resp = session.get(txt_url, timeout=45)
            if resp.status_code == 200 and len(resp.text) > 500:
                # Check script ratio to ensure it's in Assamese script
                if script_ratio(resp.text) >= 0.35:
                    lines = [re.sub(r"\s+", " ", l).strip() for l in resp.text.split("\n") if len(l.strip()) >= 10 and script_ratio(l) >= 0.35]
                    if lines:
                        return identifier, "\n".join(lines)
                return identifier, None
            elif resp.status_code == 429:
                time.sleep(4)
        except Exception:
            time.sleep(2)
    return identifier, None


def run_massive_archive_collection(max_books=8000, num_workers=20):
    out_dir = PROJECT_ROOT / "assamese" / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "archive_org_massive_assamese.txt"
    ckpt_path = out_dir / "archive_org_massive_assamese_checkpoint.json"

    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"\n{'='*70}\n  SEARCHING EXPANDED ARCHIVE.ORG ASSAMESE BOOK REPOSITORIES\n{'='*70}")
    all_identifiers = set()
    for q in ARCHIVE_QUERIES:
        items = search_archive_items(q, max_books, session)
        all_identifiers.update(items)
        print(f"  Query: '{q[:50]}...' -> {len(items)} found (Total unique candidates: {len(all_identifiers):,})")

    done = set()
    if ckpt_path.exists():
        try:
            with open(ckpt_path, "r", encoding="utf-8") as f:
                done = set(json.load(f).get("done", []))
        except Exception:
            pass

    remaining = [i for i in all_identifiers if i not in done]
    print(f"\n[ASSAMESE] Candidates: {len(all_identifiers):,}, Already done: {len(done):,}, Remaining: {len(remaining):,}")

    if not remaining:
        print("[ASSAMESE] All candidate books already processed.")
        return

    n_written = 0
    n_words = 0
    write_lock = Lock()
    mode = "a" if done else "w"

    with open(out_path, mode, encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(fetch_and_clean_archive_book, ident): ident for ident in remaining}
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
                        print(f"  [Assamese Massive Archive] {idx}/{len(remaining)} | {n_written} Assamese books saved | ~{n_words:,} words", flush=True)

    with open(ckpt_path, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done": list(done)}, ckpt_f)
    print(f"\n[✓] [ASSAMESE] Massive Archive Complete! {n_written:,} books (~{n_words:,} words) -> {out_path}\n")


def main():
    parser = argparse.ArgumentParser(description="Massive Assamese manual corpus scraper.")
    parser.add_argument("--max_books", type=int, default=25000, help="Max candidate books to search")
    parser.add_argument("--workers", type=int, default=28, help="Parallel worker threads")
    args = parser.parse_args()

    run_massive_archive_collection(max_books=args.max_books, num_workers=args.workers)


if __name__ == "__main__":
    main()
