"""
collect_archive_org_bulk.py

Large-scale archive.org book scraper. Pulls OCR'd full-text (_djvu.txt)
from public-domain books for a given language, threaded for real
throughput. Books are long (tens of thousands of words each), making this
the highest-leverage manual source for reaching real volume targets.

Usage:
    python collect_archive_org_bulk.py --lang hindi
    python collect_archive_org_bulk.py --lang assamese
"""
import argparse
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import requests

LANG_QUERY = {
    "hindi": '(language:"Hindi" OR language:"hin" OR language:"hi") AND mediatype:texts',
    "assamese": '(language:"Assamese" OR language:"asm" OR language:"as") AND mediatype:texts',
}

HEADERS = {
    "User-Agent": "LMA-CourseProject/1.0 (educational use; contact: student@univ.edu)"
}

SEARCH_API = "https://archive.org/advancedsearch.php"
METADATA_API = "https://archive.org/metadata/{identifier}"

N_WORKERS = 4
write_lock = Lock()


def search_items(query, rows, session):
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
        for attempt in range(5):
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
                    time.sleep(10 * (attempt + 1))
            except Exception:
                time.sleep(3 * (2 ** attempt))
        time.sleep(1.0)
    return identifiers[:rows]


def get_djvu_txt_url(identifier, session):
    for attempt in range(4):
        try:
            resp = session.get(METADATA_API.format(identifier=identifier), timeout=20)
            if resp.status_code == 200:
                data = resp.json()
                files = data.get("files", [])
                # 1. Prefer djvu text
                for f in files:
                    name = f.get("name", "")
                    if name.endswith("_djvu.txt") or f.get("format") == "DjVuTXT":
                        return f"https://archive.org/download/{identifier}/{name}"
                # 2. Text PDF / OCR text
                for f in files:
                    name = f.get("name", "")
                    if name.endswith(".txt") and not name.endswith("_meta.txt") and not name.endswith("_files.xml"):
                        return f"https://archive.org/download/{identifier}/{name}"
                return None
            elif resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
            else:
                return None
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


def clean_ocr_text(text):
    lines = []
    for raw in text.split("\n"):
        c = re.sub(r"\s+", " ", raw).strip()
        if len(c) >= 10:
            lines.append(c)
    return "\n".join(lines)


def process_item(identifier):
    session = requests.Session()
    session.headers.update(HEADERS)
    txt_url = get_djvu_txt_url(identifier, session)
    if not txt_url:
        return identifier, None
    for attempt in range(4):
        try:
            resp = session.get(txt_url, timeout=45)
            if resp.status_code == 200 and len(resp.text) > 500:
                return identifier, clean_ocr_text(resp.text)
            elif resp.status_code == 429:
                time.sleep(5 * (attempt + 1))
            else:
                break
        except Exception:
            time.sleep(2 * (attempt + 1))
    return identifier, None


def load_done(checkpoint_path):
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return set(json.load(f)["done"])
    return set()


def collect(lang, max_items=5000):
    out_dir = os.path.join(os.path.dirname(__file__), "..", lang, "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "archive_org_bulk.txt")
    checkpoint_path = os.path.join(out_dir, "archive_org_bulk_checkpoint.json")

    session = requests.Session()
    session.headers.update(HEADERS)

    print(f"[{lang}] Searching archive.org for up to {max_items} items...")
    identifiers = search_items(LANG_QUERY[lang], max_items, session)
    print(f"[{lang}] Found {len(identifiers)} candidate items.")

    done = load_done(checkpoint_path)
    remaining = [i for i in identifiers if i not in done]
    print(f"[{lang}] Already done: {len(done)}, remaining: {len(remaining)}")

    n_written, n_words = 0, 0
    mode = "a" if done else "w"
    out_f = open(out_path, mode, encoding="utf-8")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_item, ident): ident for ident in remaining}
        for i, future in enumerate(as_completed(futures)):
            identifier, text = future.result()
            with write_lock:
                if text:
                    out_f.write(text + "\n")
                    n_written += 1
                    n_words += len(text.split())
                done.add(identifier)
                if i % 20 == 0:
                    out_f.flush()
                    with open(checkpoint_path, "w", encoding="utf-8") as ckpt_f:
                        json.dump({"done": list(done)}, ckpt_f, ensure_ascii=False)
                    print(f"[{lang}] {i}/{len(remaining)} processed, "
                          f"{n_written} books kept, ~{n_words:,} words so far")

    out_f.close()
    with open(checkpoint_path, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done": list(done)}, ckpt_f, ensure_ascii=False)
    print(f"[{lang}] Done. Wrote {n_written:,} books (~{n_words:,} words) to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"])
    parser.add_argument("--max_items", type=int, default=5000)
    args = parser.parse_args()
    collect(args.lang, args.max_items)
