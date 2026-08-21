"""
collect_archive_org_broad.py

Broader archive.org search than collect_archive_org_bulk.py -- searches
multiple query variants (language facet, subject keywords, title keywords)
to catch Assamese items that might be miscategorized or tagged differently,
then dedupes and processes them all.
"""
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import requests

HEADERS = {
    "User-Agent": "LMA-CourseProject/1.0 (educational use; contact: your_email@example.com)"
}
SEARCH_API = "https://archive.org/advancedsearch.php"
METADATA_API = "https://archive.org/metadata/{identifier}"
N_WORKERS = 8
write_lock = Lock()

QUERIES = [
    'language:"Assamese" AND mediatype:texts',
    'subject:"Assamese" AND mediatype:texts',
    'subject:"Assamese literature" AND mediatype:texts',
    'title:"Asomiya" AND mediatype:texts',
    'title:"Assamese" AND mediatype:texts',
    'collection:digitallibraryindia AND subject:"Assam" AND mediatype:texts',
]


def search_items(query, rows, session):
    identifiers = []
    page_size = 500
    start = 0
    while len(identifiers) < rows:
        params = {
            "q": query, "fl[]": "identifier",
            "rows": str(min(page_size, rows - len(identifiers))),
            "start": str(start), "output": "json",
        }
        try:
            resp = session.get(SEARCH_API, params=params, timeout=45)
        except requests.exceptions.RequestException:
            break
        if resp.status_code != 200:
            break
        try:
            data = resp.json()
        except requests.exceptions.JSONDecodeError:
            break
        docs = data.get("response", {}).get("docs", [])
        if not docs:
            break
        identifiers.extend(d["identifier"] for d in docs)
        start += len(docs)
        print(f"    [{query[:40]}] {len(identifiers)} so far", flush=True)
        if len(docs) < page_size:
            break
        time.sleep(0.5)
    return identifiers[:rows]


def get_djvu_txt_url(identifier, session):
    resp = session.get(METADATA_API.format(identifier=identifier), timeout=20)
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except requests.exceptions.JSONDecodeError:
        return None
    for f in data.get("files", []):
        name = f.get("name", "")
        if name.endswith("_djvu.txt"):
            return f"https://archive.org/download/{identifier}/{name}"
    return None


def clean_ocr_text(text):
    return re.sub(r"\s+", " ", text).strip()


def process_item(identifier):
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        txt_url = get_djvu_txt_url(identifier, session)
        if not txt_url:
            return identifier, None
        resp = session.get(txt_url, timeout=45)
        if resp.status_code == 200 and len(resp.text) > 500:
            return identifier, clean_ocr_text(resp.text)
    except requests.exceptions.RequestException:
        pass
    return identifier, None


def load_done(checkpoint_path):
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return set(json.load(f)["done"])
    return set()


def collect(rows_per_query=2000):
    out_dir = os.path.join(os.path.dirname(__file__), "..", "assamese", "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "archive_org_broad.txt")
    checkpoint_path = os.path.join(out_dir, "archive_org_broad_checkpoint.json")

    session = requests.Session()
    session.headers.update(HEADERS)

    all_ids = set()
    for q in QUERIES:
        print(f"Searching: {q}")
        ids = search_items(q, rows_per_query, session)
        print(f"  -> {len(ids)} results")
        all_ids.update(ids)

    all_ids = list(all_ids)
    print(f"Total unique identifiers across all queries: {len(all_ids)}")

    done = load_done(checkpoint_path)
    remaining = [i for i in all_ids if i not in done]
    print(f"Already done: {len(done)}, remaining: {len(remaining)}")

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
                    print(f"{i}/{len(remaining)} processed, {n_written} kept, ~{n_words:,} words")

    out_f.close()
    with open(checkpoint_path, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done": list(done)}, ckpt_f, ensure_ascii=False)
    print(f"Done. Wrote {n_written:,} items (~{n_words:,} words) to {out_path}")


if __name__ == "__main__":
    collect()
