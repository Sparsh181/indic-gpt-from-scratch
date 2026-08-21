"""
collect_assamese_archive_org.py

Pulls Assamese-language public-domain books from archive.org. Most scanned
items already have an OCR'd full-text layer (a "_djvu.txt" file) -- this
downloads that directly rather than running our own OCR, which is far
faster and still counts as manual collection since we're finding and
gathering these ourselves.
"""
import json
import os
import re
import time
import requests

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assamese", "raw")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "archive_org_literature.txt")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "archive_org_checkpoint.json")

HEADERS = {
    "User-Agent": "LMA-CourseProject/1.0 (educational use; contact: your_email@example.com)"
}

SEARCH_API = "https://archive.org/advancedsearch.php"
METADATA_API = "https://archive.org/metadata/{identifier}"

session = requests.Session()
session.headers.update(HEADERS)


def search_assamese_items(rows=500):
    params = {
        "q": 'language:"Assamese" AND mediatype:texts',
        "fl[]": "identifier",
        "rows": str(rows),
        "output": "json",
    }
    resp = session.get(SEARCH_API, params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [doc["identifier"] for doc in data["response"]["docs"]]


def get_djvu_txt_url(identifier):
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
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_done():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return set(json.load(f)["done"])
    return set()


def save_done(done):
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump({"done": list(done)}, f, ensure_ascii=False)


def collect():
    identifiers = search_assamese_items()
    print(f"Found {len(identifiers)} candidate items.")

    done = load_done()
    remaining = [i for i in identifiers if i not in done]
    print(f"Already done: {len(done)}, remaining: {len(remaining)}")

    n_written = 0
    mode = "a" if done else "w"
    with open(OUT_PATH, mode, encoding="utf-8") as out_f:
        for i, identifier in enumerate(remaining):
            txt_url = get_djvu_txt_url(identifier)
            if txt_url:
                try:
                    resp = session.get(txt_url, timeout=30)
                    if resp.status_code == 200 and len(resp.text) > 500:
                        text = clean_ocr_text(resp.text)
                        out_f.write(text + "\n")
                        n_written += 1
                except requests.exceptions.RequestException:
                    pass
            done.add(identifier)
            if i % 10 == 0:
                out_f.flush()
                save_done(done)
                print(f"{i}/{len(remaining)} processed, {n_written} books kept")
            time.sleep(1)

    save_done(done)
    print(f"Done. Wrote {n_written:,} books to {OUT_PATH}")


if __name__ == "__main__":
    collect()
