"""
collect_assamese_manual.py

Scrapes Assamese Wikipedia. No caps. Resumable via checkpoint. Adds
maxlag=5 (Wikimedia's own politeness signal -- server tells us to back off
before we get hard rate-limited) and a longer pause, since running two
Wikimedia-family scrapers concurrently was tripping a shared IP-level limit.
"""
import json
import os
import time
import requests

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assamese", "raw")
os.makedirs(OUT_DIR, exist_ok=True)

WIKI_API = "https://as.wikipedia.org/w/api.php"
OUT_PATH = os.path.join(OUT_DIR, "as_wikipedia.txt")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "as_wikipedia_checkpoint.json")
FAILED_LOG_PATH = os.path.join(OUT_DIR, "as_wikipedia_failed_batches.log")

HEADERS = {
    "User-Agent": "LMA-CourseProject/1.0 (educational use; contact: your_email@example.com)"
}

session = requests.Session()
session.headers.update(HEADERS)


def api_post(params, retries=6):
    params = dict(params)
    params["maxlag"] = "5"  # ask the server to tell us to slow down proactively
    for attempt in range(retries):
        try:
            resp = session.post(WIKI_API, data=params, timeout=(10, 30))
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 10 * (attempt + 1)))
                print(f"[warn] 429 rate limited, sleeping {retry_after}s")
                time.sleep(retry_after)
                continue
            return resp.json()
        except requests.exceptions.RequestException as e:
            wait = min(3 * (2 ** attempt), 60)
            print(f"[warn] request-level failure ({type(e).__name__}: {e}), "
                  f"attempt {attempt+1}/{retries}, backing off {wait}s")
            time.sleep(wait)
        except requests.exceptions.JSONDecodeError:
            wait = min(3 * (2 ** attempt), 60)
            print(f"[warn] non-JSON response, attempt {attempt+1}/{retries}, backing off {wait}s")
            try:
                print(f"[warn] status={resp.status_code}, body starts: {resp.text[:200]!r}")
            except Exception:
                pass
            time.sleep(wait)
    return None


def list_all_titles(limit=None):
    titles = []
    params = {
        "action": "query", "list": "allpages", "aplimit": "500",
        "format": "json", "apnamespace": 0,
        "apfilterredir": "nonredirects",
    }
    while True:
        resp = api_post(params)
        if resp is None:
            raise RuntimeError("Failed to list titles -- check network/rate limiting.")
        titles.extend(p["title"] for p in resp["query"]["allpages"])
        if limit and len(titles) >= limit:
            return titles[:limit]
        if "continue" in resp:
            params.update(resp["continue"])
            time.sleep(1)
        else:
            break
    return titles


def fetch_articles_batch(titles_batch):
    params = {
        "action": "query", "prop": "extracts", "explaintext": True,
        "exlimit": "20", "redirects": True,
        "titles": "|".join(titles_batch), "format": "json",
    }
    resp = api_post(params)
    if resp is None:
        return None
    results = {}
    for page in resp["query"]["pages"].values():
        if "missing" in page:
            continue
        results[page.get("title", "")] = page.get("extract", "").strip()
    return results


def load_checkpoint():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"done_titles": []}


def save_checkpoint(done_titles):
    with open(CHECKPOINT_PATH, "w", encoding="utf-8") as f:
        json.dump({"done_titles": done_titles}, f, ensure_ascii=False)


def collect(max_articles=None, batch_size=20, pause=3.0):
    all_titles = list_all_titles(limit=max_articles)
    print(f"Found {len(all_titles)} non-redirect titles total.")

    checkpoint = load_checkpoint()
    done_set = set(checkpoint["done_titles"])
    remaining = [t for t in all_titles if t not in done_set]
    print(f"Resuming: {len(done_set)} already done, {len(remaining)} remaining.")

    n_written, n_empty, n_failed_batches = 0, 0, 0
    mode = "a" if done_set else "w"

    with open(OUT_PATH, mode, encoding="utf-8") as out_f, \
         open(FAILED_LOG_PATH, "a", encoding="utf-8") as fail_f:
        for i in range(0, len(remaining), batch_size):
            batch = remaining[i:i + batch_size]
            results = fetch_articles_batch(batch)

            if results is None:
                n_failed_batches += 1
                fail_f.write("|".join(batch) + "\n")
                print(f"[skip] batch of {len(batch)} failed persistently, logged for retry")
                time.sleep(pause)
                continue

            for text in results.values():
                text = text.replace("\n", " ").strip()
                if text:
                    out_f.write(text + "\n")
                    n_written += 1
                else:
                    n_empty += 1

            done_set.update(batch)
            if (i // batch_size) % 25 == 0:
                save_checkpoint(list(done_set))
                out_f.flush()
                print(f"{len(done_set)}/{len(all_titles)} done, "
                      f"{n_written} kept, {n_empty} empty, {n_failed_batches} failed batches so far")
            time.sleep(pause)

    save_checkpoint(list(done_set))
    print(f"Done. Wrote {n_written:,} new articles ({n_empty:,} empty, "
          f"{n_failed_batches} batches failed -> see {FAILED_LOG_PATH}) to {OUT_PATH}")


if __name__ == "__main__":
    collect(max_articles=None)
