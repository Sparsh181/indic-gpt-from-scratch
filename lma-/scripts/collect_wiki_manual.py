"""
collect_wiki_manual.py

Generic MediaWiki scraper for Kavita Kosh, Gadya Kosh (Hindi literature
wikis) and Assamese Wikisource. Uses raw wikitext (action=query,
prop=revisions) instead of the TextExtracts extension, since smaller
independent MediaWiki installs (like Kavita Kosh) don't have that
extension enabled -- only WMF-hosted wikis (Wikipedia, Wikisource) do.
Wikitext is stripped to plain text with regex.

Usage:
    python collect_wiki_manual.py --site kavitakosh --lang hindi
    python collect_wiki_manual.py --site gadyakosh --lang hindi
    python collect_wiki_manual.py --site as_wikisource --lang assamese
"""
import argparse
import json
import os
import re
import time
import requests

SITES = {
    "kavitakosh": {"api": "https://kavitakosh.org/kk/api.php", "lang": "hindi"},
    "gadyakosh": {"api": "https://gadyakosh.org/gk/api.php", "lang": "hindi"},
    "as_wikisource": {"api": "https://as.wikisource.org/w/api.php", "lang": "assamese"},
    "as_wikibooks": {"api": "https://as.wikibooks.org/w/api.php", "lang": "assamese"},
    "as_wikinews": {"api": "https://as.wikinews.org/w/api.php", "lang": "assamese"},
    "as_wikiquote": {"api": "https://as.wikiquote.org/w/api.php", "lang": "assamese"},
    "hi_wikisource": {"api": "https://hi.wikisource.org/w/api.php", "lang": "hindi"},
    "hi_wikibooks": {"api": "https://hi.wikibooks.org/w/api.php", "lang": "hindi"},
    "hi_wikinews": {"api": "https://hi.wikinews.org/w/api.php", "lang": "hindi"},
    "hi_wikiquote": {"api": "https://hi.wikiquote.org/w/api.php", "lang": "hindi"},
}

HEADERS = {
    "User-Agent": "LMA-CourseProject/1.0 (educational use; contact: your_email@example.com)"
}

TEMPLATE_RE = re.compile(r"\{\{.*?\}\}", re.DOTALL)
LINK_RE = re.compile(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]")
EXTLINK_RE = re.compile(r"\[.*?\]")
BOLD_RE = re.compile(r"'{2,}")
HEADER_RE = re.compile(r"=+.*?=+")
HTML_RE = re.compile(r"<.*?>")
WS_RE = re.compile(r"\s+")


def strip_wikitext(text):
    text = TEMPLATE_RE.sub("", text)
    text = LINK_RE.sub(r"\1", text)
    text = EXTLINK_RE.sub("", text)
    text = BOLD_RE.sub("", text)
    text = HEADER_RE.sub("", text)
    text = HTML_RE.sub("", text)
    text = WS_RE.sub(" ", text).strip()
    return text


def api_post(session, api_url, params, retries=5):
    params = dict(params)
    params["maxlag"] = "5"
    for attempt in range(retries):
        try:
            resp = session.post(api_url, data=params, timeout=(10, 30))
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 10 * (attempt + 1)))
                print(f"[warn] 429, sleeping {retry_after}s")
                time.sleep(retry_after)
                continue
            return resp.json()
        except requests.exceptions.RequestException as e:
            wait = min(3 * (2 ** attempt), 60)
            print(f"[warn] request failure ({type(e).__name__}), backing off {wait}s")
            time.sleep(wait)
        except requests.exceptions.JSONDecodeError:
            wait = min(3 * (2 ** attempt), 60)
            print(f"[warn] non-JSON response, backing off {wait}s")
            time.sleep(wait)
    return None


def list_all_titles(session, api_url, limit=None):
    titles = []
    params = {
        "action": "query", "list": "allpages", "aplimit": "500",
        "format": "json", "apnamespace": 0, "apfilterredir": "nonredirects",
    }
    while True:
        resp = api_post(session, api_url, params)
        if resp is None:
            raise RuntimeError("Failed to list titles.")
        titles.extend(p["title"] for p in resp["query"]["allpages"])
        if limit and len(titles) >= limit:
            return titles[:limit]
        if "continue" in resp:
            params.update(resp["continue"])
            time.sleep(1)
        else:
            break
    return titles


def fetch_articles_batch(session, api_url, titles_batch):
    params = {
        "action": "query", "prop": "revisions", "rvprop": "content",
        "rvslots": "main", "redirects": True,
        "titles": "|".join(titles_batch), "format": "json",
    }
    resp = api_post(session, api_url, params)
    if resp is None:
        return None
    results = {}
    for page in resp["query"]["pages"].values():
        if "missing" in page or "revisions" not in page:
            continue
        title = page.get("title", "")
        try:
            raw = page["revisions"][0]["slots"]["main"]["*"]
        except (KeyError, IndexError):
            continue
        results[title] = strip_wikitext(raw)
    return results


def collect(site_key, max_articles=None, batch_size=20, pause=2.0):
    site = SITES[site_key]
    api_url, lang = site["api"], site["lang"]

    out_dir = os.path.join(os.path.dirname(__file__), "..", lang, "raw")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{site_key}.txt")
    checkpoint_path = os.path.join(out_dir, f"{site_key}_checkpoint.json")

    session = requests.Session()
    session.headers.update(HEADERS)

    all_titles = list_all_titles(session, api_url, limit=max_articles)
    print(f"[{site_key}] Found {len(all_titles)} non-redirect titles.")

    done = set()
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            done = set(json.load(f)["done_titles"])
    remaining = [t for t in all_titles if t not in done]
    print(f"[{site_key}] Already done: {len(done)}, remaining: {len(remaining)}")

    n_written, n_empty = 0, 0
    mode = "a" if done else "w"
    with open(out_path, mode, encoding="utf-8") as out_f:
        for i in range(0, len(remaining), batch_size):
            batch = remaining[i:i + batch_size]
            results = fetch_articles_batch(session, api_url, batch)
            if results is None:
                print(f"[{site_key}] [skip] batch of {len(batch)} failed")
                time.sleep(pause)
                continue
            for text in results.values():
                if text:
                    out_f.write(text + "\n")
                    n_written += 1
                else:
                    n_empty += 1
            done.update(batch)
            if (i // batch_size) % 25 == 0:
                out_f.flush()
                with open(checkpoint_path, "w", encoding="utf-8") as ckpt_f:
                    json.dump({"done_titles": list(done)}, ckpt_f, ensure_ascii=False)
                print(f"[{site_key}] {len(done)}/{len(all_titles)} done, {n_written} kept, {n_empty} empty")
            time.sleep(pause)

    with open(checkpoint_path, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done_titles": list(done)}, ckpt_f, ensure_ascii=False)
    print(f"[{site_key}] Done. Wrote {n_written:,} articles to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", required=True, choices=list(SITES.keys()))
    parser.add_argument("--lang", required=True)
    parser.add_argument("--max_articles", type=int, default=None)
    args = parser.parse_args()
    collect(args.site, max_articles=args.max_articles)
