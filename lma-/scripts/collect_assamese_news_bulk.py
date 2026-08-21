"""
collect_assamese_news_bulk.py

Bulk manual collection from real Assamese news sites. Since these sites
don't have confirmed RSS feeds or predictable sitemap paths, this crawls
homepages + a few common section/pagination URLs, extracts internal links
that look like articles (path depth >= 2, contains a hyphenated slug or
digits), then extracts <p> text from each. Parallelized with a thread pool.
"""
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from threading import Lock
from urllib.parse import urljoin, urlparse

import requests

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "assamese", "raw")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "as_news_bulk.txt")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "as_news_bulk_checkpoint.txt")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (LMA-CourseProject/1.0; educational use; contact: your_email@example.com)"
}

# Real Assamese news domains. Each entry: (base_url, extra section paths to also crawl for links)
def _paginate(base_paths, max_pages=15):
    """Generate /page/2, /page/3, ... variants for WordPress-style sites."""
    out = list(base_paths)
    for p in base_paths:
        for page_num in range(2, max_pages + 1):
            out.append(f"{p.rstrip('/')}/page/{page_num}/")
    return out

SITES = [
    ("https://asomiyapratidin.in", _paginate(["/category/national/", "/category/state/", "/category/international/"])),
    ("https://www.pratidintime.com", _paginate(["/assam/", "/national/", "/international/"])),
    ("https://www.guwahatiplus.com", _paginate(["/assam", "/national", "/international"])),
    ("https://dainikagradoot.in", _paginate(["/"])),
    ("http://www.easternchronicle.net", _paginate(["/"])),
    ("http://www.dainikjanambhumi.co.in", _paginate(["/"])),
    ("https://www.niyomiyabarta.com", _paginate(["/category/assam/", "/category/national/"])),
    ("https://www.sentinelassam.com", _paginate(["/north-east-india-news/assam-news/", "/national-news/"])),
    ("https://nezine.com", _paginate(["/"])),
]

N_WORKERS = 12
PAUSE_BETWEEN_REQUESTS = 0.3

session = requests.Session()
session.headers.update(HEADERS)
write_lock = Lock()


class LinkExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for name, value in attrs:
                if name == "href" and value:
                    self.links.append(value)


class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_p = False
        self.chunks = []

    def handle_starttag(self, tag, attrs):
        if tag == "p":
            self.in_p = True

    def handle_endtag(self, tag):
        if tag == "p":
            self.in_p = False

    def handle_data(self, data):
        if self.in_p:
            self.chunks.append(data)


def fetch(url, retries=2, timeout=12):
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException:
            time.sleep(1)
    return None


def looks_like_article(url, base_domain):
    parsed = urlparse(url)
    if parsed.netloc and parsed.netloc != base_domain:
        return False
    path = parsed.path
    if not path or path == "/":
        return False
    segments = [s for s in path.split("/") if s]
    if len(segments) < 1:
        return False
    last = segments[-1]
    # article slugs are usually long, hyphenated, or end in a numeric id
    if len(last) > 15 or "-" in last or re.search(r"\d{3,}", last):
        # exclude obvious non-article paths
        if any(bad in path.lower() for bad in
               ["/category/", "/tag/", "/author/", "/page/", "/wp-", "/feed",
                "contact", "about", "privacy", "advertis"]):
            return False
        return True
    return False


def discover_links(base_url, extra_paths):
    base_domain = urlparse(base_url).netloc
    discovered = set()
    pages_to_check = [base_url] + [urljoin(base_url, p) for p in extra_paths]
    for page_url in pages_to_check:
        resp = fetch(page_url)
        if resp is None:
            continue
        parser = LinkExtractor()
        try:
            parser.feed(resp.text)
        except Exception:
            continue
        for href in parser.links:
            full_url = urljoin(page_url, href)
            if looks_like_article(full_url, base_domain):
                discovered.add(full_url)
        time.sleep(0.5)
    return discovered


def extract_article_text(url, min_chars=200):
    resp = fetch(url)
    if resp is None:
        return None
    parser = TextExtractor()
    try:
        parser.feed(resp.text)
    except Exception:
        return None
    text = " ".join(chunk.strip() for chunk in parser.chunks if chunk.strip())
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) >= min_chars else None


def load_done():
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f)
    return set()


def process_url(url):
    text = extract_article_text(url)
    time.sleep(PAUSE_BETWEEN_REQUESTS)
    return url, text


def collect():
    all_links = set()
    for base_url, extra_paths in SITES:
        print(f"Discovering links on {base_url} ...")
        links = discover_links(base_url, extra_paths)
        print(f"  found {len(links)} candidate article links")
        all_links.update(links)

    all_links = list(all_links)
    print(f"Total unique candidate article links: {len(all_links)}")

    done = load_done()
    remaining = [u for u in all_links if u not in done]
    print(f"Already done: {len(done)}, remaining: {len(remaining)}")

    n_written = 0
    mode = "a" if done else "w"
    out_f = open(OUT_PATH, mode, encoding="utf-8")
    ckpt_f = open(CHECKPOINT_PATH, "a", encoding="utf-8")

    with ThreadPoolExecutor(max_workers=N_WORKERS) as executor:
        futures = {executor.submit(process_url, url): url for url in remaining}
        for i, future in enumerate(as_completed(futures)):
            url, text = future.result()
            with write_lock:
                if text:
                    out_f.write(text + "\n")
                    n_written += 1
                ckpt_f.write(url + "\n")
                if i % 50 == 0:
                    out_f.flush()
                    ckpt_f.flush()
                    print(f"{i}/{len(remaining)} processed, {n_written} kept")

    out_f.close()
    ckpt_f.close()
    print(f"Done. Wrote {n_written:,} new articles to {OUT_PATH}")


if __name__ == "__main__":
    collect()
