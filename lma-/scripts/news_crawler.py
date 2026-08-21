"""
news_crawler.py

Generic manual-collection crawler: given a news site's sitemap or archive
index, follows links to individual articles and extracts <p> text. Designed
to run for hours and produce real volume (thousands of articles), not just
the dozens an RSS feed gives you.

Usage (as a library, called from language-specific scripts):
    from news_crawler import crawl_from_sitemap
    crawl_from_sitemap(sitemap_url, out_path, max_articles=5000)
"""
import os
import re
import time
import xml.etree.ElementTree as ET
from html.parser import HTMLParser

import requests

HEADERS = {
    "User-Agent": "Mozilla/5.0 (LMA-CourseProject/1.0; educational use; contact: your_email@example.com)"
}

session = requests.Session()
session.headers.update(HEADERS)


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


def fetch(url, retries=3, timeout=15):
    for attempt in range(retries):
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            wait = 2 ** attempt
            time.sleep(wait)
    return None


def get_urls_from_sitemap(sitemap_url):
    """Handles both a sitemap index (list of sitemaps) and a leaf sitemap
    (list of actual page URLs)."""
    resp = fetch(sitemap_url)
    if resp is None:
        return []
    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return []
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}
    urls = [loc.text.strip() for loc in root.findall(".//sm:loc", ns) if loc.text]
    return urls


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
    if len(text) < min_chars:
        return None
    return text


def load_done(checkpoint_path):
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, "r", encoding="utf-8") as f:
            return set(line.strip() for line in f)
    return set()


def crawl_from_url_list(urls, out_path, checkpoint_path, max_articles=None, pause=0.5):
    done = load_done(checkpoint_path)
    urls = [u for u in urls if u not in done]
    if max_articles:
        urls = urls[:max_articles]
    print(f"Crawling {len(urls)} new URLs (already done: {len(done)})")

    n_written = 0
    mode = "a" if done else "w"
    with open(out_path, mode, encoding="utf-8") as out_f, \
         open(checkpoint_path, "a", encoding="utf-8") as ckpt_f:
        for i, url in enumerate(urls):
            text = extract_article_text(url)
            if text:
                out_f.write(text + "\n")
                n_written += 1
            ckpt_f.write(url + "\n")
            ckpt_f.flush()
            if i % 50 == 0:
                out_f.flush()
                print(f"{i}/{len(urls)} processed, {n_written} kept")
            time.sleep(pause)
    print(f"Done. Wrote {n_written:,} new articles to {out_path}")
