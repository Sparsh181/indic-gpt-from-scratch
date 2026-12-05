#!/usr/bin/env python3
"""
collect_assamese_deep_news.py

Deep recursive crawler for Assamese news portals and digital archives.
Extracts articles with extensive pagination (pages 1..100+) across all sections.

Supported Portals:
- Asomiya Pratidin (asomiyapratidin.in)
- Pratidin Time (pratidintime.com)
- Dainik Agradoot (dainikagradoot.in)
- Niyomiya Barta (niyomiyabarta.com)
- NorthEast Now Assamese (assam.nenow.in)
- News18 Assam (assam.news18.com)
- Guwahati Plus (guwahatiplus.com)

Usage:
    python scripts/collect_assamese_deep_news.py --pages_per_section 50 --workers 16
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
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36 (LMA-AssameseNews; student@univ.edu)"
}

OUT_DIR = PROJECT_ROOT / "assamese" / "raw"
OUT_PATH = OUT_DIR / "assamese_deep_news.txt"
CKPT_PATH = OUT_DIR / "assamese_deep_news_checkpoint.json"

SECTIONS = [
    # Asomiya Pratidin
    ("https://asomiyapratidin.in", [
        "/category/assam", "/category/state", "/category/national",
        "/category/international", "/category/editorial", "/category/sports",
        "/category/lifestyle", "/category/business", "/category/sahitya"
    ]),
    # Pratidin Time
    ("https://www.pratidintime.com", [
        "/assam", "/national", "/international", "/editorial",
        "/sports", "/entertainment", "/business", "/north-east"
    ]),
    # Dainik Agradoot
    ("https://dainikagradoot.in", [
        "/category/state", "/category/national", "/category/international",
        "/category/editorial", "/category/sports"
    ]),
    # Niyomiya Barta
    ("https://www.niyomiyabarta.com", [
        "/category/assam", "/category/national", "/category/international",
        "/category/sports", "/category/editorial"
    ]),
    # NorthEast Now
    ("https://assam.nenow.in", [
        "/category/assam", "/category/northeast", "/category/national",
        "/category/international", "/category/sports"
    ]),
]


def is_assamese_script(char):
    cp = ord(char)
    return 0x0980 <= cp <= 0x09FF


def script_ratio(text):
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for c in alpha if is_assamese_script(c)) / len(alpha)


class HTMLArticleExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.in_p = False
        self.in_article = False
        self.paragraphs = []
        self.current_p = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag in ["p", "article"]:
            self.in_p = True
            self.current_p = []
        if tag == "a":
            for k, v in attrs:
                if k == "href" and v:
                    self.links.append(v)

    def handle_endtag(self, tag):
        if tag in ["p", "article"]:
            self.in_p = False
            text = "".join(self.current_p).strip()
            if len(text) >= 15:
                self.paragraphs.append(text)
            self.current_p = []

    def handle_data(self, data):
        if self.in_p:
            self.current_p.append(data)


def fetch_url(url, session):
    for attempt in range(2):
        try:
            resp = session.get(url, headers=HEADERS, timeout=12)
            if resp.status_code == 200:
                return resp.text
        except Exception:
            time.sleep(1)
    return None


def crawl_section_page(base_url, section_path, page_num, session):
    url = f"{base_url.rstrip('/')}{section_path}/page/{page_num}/" if page_num > 1 else f"{base_url.rstrip('/')}{section_path}/"
    html = fetch_url(url, session)
    if not html:
        return []
    parser = HTMLArticleExtractor()
    try:
        parser.feed(html)
    except Exception:
        pass
    
    article_links = []
    base_domain = urlparse(base_url).netloc
    for link in parser.links:
        full_url = urljoin(url, link)
        parsed = urlparse(full_url)
        if parsed.netloc == base_domain and (re.search(r'/\d{4}/\d{2}/', parsed.path) or re.search(r'-[a-z0-9]+', parsed.path) or len(parsed.path.split('/')) >= 3):
            article_links.append(full_url)
    return list(set(article_links))


def extract_article_content(url):
    session = requests.Session()
    html = fetch_url(url, session)
    if not html:
        return url, None
    parser = HTMLArticleExtractor()
    try:
        parser.feed(html)
    except Exception:
        pass
    
    clean_paras = []
    for p in parser.paragraphs:
        clean_text = re.sub(r"\s+", " ", p).strip()
        if len(clean_text) >= 15 and script_ratio(clean_text) >= 0.35:
            clean_paras.append(clean_text)

    if clean_paras:
        return url, "\n".join(clean_paras)
    return url, None


def main():
    parser = argparse.ArgumentParser(description="Deep Assamese news scraper.")
    parser.add_argument("--pages_per_section", type=int, default=50, help="Pages to crawl per category")
    parser.add_argument("--workers", type=int, default=16, help="Worker threads")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_urls = set()
    if CKPT_PATH.exists():
        try:
            with open(CKPT_PATH, "r", encoding="utf-8") as f:
                done_urls = set(json.load(f).get("done", []))
        except Exception:
            pass

    session = requests.Session()
    print(f"\n{'='*70}\n  DEEP ASSAMESE NEWS CRAWLER (Pages: 1..{args.pages_per_section})\n{'='*70}")

    all_article_urls = set()
    for base_url, section_paths in SECTIONS:
        print(f"\n[*] Scanning {base_url}...")
        for sp in section_paths:
            for pnum in range(1, args.pages_per_section + 1):
                links = crawl_section_page(base_url, sp, pnum, session)
                all_article_urls.update(links)
                if pnum % 10 == 0 or pnum == args.pages_per_section:
                    print(f"  {sp} (page {pnum}) -> {len(links)} links (Total found: {len(all_article_urls):,})")

    remaining_urls = [u for u in all_article_urls if u not in done_urls]
    print(f"\n[ASSAMESE NEWS] Total Unique URLs: {len(all_article_urls):,}, Remaining to scrape: {len(remaining_urls):,}")

    if not remaining_urls:
        print("[*] No new URLs to scrape.")
        return

    n_written = 0
    n_words = 0
    write_lock = Lock()
    mode = "a" if done_urls else "w"

    with open(OUT_PATH, mode, encoding="utf-8") as out_f:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(extract_article_content, u): u for u in remaining_urls}
            for idx, future in enumerate(as_completed(futures), 1):
                url, text = future.result()
                with write_lock:
                    if text:
                        out_f.write(text + "\n")
                        n_written += 1
                        n_words += len(text.split())
                    done_urls.add(url)
                    if idx % 50 == 0:
                        out_f.flush()
                        with open(CKPT_PATH, "w", encoding="utf-8") as ckpt_f:
                            json.dump({"done": list(done_urls)}, ckpt_f)
                        print(f"  [News Scraper] {idx}/{len(remaining_urls)} | {n_written} articles saved | ~{n_words:,} words", flush=True)

    with open(CKPT_PATH, "w", encoding="utf-8") as ckpt_f:
        json.dump({"done": list(done_urls)}, ckpt_f)
    print(f"\n[✓] Assamese News Scrape Complete! Wrote {n_written:,} articles (~{n_words:,} words) -> {OUT_PATH}\n")


if __name__ == "__main__":
    main()
