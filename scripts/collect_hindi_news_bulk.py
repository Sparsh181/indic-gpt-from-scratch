"""
collect_hindi_news_bulk.py

Bulk manual collection from Amar Ujala's RSS feeds, PARALLELIZED with a
thread pool -- single-threaded scraping was too slow to hit meaningful
manual-token volume in the time available. Uses ~90 feeds (states + major
cities + categories) for real breadth.
"""
import os
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from html.parser import HTMLParser
from threading import Lock

import requests

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "hindi", "raw")
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PATH = os.path.join(OUT_DIR, "hi_news_bulk.txt")
CHECKPOINT_PATH = os.path.join(OUT_DIR, "hi_news_bulk_checkpoint.txt")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (LMA-CourseProject/1.0; educational use; contact: your_email@example.com)"
}

BASE = "https://www.amarujala.com/rss/"
STATE_FEEDS = [
    "uttar-pradesh", "uttarakhand", "gujarat", "chhattisgarh", "jammu-and-kashmir",
    "jharkhand", "delhi", "punjab", "west-bengal", "bihar", "madhya-pradesh",
    "maharashtra", "rajasthan", "haryana", "himachal-pradesh",
]
CITY_FEEDS = [
    "lucknow", "kanpur", "agra", "varanasi", "meerut", "allahabad", "gorakhpur",
    "bareilly", "moradabad", "jaipur", "jodhpur", "udaipur", "kota", "bikaner",
    "patna", "gaya", "bhagalpur", "muzaffarpur", "ranchi", "bhopal", "indore",
    "gwalior", "jabalpur", "ujjain", "chandigarh", "amritsar", "jalandhar",
    "ludhiana", "dehradun", "haridwar", "roorkee", "shimla", "kangra", "raipur",
    "bilaspur-chhattisgarh", "durg-bhilai", "srinagar", "jammu", "noida",
    "ghaziabad", "gurgaon", "faridabad", "kolkata", "ambala", "karnal",
    "hisar", "rohtak", "sonipat", "panipat",
]
CATEGORY_FEEDS = ["editors-pick", "breaking-news", "gen-z", "utility", "real-estate"]

FEEDS = [BASE + slug + ".xml" for slug in STATE_FEEDS + CITY_FEEDS + CATEGORY_FEEDS]

# Additional verified feeds from other major Hindi outlets
OTHER_FEEDS = [
    "https://rss.jagran.com/rss/news/national.xml",
    "https://rss.jagran.com/rss/news/sports.xml",
    "https://feed.livehindustan.com/rss/3127",
    "https://feed.livehindustan.com/rss/889882",
    "https://www.khaskhabar.com/rss-feeds/news-feed.php",
    "https://www.khaskhabar.com/rss-feeds/sports-feed.php",
    "https://www.khaskhabar.com/rss-feeds/bollywood-feed.php",
    "https://www.khaskhabar.com/rss-feeds/lifestyle-feed.php",
]
FEEDS = FEEDS + OTHER_FEEDS

N_WORKERS = 15
PAUSE_BETWEEN_REQUESTS = 0.3  # per-worker pause, so effective rate is N_WORKERS / PAUSE

session = requests.Session()
session.headers.update(HEADERS)

write_lock = Lock()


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


def get_links_from_rss(feed_url):
    resp = fetch(feed_url)
    if resp is None:
        return []
    try:
        root = ET.fromstring(resp.content)
    except ET.ParseError:
        return []
    return [item.find("link").text.strip() for item in root.iter("item")
            if item.find("link") is not None and item.find("link").text]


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
    print(f"Fetching {len(FEEDS)} RSS feeds...")
    all_links = []
    for feed in FEEDS:
        links = get_links_from_rss(feed)
        all_links.extend(links)
    all_links = list(dict.fromkeys(all_links))
    print(f"Total unique article links: {len(all_links)}")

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
                if i % 100 == 0:
                    out_f.flush()
                    ckpt_f.flush()
                    print(f"{i}/{len(remaining)} processed, {n_written} kept")

    out_f.close()
    ckpt_f.close()
    print(f"Done. Wrote {n_written:,} new articles to {OUT_PATH}")


if __name__ == "__main__":
    collect()
