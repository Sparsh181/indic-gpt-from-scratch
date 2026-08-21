"""
collect_wiki_dump.py

Downloads and extracts full Wikimedia XML dumps directly -- much faster
and more complete than API scraping, since it bypasses rate limits
entirely and captures every article, not just what a rate-limited scrape
managed to catch.

Usage:
    python collect_wiki_dump.py --wiki aswiki --lang assamese
    python collect_wiki_dump.py --wiki aswikisource --lang assamese
    python collect_wiki_dump.py --wiki aswiktionary --lang assamese
    python collect_wiki_dump.py --wiki hiwikisource --lang hindi
    python collect_wiki_dump.py --wiki hiwikinews --lang hindi
    python collect_wiki_dump.py --wiki hiwikibooks --lang hindi
    python collect_wiki_dump.py --wiki hiwikiquote --lang hindi
"""
import argparse
import bz2
import os
import re
import xml.etree.ElementTree as ET

import requests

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


def download_dump(wiki, dest_path):
    url = f"https://dumps.wikimedia.org/{wiki}/latest/{wiki}-latest-pages-articles.xml.bz2"
    print(f"Downloading {url} ...")
    resp = requests.get(url, headers=HEADERS, stream=True, timeout=60)
    resp.raise_for_status()
    total = 0
    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            f.write(chunk)
            total += len(chunk)
            if total % (50 * 1024 * 1024) < 1024 * 1024:
                print(f"  ...downloaded {total / (1024*1024):.0f} MB")
    print(f"Download complete: {total / (1024*1024):.1f} MB")


def extract_dump(bz2_path, out_path, min_chars=200):
    """Stream-parse the bz2 XML dump, extract page text, strip markup."""
    ns = "{http://www.mediawiki.org/xml/export-0.11/}"
    n_written = 0
    with bz2.open(bz2_path, "rb") as compressed, open(out_path, "w", encoding="utf-8") as out_f:
        context = ET.iterparse(compressed, events=("end",))
        for event, elem in context:
            tag = elem.tag
            if tag.endswith("}page") or tag == "page":
                ns_tag = tag.split("}")[0] + "}" if "}" in tag else ""
                text_elem = elem.find(f".//{ns_tag}text")
                ns_check = elem.find(f"{ns_tag}ns")
                # ns==0 means main namespace (actual articles, not talk/category pages)
                if text_elem is not None and text_elem.text and (ns_check is None or ns_check.text == "0"):
                    cleaned = strip_wikitext(text_elem.text)
                    if len(cleaned) >= min_chars:
                        out_f.write(cleaned + "\n")
                        n_written += 1
                        if n_written % 5000 == 0:
                            out_f.flush()
                            print(f"  ...extracted {n_written:,} pages so far")
                elem.clear()  # free memory as we go -- dumps can be large
    print(f"Extraction complete: wrote {n_written:,} pages to {out_path}")


def collect(wiki, lang):
    out_dir = os.path.join(os.path.dirname(__file__), "..", lang, "raw")
    os.makedirs(out_dir, exist_ok=True)
    bz2_path = os.path.join(out_dir, f"{wiki}_dump.xml.bz2")
    out_path = os.path.join(out_dir, f"{wiki}_dump.txt")

    if not os.path.exists(bz2_path):
        download_dump(wiki, bz2_path)
    else:
        print(f"Dump already downloaded at {bz2_path}, skipping download.")

    extract_dump(bz2_path, out_path)

    # Clean up the large compressed file once extracted, to save disk
    os.remove(bz2_path)
    print(f"Removed {bz2_path} to save disk space.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wiki", required=True,
                         choices=["aswiki", "aswikisource", "aswiktionary",
                                  "aswikibooks", "aswikinews", "aswikiquote", "aswikiversity",
                                  "hiwiki", "hiwikisource", "hiwikinews", "hiwikibooks",
                                  "hiwikiquote", "hiwikiversity"])
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"])
    args = parser.parse_args()
    collect(args.wiki, args.lang)
