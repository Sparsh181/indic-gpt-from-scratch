"""
stats_tracker.py

Tracks running token counts (manual vs. downloaded) per language.

Usage:
    python stats_tracker.py add --lang hindi --source wikipedia --kind downloaded --file ../hindi/raw/wikipedia_hi.txt
    python stats_tracker.py report --lang hindi
"""
import argparse
import json
import os
from datetime import datetime, timezone

STATS_PATH = os.path.join(os.path.dirname(__file__), "..", "corpus_stats.json")


def load_stats():
    if os.path.exists(STATS_PATH):
        with open(STATS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_stats(stats):
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)


def count_tokens_whitespace(path):
    total = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            total += len(line.split())
    return total


def add_entry(lang, source, kind, path):
    assert kind in ("manual", "downloaded")
    n_tokens = count_tokens_whitespace(path)

    stats = load_stats()
    stats.setdefault(lang, {"entries": [], "totals": {"manual": 0, "downloaded": 0}})
    stats[lang]["entries"].append({
        "source": source, "kind": kind, "file": path,
        "tokens_whitespace": n_tokens,
        "logged_at": datetime.now(timezone.utc).isoformat(),
    })
    stats[lang]["totals"][kind] += n_tokens
    save_stats(stats)

    total = stats[lang]["totals"]["manual"] + stats[lang]["totals"]["downloaded"]
    pct_manual = 100 * stats[lang]["totals"]["manual"] / total if total else 0
    print(f"[{lang}] +{n_tokens:,} tokens ({kind}, source={source})")
    print(f"[{lang}] running total: {total:,} tokens | manual share: {pct_manual:.1f}%")


def report(lang):
    stats = load_stats()
    if lang not in stats:
        print(f"No entries for '{lang}' yet.")
        return
    totals = stats[lang]["totals"]
    total = totals["manual"] + totals["downloaded"]
    pct_manual = 100 * totals["manual"] / total if total else 0
    print(f"=== {lang} ===")
    print(f"Manual tokens:     {totals['manual']:,}")
    print(f"Downloaded tokens: {totals['downloaded']:,}")
    print(f"Total tokens:      {total:,}")
    print(f"Manual share:      {pct_manual:.1f}%  (target: >= 20%)")
    print(f"Entries logged:    {len(stats[lang]['entries'])}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_add = sub.add_parser("add")
    p_add.add_argument("--lang", required=True, choices=["hindi", "assamese"])
    p_add.add_argument("--source", required=True)
    p_add.add_argument("--kind", required=True, choices=["manual", "downloaded"])
    p_add.add_argument("--file", required=True)

    p_report = sub.add_parser("report")
    p_report.add_argument("--lang", required=True, choices=["hindi", "assamese"])

    args = parser.parse_args()
    if args.cmd == "add":
        add_entry(args.lang, args.source, args.kind, args.file)
    elif args.cmd == "report":
        report(args.lang)
