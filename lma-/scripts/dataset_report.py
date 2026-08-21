#!/usr/bin/env python3
"""
dataset_report.py

Generates detailed Phase 1 Dataset Reports for Hindi and Assamese.
Combines raw file counts, manual vs downloaded breakdown, split line/word counts,
and cleaning steps into markdown reports under report/.

Usage:
    python scripts/dataset_report.py --lang hindi
    python scripts/dataset_report.py --lang assamese
"""

import argparse
import glob
import json
import os
from pathlib import Path


def line_and_word_count(path, sp=None):
    if not os.path.exists(path):
        return 0, 0, 0
    lines, words, tokens = 0, 0, 0
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        batch = []
        for line in f:
            lines += 1
            words += len(line.split())
            if sp is not None:
                batch.append(line)
                if len(batch) >= 100000:
                    encoded = sp.encode(batch, out_type=int)
                    tokens += sum(len(ids) for ids in encoded)
                    batch = []
        if sp is not None and batch:
            encoded = sp.encode(batch, out_type=int)
            tokens += sum(len(ids) for ids in encoded)
    return lines, words, tokens


def generate_dataset_report(lang):
    project_root = Path(__file__).resolve().parent.parent
    stats_path = project_root / "corpus_stats.json"
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"phase1_dataset_stats_{lang}.md"

    # Try loading tokenizer if available
    sp = None
    model_path = project_root / lang / "tokenizer" / f"{lang}_bpe.model"
    if model_path.exists():
        try:
            import sentencepiece as spm
            sp = spm.SentencePieceProcessor(model_file=str(model_path))
        except Exception:
            sp = None

    stats = {}
    if stats_path.exists():
        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)

    lang_stats = stats.get(lang, {"entries": [], "totals": {"manual": 0, "downloaded": 0}})
    totals = lang_stats["totals"]
    total_tokens = totals["manual"] + totals["downloaded"]
    pct_manual = 100 * totals["manual"] / total_tokens if total_tokens else 0

    # Splits count
    train_lines, train_words, train_tokens = line_and_word_count(project_root / lang / "cleaned" / "train.txt", sp)
    val_lines, val_words, val_tokens = line_and_word_count(project_root / lang / "cleaned" / "val.txt", sp)
    test_lines, test_words, test_tokens = line_and_word_count(project_root / lang / "cleaned" / "test.txt", sp)
    cleaned_lines = train_lines + val_lines + test_lines
    cleaned_words = train_words + val_words + test_words
    cleaned_tokens = train_tokens + val_tokens + test_tokens

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Phase 1 Dataset Statistics Report: {lang.capitalize()}\n\n")
        f.write(f"## 1. Overview\n")
        f.write(f"- **Language:** {lang.capitalize()}\n")
        f.write(f"- **Target Corpus Size:** ~500M tokens\n")
        f.write(f"- **Manual Requirement:** $\\ge 20\\%$\n")
        f.write(f"- **Total Raw Words:** {total_tokens:,}\n")
        f.write(f"- **Raw Manual Share:** {pct_manual:.2f}%\n")
        if cleaned_tokens > 0:
            f.write(f"- **Total Cleaned Subword Tokens:** {cleaned_tokens:,} (Train: {train_tokens:,})\n")
        f.write("\n")

        f.write(f"## 2. Corpus Sources & Composition\n\n")
        f.write(f"| Source Name | Category | Tokens (Whitespace) | Status / Logged At |\n")
        f.write(f"|---|---|---|---|\n")
        for e in lang_stats.get("entries", []):
            f.write(f"| `{e['source']}` | **{e['kind'].capitalize()}** | {e['tokens_whitespace']:,} | {e.get('logged_at', 'N/A')} |\n")

        f.write(f"\n### Summary Table\n\n")
        f.write(f"| Category | Token Count | Percentage |\n")
        f.write(f"|---|---|---|\n")
        f.write(f"| **Manual Collection** | {totals['manual']:,} | {pct_manual:.2f}% |\n")
        f.write(f"| **Downloaded Public Corpora** | {totals['downloaded']:,} | {100-pct_manual:.2f}% |\n")
        f.write(f"| **Total** | {total_tokens:,} | 100.00% |\n\n")

        f.write(f"## 3. Dataset Splits (Cleaned Corpus)\n\n")
        if sp is not None and cleaned_tokens > 0:
            f.write(f"| Split | Lines | Words | Subword Tokens | Split Share |\n")
            f.write(f"|---|---|---|---|---|\n")
            f.write(f"| Train | {train_lines:,} | {train_words:,} | {train_tokens:,} | {100*train_lines/cleaned_lines:.1f}% |\n")
            f.write(f"| Validation | {val_lines:,} | {val_words:,} | {val_tokens:,} | {100*val_lines/cleaned_lines:.1f}% |\n")
            f.write(f"| Test | {test_lines:,} | {test_words:,} | {test_tokens:,} | {100*test_lines/cleaned_lines:.1f}% |\n")
            f.write(f"| **Total Cleaned** | **{cleaned_lines:,}** | **{cleaned_words:,}** | **{cleaned_tokens:,}** | **100.0%** |\n")
        else:
            f.write(f"| Split | Lines | Words | Split Share |\n")
            f.write(f"|---|---|---|---|\n")
            if cleaned_lines > 0:
                f.write(f"| Train | {train_lines:,} | {train_words:,} | {100*train_lines/cleaned_lines:.1f}% |\n")
                f.write(f"| Validation | {val_lines:,} | {val_words:,} | {100*val_lines/cleaned_lines:.1f}% |\n")
                f.write(f"| Test | {test_lines:,} | {test_words:,} | {100*test_lines/cleaned_lines:.1f}% |\n")
                f.write(f"| **Total Cleaned** | **{cleaned_lines:,}** | **{cleaned_words:,}** | **100.0%** |\n")
            else:
                f.write(f"| Train | Not generated | - | - |\n")
                f.write(f"| Validation | Not generated | - | - |\n")
                f.write(f"| Test | Not generated | - | - |\n")

        f.write(f"\n## 4. Preprocessing & Cleaning Steps\n\n")
        f.write(f"1. **Unicode NFC Normalization:** Standardizes combined characters and diacritics via `unicodedata.normalize('NFC')` and `ftfy.fix_text`.\n")
        f.write(f"2. **Whitespace Normalization:** Collapses tabs, consecutive spaces, and line breaks into standard single spaces.\n")
        f.write(f"3. **Minimum Length Filtering:** Removes lines with fewer than 5 characters to eliminate noise.\n")
        f.write(f"4. **Script Ratio Filtering:** Enforces that $\\ge 40\\%$ of alphabetic characters belong to the target script ({'Devanagari' if lang=='hindi' else 'Bengali-Assamese'}).\n")
        f.write(f"5. **Fast Deduplication:** Hash-based deduplication (`xxhash`/`MD5`) to eliminate duplicate lines.\n")

    print(f"[{lang.upper()}] Dataset report written to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate dataset statistics report.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"], help="Target language")
    args = parser.parse_args()

    generate_dataset_report(args.lang)


if __name__ == "__main__":
    main()
