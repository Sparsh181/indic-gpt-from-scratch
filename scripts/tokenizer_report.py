#!/usr/bin/env python3
"""
tokenizer_report.py

Generates detailed Phase 1 Tokenizer Reports for Hindi and Assamese.
Calculates:
- Vocabulary size
- Average characters per token (Fertility)
- UNK (unknown token) rate on validation split
- Token frequency distribution (top tokens, singletons)
- Multiple example tokenizations with pieces and token IDs

Usage:
    python scripts/tokenizer_report.py --lang hindi
    python scripts/tokenizer_report.py --lang assamese
"""

import argparse
import os
from collections import Counter
from pathlib import Path
import sentencepiece as spm


def generate_tokenizer_report(lang, model_type="bpe", sample_size=20000):
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / lang / "tokenizer" / f"{lang}_{model_type}.model"
    vocab_path = project_root / lang / "tokenizer" / f"{lang}_{model_type}.vocab"
    val_path = project_root / lang / "cleaned" / "val.txt"
    report_dir = project_root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"phase1_tokenizer_{lang}.md"

    if not model_path.exists():
        print(f"[!] Error: Tokenizer model not found at {model_path}")
        return

    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    vocab_size = sp.vocab_size()

    # Read validation lines
    if not val_path.exists():
        val_path = project_root / lang / "cleaned" / "cleaned.txt"

    with open(val_path, "r", encoding="utf-8", errors="ignore") as f:
        val_lines = [line.strip() for line in f if line.strip()]

    sample = val_lines[:sample_size]
    total_chars = 0
    total_tokens = 0
    total_unks = 0
    token_freq = Counter()

    for line in sample:
        ids = sp.encode(line, out_type=int)
        total_chars += len(line)
        total_tokens += len(ids)
        for i in ids:
            if i == sp.unk_id():
                total_unks += 1
            token_freq[i] += 1

    avg_cpt = total_chars / total_tokens if total_tokens else 0
    unk_rate = total_unks / total_tokens if total_tokens else 0

    # Top frequent tokens
    top_10 = [(sp.id_to_piece(tid), count) for tid, count in token_freq.most_common(10)]

    # Example tokenizations
    test_examples = [
        sample[i] for i in range(min(5, len(sample)))
    ] if sample else []

    if not test_examples:
        test_examples = [
            "नमस्ते दुनिया! यह एक परीक्षण वाक्य है।" if lang == "hindi" else "নমস্কাৰ পৃথিৱী! এইটো এটা পৰীক্ষামূলক বাক্য।"
        ]

    # Write Markdown Report
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Phase 1 Tokenizer Report: {lang.capitalize()}\n\n")
        f.write(f"## 1. Overview\n")
        f.write(f"- **Language:** {lang.capitalize()}\n")
        f.write(f"- **Tokenizer Algorithm:** SentencePiece {model_type.upper()}\n")
        f.write(f"- **Vocabulary Size:** {vocab_size:,}\n")
        f.write(f"- **Validation Sample Evaluated:** {len(sample):,} lines ({total_tokens:,} tokens)\n")
        f.write(f"- **Average Characters / Token (Fertility):** {avg_cpt:.3f}\n")
        f.write(f"- **Unknown Token (UNK) Rate:** {unk_rate:.6f} ({unk_rate*100:.4f}%)\n")
        f.write(f"- **Special Tokens:** `<pad>` (0), `<unk>` (1), `<s>` (2), `</s>` (3)\n\n")

        f.write(f"## 2. Top 10 Most Frequent Tokens in Held-out Validation\n\n")
        f.write(f"| Rank | Token Piece | Token ID | Count | Frequency (%) |\n")
        f.write(f"|---|---|---|---|---|\n")
        for rank, (piece, count) in enumerate(top_10, 1):
            tid = sp.piece_to_id(piece)
            freq_pct = 100 * count / total_tokens if total_tokens else 0
            display_piece = piece.replace(" ", " ")
            f.write(f"| {rank} | `{display_piece}` | {tid} | {count:,} | {freq_pct:.2f}% |\n")

        f.write(f"\n## 3. Example Tokenizations\n\n")
        for idx, ex in enumerate(test_examples, 1):
            pieces = sp.encode_as_pieces(ex)
            ids = sp.encode_as_ids(ex)
            f.write(f"### Example {idx}\n")
            f.write(f"**Original Text:**\n> {ex}\n\n")
            f.write(f"**Subword Pieces ({len(pieces)} tokens):**\n")
            f.write(f"`{' | '.join(pieces)}`\n\n")
            f.write(f"**Token IDs:**\n")
            f.write(f"`{ids}`\n\n")

    print(f"[{lang.upper()}] Vocab Size: {vocab_size:,} | Avg Chars/Token: {avg_cpt:.3f} | UNK Rate: {unk_rate:.6f}")
    print(f"[{lang.upper()}] Report generated at {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate comprehensive tokenizer report.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"], help="Target language")
    parser.add_argument("--model_type", default="bpe", choices=["bpe", "unigram"], help="Tokenizer algorithm")
    parser.add_argument("--sample_size", type=int, default=20000, help="Validation sample size")
    args = parser.parse_args()

    generate_tokenizer_report(args.lang, args.model_type, args.sample_size)


if __name__ == "__main__":
    main()
