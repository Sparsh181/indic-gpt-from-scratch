#!/usr/bin/env python3
"""
train_tokenizer.py

Trains a SentencePiece tokenizer (BPE or Unigram) from scratch on the language's train split.
Utilizes multi-threading for fast training and byte_fallback for robust handling of rare characters.

Usage:
    python scripts/train_tokenizer.py --lang hindi --vocab_size 32000 --num_threads 20
    python scripts/train_tokenizer.py --lang assamese --vocab_size 16000 --num_threads 20
"""

import argparse
import os
import sys
import time
from pathlib import Path
import sentencepiece as spm


def train_tokenizer(lang, vocab_size=32000, model_type="bpe", num_threads=None, char_coverage=0.9995):
    project_root = Path(__file__).resolve().parent.parent
    train_path = project_root / lang / "cleaned" / "train.txt"
    
    if not train_path.exists():
        # Fallback to cleaned.txt if train.txt does not exist yet
        cleaned_path = project_root / lang / "cleaned" / "cleaned.txt"
        if cleaned_path.exists():
            train_path = cleaned_path
            print(f"[*] Note: Using {cleaned_path} as train input.")
        else:
            print(f"[!] Error: Training data not found at {train_path} or {cleaned_path}")
            sys.exit(1)

    out_dir = project_root / lang / "tokenizer"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(out_dir / f"{lang}_{model_type}")

    threads = num_threads or max(1, os.cpu_count() - 2)

    print(f"\n{'='*60}")
    print(f"  TRAINING TOKENIZER: {lang.upper()}")
    print(f"{'='*60}")
    print(f"  Input text:       {train_path}")
    print(f"  Vocab size:       {vocab_size:,}")
    print(f"  Model type:       {model_type}")
    print(f"  Coverage:         {char_coverage}")
    print(f"  Threads:          {threads}")
    print(f"  Output prefix:    {prefix}")

    start_time = time.time()

    spm.SentencePieceTrainer.train(
        input=str(train_path),
        model_prefix=prefix,
        vocab_size=vocab_size,
        model_type=model_type,
        character_coverage=char_coverage,
        input_sentence_size=5_000_000,
        shuffle_input_sentence=True,
        num_threads=threads,
        byte_fallback=True,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        pad_piece="<pad>",
        unk_piece="<unk>",
        bos_piece="<s>",
        eos_piece="</s>",
    )

    elapsed = time.time() - start_time
    print(f"[✓] Tokenizer trained successfully in {elapsed:.2f}s!")
    print(f"  Model saved to: {prefix}.model")
    print(f"  Vocab saved to: {prefix}.vocab\n")

    # Quick evaluation
    sp = spm.SentencePieceProcessor()
    sp.load(f"{prefix}.model")
    test_sample = "नमस्ते दुनिया! यह एक परीक्षण वाक्य है।" if lang == "hindi" else "নমস্কাৰ পৃথিৱী! এইটো এটা পৰীক্ষামূলক বাক্য।"
    tokens = sp.encode_as_pieces(test_sample)
    ids = sp.encode_as_ids(test_sample)
    print("  Sample Tokenization:")
    print(f"  Text:   {test_sample}")
    print(f"  Pieces: {tokens}")
    print(f"  IDs:    {ids}\n")


def main():
    parser = argparse.ArgumentParser(description="Train SentencePiece tokenizer from scratch.")
    parser.add_argument("--lang", required=True, choices=["hindi", "assamese"], help="Target language")
    parser.add_argument("--vocab_size", type=int, default=None, help="Vocabulary size (default: 32000 for Hindi, 16000 for Assamese)")
    parser.add_argument("--model_type", default="bpe", choices=["bpe", "unigram"], help="Tokenizer algorithm")
    parser.add_argument("--num_threads", type=int, default=None, help="Number of CPU threads")
    parser.add_argument("--char_coverage", type=float, default=0.9995, help="Character coverage")
    args = parser.parse_args()

    vocab_size = args.vocab_size
    if vocab_size is None:
        vocab_size = 32000 if args.lang == "hindi" else 16000

    train_tokenizer(args.lang, vocab_size, args.model_type, args.num_threads, args.char_coverage)


if __name__ == "__main__":
    main()
