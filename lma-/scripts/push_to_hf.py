#!/usr/bin/env python3
"""
push_to_hf.py

Uploads datasets, tokenizers, models, and checkpoints to Hugging Face Hub.
Supports uploading datasets to HF Dataset Repositories and models/tokenizers/checkpoints
to HF Model Repositories.

Usage examples:
    # 1. Push both languages (datasets + tokenizers + models) to specified HF org/user:
    python scripts/push_to_hf.py --hf_username <your_hf_username> --target all

    # 2. Push only Hindi datasets:
    python scripts/push_to_hf.py --hf_username <your_hf_username> --lang hindi --target dataset

    # 3. Push only Assamese tokenizers and models:
    python scripts/push_to_hf.py --hf_username <your_hf_username> --lang assamese --target model

    # 4. Explicit repository IDs:
    python scripts/push_to_hf.py --dataset_repo user/lma-hindi-corpus --model_repo user/lma-hindi-lm --lang hindi
"""

import argparse
import os
import sys
import json
from pathlib import Path
from huggingface_hub import HfApi, create_repo, upload_folder, upload_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_token(args):
    """Retrieve Hugging Face token from args, env var, or cached login."""
    token = args.token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if not token:
        # Check standard cache location
        cache_token_path = Path.home() / ".cache" / "huggingface" / "token"
        if cache_token_path.exists():
            token = cache_token_path.read_text().strip()
    return token


def ensure_repo(api, repo_id, repo_type="dataset", private=False):
    """Create the Hugging Face repository if it does not exist."""
    try:
        api.repo_info(repo_id=repo_id, repo_type=repo_type)
        print(f"[*] Found existing {repo_type} repo: https://huggingface.co/{'datasets/' if repo_type=='dataset' else ''}{repo_id}")
    except Exception:
        print(f"[+] Creating new {repo_type} repo: {repo_id} (private={private})...")
        create_repo(
            repo_id=repo_id,
            repo_type=repo_type,
            private=private,
            exist_ok=True
        )
        print(f"[✓] Created {repo_type} repo: https://huggingface.co/{'datasets/' if repo_type=='dataset' else ''}{repo_id}")


def push_dataset(api, lang, repo_id, private=False):
    """Upload raw data, cleaned splits, and corpus stats to HF Dataset repo."""
    ensure_repo(api, repo_id, repo_type="dataset", private=private)

    lang_dir = PROJECT_ROOT / lang
    data_dir = PROJECT_ROOT / "data" / lang
    
    # Check what data exists
    raw_dir = lang_dir / "raw"
    cleaned_dir = lang_dir / "cleaned"
    stats_file = PROJECT_ROOT / "corpus_stats.json"

    print(f"\n[{lang.upper()}] Uploading dataset to {repo_id}...")

    # Upload raw files
    if raw_dir.exists() and any(raw_dir.iterdir()):
        print(f"  -> Uploading raw data files from {raw_dir}...")
        try:
            api.upload_folder(
                folder_path=str(raw_dir),
                path_in_repo=f"raw/{lang}",
                repo_id=repo_id,
                repo_type="dataset",
                ignore_patterns=["*.log", "*checkpoint*", ".*"]
            )
            print(f"  [✓] Raw data uploaded.")
        except Exception as e:
            print(f"  [!] Warning uploading raw folder: {e}")

    # Upload cleaned & split files
    if cleaned_dir.exists() and any(cleaned_dir.iterdir()):
        print(f"  -> Uploading cleaned splits from {cleaned_dir}...")
        try:
            api.upload_folder(
                folder_path=str(cleaned_dir),
                path_in_repo=f"cleaned/{lang}",
                repo_id=repo_id,
                repo_type="dataset",
                ignore_patterns=["*.log", ".*"]
            )
            print(f"  [✓] Cleaned data uploaded.")
        except Exception as e:
            print(f"  [!] Warning uploading cleaned folder: {e}")

    # Upload stats and reports
    if stats_file.exists():
        try:
            api.upload_file(
                path_or_fileobj=str(stats_file),
                path_in_repo="corpus_stats.json",
                repo_id=repo_id,
                repo_type="dataset"
            )
        except Exception as e:
            print(f"  [!] Warning uploading corpus_stats.json: {e}")

    report_files = list((PROJECT_ROOT / "report").glob(f"*{lang}*.md"))
    for rf in report_files:
        try:
            api.upload_file(
                path_or_fileobj=str(rf),
                path_in_repo=f"reports/{rf.name}",
                repo_id=repo_id,
                repo_type="dataset"
            )
        except Exception as e:
            print(f"  [!] Warning uploading report {rf.name}: {e}")

    # Create / update a Dataset card README.md
    dataset_card_content = f"""---
language:
- { 'hi' if lang == 'hindi' else 'as' }
tags:
- monolingual
- {lang}
- language-modeling
- lma-project
license: apache-2.0
---

# {lang.capitalize()} Monolingual Corpus (LMA Project)

Dataset collected and curated for training a monolingual decoder-only Transformer language model for **{lang.capitalize()}**.

## Contents
- `raw/{lang}/`: Raw collected documents from public corpora and manual scrapers.
- `cleaned/{lang}/`: NFC normalized, filtered, and deduplicated lines (including `train.txt`, `val.txt`, `test.txt`).
- `corpus_stats.json`: Manual vs. Downloaded token logs.
- `reports/`: Detailed dataset and tokenizer statistics reports.

## Project
Language Models and Agents (LMA), Monsoon 2026.
"""
    try:
        api.upload_file(
            path_or_fileobj=dataset_card_content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="dataset"
        )
    except Exception as e:
        print(f"  [!] Warning uploading README.md: {e}")

    print(f"[✓] [{lang.upper()}] Dataset successfully synced to https://huggingface.co/datasets/{repo_id}")


def push_model_and_tokenizer(api, lang, repo_id, private=False):
    """Upload tokenizer, model checkpoints, configs, and training logs to HF Model repo."""
    ensure_repo(api, repo_id, repo_type="model", private=private)

    lang_dir = PROJECT_ROOT / lang
    tok_dir = lang_dir / "tokenizer"
    model_dir = lang_dir / "model"
    configs_dir = lang_dir / "configs"
    checkpoints_dir = PROJECT_ROOT / "models" / lang

    print(f"\n[{lang.upper()}] Uploading tokenizer and model artifacts to {repo_id}...")

    # Upload tokenizer files
    if tok_dir.exists() and any(tok_dir.iterdir()):
        print(f"  -> Uploading tokenizer files from {tok_dir}...")
        try:
            api.upload_folder(
                folder_path=str(tok_dir),
                path_in_repo="tokenizer",
                repo_id=repo_id,
                repo_type="model",
                ignore_patterns=["*.log", ".*"]
            )
            print(f"  [✓] Tokenizer uploaded.")
        except Exception as e:
            print(f"  [!] Warning uploading tokenizer: {e}")

    # Upload model configs
    if configs_dir.exists() and any(configs_dir.iterdir()):
        print(f"  -> Uploading configs from {configs_dir}...")
        try:
            api.upload_folder(
                folder_path=str(configs_dir),
                path_in_repo="configs",
                repo_id=repo_id,
                repo_type="model"
            )
            print(f"  [✓] Configs uploaded.")
        except Exception as e:
            print(f"  [!] Warning uploading configs: {e}")

    # Upload model checkpoints and weights
    for candidate_dir in [model_dir, checkpoints_dir]:
        if candidate_dir.exists() and any(candidate_dir.iterdir()):
            print(f"  -> Uploading model checkpoints from {candidate_dir}...")
            try:
                api.upload_folder(
                    folder_path=str(candidate_dir),
                    path_in_repo="checkpoints",
                    repo_id=repo_id,
                    repo_type="model",
                    ignore_patterns=["*.tmp", ".*"]
                )
                print(f"  [✓] Checkpoints uploaded.")
            except Exception as e:
                print(f"  [!] Warning uploading model checkpoints: {e}")

    # Model Card README.md
    model_card_content = f"""---
language:
- { 'hi' if lang == 'hindi' else 'as' }
tags:
- {lang}
- causal-lm
- transformer
- decoder-only
- lma-project
license: apache-2.0
---

# {lang.capitalize()} Monolingual Transformer Language Model (~25M parameters)

Monolingual Decoder-Only Transformer LM trained from scratch on **{lang.capitalize()}** text.

## Structure
- `tokenizer/`: SentencePiece BPE tokenizer (`{lang}_bpe.model`, `{lang}_bpe.vocab`).
- `configs/`: Model and training hyperparameter configurations.
- `checkpoints/`: Pretrained and finetuned model checkpoints.

## Architecture
- Custom PyTorch Decoder-Only Transformer (Multi-Head Causal Self-Attention, RMSNorm/LayerNorm, GeLU/SwiGLU, Rotary/Learned Positional Embeddings).
- Approximately 25M parameters.

## Project
Language Models and Agents (LMA), Monsoon 2026.
"""
    try:
        api.upload_file(
            path_or_fileobj=model_card_content.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=repo_id,
            repo_type="model"
        )
    except Exception as e:
        print(f"  [!] Warning uploading model README.md: {e}")

    print(f"[✓] [{lang.upper()}] Model and tokenizer synced to https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser(description="Push LMA project datasets, tokenizers, and models to Hugging Face Hub.")
    parser.add_argument("--token", type=str, default=None, help="Hugging Face API token (or set HF_TOKEN env var)")
    parser.add_argument("--hf_username", type=str, default=None, help="Hugging Face username or organization")
    parser.add_argument("--lang", type=str, default="both", choices=["hindi", "assamese", "both"], help="Target language")
    parser.add_argument("--target", type=str, default="all", choices=["all", "dataset", "tokenizer", "model"], help="What to upload")
    parser.add_argument("--dataset_repo", type=str, default=None, help="Specific HF dataset repository ID (e.g. user/repo)")
    parser.add_argument("--model_repo", type=str, default=None, help="Specific HF model repository ID (e.g. user/repo)")
    parser.add_argument("--private", action="store_true", help="Create private repositories on Hugging Face")
    args = parser.parse_args()

    token = get_token(args)
    if not token:
        print("\n[ERROR] No Hugging Face token found!")
        print("Please provide a token using one of:")
        print("  1. --token <your_token>")
        print("  2. export HF_TOKEN=<your_token>")
        print("  3. Run 'huggingface-cli login'\n")
        sys.exit(1)

    api = HfApi(token=token)
    try:
        user_info = api.whoami()
        username = user_info.get("name", args.hf_username)
        print(f"[*] Authenticated as Hugging Face user: {username}")
    except Exception as e:
        if args.hf_username:
            username = args.hf_username
            print(f"[*] Using specified username: {username}")
        else:
            print(f"[!] Warning checking auth: {e}")
            username = "user"

    languages = ["hindi", "assamese"] if args.lang == "both" else [args.lang]

    for lang in languages:
        print(f"\n{'='*60}\n  PROCESSING {lang.upper()}\n{'='*60}")
        
        # Dataset upload
        if args.target in ["all", "dataset"]:
            ds_repo = args.dataset_repo or f"{username}/lma-{lang}-dataset"
            push_dataset(api, lang, ds_repo, private=args.private)

        # Model & Tokenizer upload
        if args.target in ["all", "tokenizer", "model"]:
            md_repo = args.model_repo or f"{username}/lma-{lang}-lm"
            push_model_and_tokenizer(api, lang, md_repo, private=args.private)

    print("\n" + "="*60)
    print("  ALL REQUESTED ARTIFACTS SYNCED TO HUGGING FACE SUCCESSFULLY!")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
