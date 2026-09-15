#!/usr/bin/env python3
"""
run_finetune_reasoning.py

Reasoning Finetuning Runner for:
- Model H (Hindi)
- Model L (Assamese)

Loads pretrained checkpoint from Phase 2 (best_model.pt),
finetunes with AdamW and cosine schedule on native reasoning tasks,
and saves resume-capable finetuned checkpoints with complete training logs.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
import sentencepiece as spm

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer
from src.reasoning.dataset import get_reasoning_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune Monolingual Transformer on Reasoning Tasks")
    parser.add_argument("--lang", type=str, required=True, choices=["hindi", "assamese"], help="Language to finetune")
    parser.add_argument("--pretrained_checkpoint", type=str, default=None, help="Path to pretrained best_model.pt")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save finetuned checkpoints")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1.5e-4, help="Peak learning rate for finetuning")
    parser.add_argument("--min_lr", type=float, default=1.5e-5, help="Minimum learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="Weight decay")
    parser.add_argument("--max_steps", type=int, default=600, help="Total finetuning steps")
    parser.add_argument("--warmup_steps", type=int, default=50, help="Warmup steps")
    parser.add_argument("--eval_interval", type=int, default=50, help="Steps between evaluations")
    parser.add_argument("--save_interval", type=int, default=100, help="Steps between checkpoint saves")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    return parser.parse_args()


def get_cosine_schedule(optimizer, warmup_steps: int, max_steps: int, min_lr_ratio: float = 0.1):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
    return LambdaLR(optimizer, lr_lambda)


def evaluate_reasoning_validation(
    model: DecoderTransformer,
    val_loader,
    device: str,
    sp: spm.SentencePieceProcessor,
    max_eval_batches: int = 25,
) -> Tuple[float, float]:
    """
    Computes validation cross-entropy loss and greedy exact-match accuracy on a subset.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct_matches = 0
    total_evaluated = 0

    eos_id = sp.eos_id() if sp.eos_id() >= 0 else 3

    with torch.no_grad():
        for b_idx, batch in enumerate(val_loader):
            if b_idx >= max_eval_batches:
                break
            x = batch["input_ids"].to(device)
            y = batch["target_labels"].to(device)

            out = model(x, targets=y)
            loss = out["loss"]
            n_tok = (y != -100).sum().item()
            if n_tok > 0:
                total_loss += loss.item() * n_tok
                total_tokens += n_tok

            # Evaluate exact-match accuracy on first few samples in batch
            for p_text, tgt_text in zip(batch["prompts"][:4], batch["targets"][:4]):
                p_ids = sp.encode_as_ids(p_text)
                inp = torch.tensor([p_ids], dtype=torch.long, device=device)
                gen_ids = model.generate(inp, max_new_tokens=8, temperature=0.0)[0].tolist()
                pred_ids = gen_ids[len(p_ids):]
                # Stop at EOS if present
                if eos_id in pred_ids:
                    pred_ids = pred_ids[: pred_ids.index(eos_id)]
                pred_str = sp.decode_ids(pred_ids).strip()
                # Clean punctuation
                pred_str = pred_str.replace("।", "").replace(".", "").strip()
                target_clean = tgt_text.strip()
                if pred_str == target_clean:
                    correct_matches += 1
                total_evaluated += 1

    avg_loss = total_loss / max(1, total_tokens)
    accuracy = (correct_matches / max(1, total_evaluated)) * 100.0
    return avg_loss, accuracy


def main():
    args = parse_args()
    print("=" * 70)
    print(f"REASONING FINETUNING: {args.lang.upper()} ({args.device.upper()})")
    print("=" * 70)

    # 1. Setup Paths
    lang_dir = PROJECT_ROOT / args.lang
    sp_path = lang_dir / "tokenizer" / f"{args.lang}_bpe.model"
    if not sp_path.exists():
        sp_path = PROJECT_ROOT / "tokenizers" / args.lang / f"{args.lang}_bpe.model"

    output_dir = Path(args.output_dir) if args.output_dir else (PROJECT_ROOT / "models" / args.lang)
    output_dir.mkdir(parents=True, exist_ok=True)

    default_pretrained = output_dir / "best_model.pt"
    pretrained_path = Path(args.pretrained_checkpoint) if args.pretrained_checkpoint else default_pretrained

    if not pretrained_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found at: {pretrained_path}")

    # 2. Load Config & Model
    print(f"Loading pretrained weights from: {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location="cpu", weights_only=False)

    if "config" in checkpoint and checkpoint["config"] is not None:
        cfg_dict = checkpoint["config"]
        if isinstance(cfg_dict, dict):
            config = ModelConfig(**cfg_dict)
        else:
            config = cfg_dict
    else:
        cfg_file = lang_dir / "configs" / "model_config.json"
        config = ModelConfig.load_json(str(cfg_file))

    model = DecoderTransformer(config)
    state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(args.device)
    print(f"Loaded {model.get_num_params():,} parameter model successfully.")

    # 3. Setup Tokenizer & Dataloaders
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    train_loader, val_loader, test_loader = get_reasoning_dataloaders(
        lang=args.lang,
        sp_model_path=str(sp_path),
        batch_size=args.batch_size,
        max_seq_len=256,
        data_dir=str(lang_dir / "reasoning"),
    )
    print(f"Loaded Reasoning Splits: Train={len(train_loader.dataset):,}, Val={len(val_loader.dataset):,}, Test={len(test_loader.dataset):,}")

    # 4. Setup Optimizer & Scheduler
    # Separate parameters into decay and no_decay
    decay_params = []
    nodecay_params = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)

    optim_groups = [
        {"params": decay_params, "weight_decay": args.weight_decay},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    optimizer = AdamW(optim_groups, lr=args.learning_rate, betas=(0.9, 0.95), eps=1e-8)
    min_ratio = args.min_lr / args.learning_rate
    scheduler = get_cosine_schedule(optimizer, args.warmup_steps, args.max_steps, min_lr_ratio=min_ratio)

    # 5. Training Loop Setup
    log_csv = output_dir / "finetune_training_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "train_loss", "val_loss", "val_accuracy", "learning_rate", "elapsed_sec"])

    best_val_loss = float("inf")
    best_val_acc = 0.0
    train_iter = iter(train_loader)
    start_time = time.time()

    print("\nBeginning reasoning finetuning...")
    print(f"{'Step':<8} | {'Train Loss':<12} | {'Val Loss':<10} | {'Val Acc (%)':<12} | {'LR':<10} | {'Time (s)':<8}")
    print("-" * 75)

    for step in range(1, args.max_steps + 1):
        model.train()
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        x = batch["input_ids"].to(args.device)
        y = batch["target_labels"].to(args.device)

        optimizer.zero_grad()
        out = model(x, targets=y)
        loss = out["loss"]
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # Evaluation & Checkpointing
        if step % args.eval_interval == 0 or step == args.max_steps:
            val_loss, val_acc = evaluate_reasoning_validation(model, val_loader, args.device, sp)
            cur_lr = scheduler.get_last_lr()[0]
            elapsed = time.time() - start_time

            print(f"{step:<8} | {loss.item():<12.4f} | {val_loss:<10.4f} | {val_acc:<12.2f} | {cur_lr:<10.2e} | {elapsed:<8.1f}")

            # Append to log CSV
            with open(log_csv, "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([step, round(loss.item(), 4), round(val_loss, 4), round(val_acc, 2), f"{cur_lr:.2e}", round(elapsed, 1)])

            # Save best checkpoint
            if val_loss < best_val_loss or val_acc > best_val_acc:
                best_val_loss = min(best_val_loss, val_loss)
                best_val_acc = max(best_val_acc, val_acc)
                best_ckpt_path = output_dir / "best_finetuned_model.pt"
                torch.save({
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                    "config": config.to_dict(),
                    "language": args.lang,
                }, str(best_ckpt_path))

        if step % args.save_interval == 0 or step == args.max_steps:
            latest_ckpt_path = output_dir / "latest_finetuned_checkpoint.pt"
            torch.save({
                "step": step,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "step": step,
                "config": config.to_dict(),
                "language": args.lang,
            }, str(latest_ckpt_path))

    # Save summary metrics
    metrics_summary = {
        "language": args.lang,
        "max_steps": args.max_steps,
        "best_val_loss": round(best_val_loss, 4),
        "best_val_accuracy": round(best_val_acc, 2),
        "total_time_seconds": round(time.time() - start_time, 2),
        "best_checkpoint": str(output_dir / "best_finetuned_model.pt"),
    }
    with open(output_dir / "finetune_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_summary, f, indent=2)

    print("-" * 75)
    print(f"[SUCCESS] Finetuning completed for {args.lang.upper()}! Best Val Acc: {best_val_acc:.2f}%, Best Val Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {output_dir}")


if __name__ == "__main__":
    main()
