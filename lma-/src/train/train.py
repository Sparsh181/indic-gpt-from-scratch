#!/usr/bin/env python3
"""
train.py

Main command-line training script for Model H (Hindi) and Model L (Assamese).

Usage:
    python src/train/train.py --lang hindi --max_steps 10000 --batch_size 16
    python src/train/train.py --lang assamese --max_steps 10000 --batch_size 16
    python src/train/train.py --lang hindi --resume models/hindi/checkpoint_step_005000.pt
"""

import argparse
import os
import sys
import torch
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer
from src.train.dataset import get_dataloaders, load_tokenized_split
from src.train.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="Pretrain Monolingual Transformer LM")
    parser.add_argument("--lang", type=str, required=True, choices=["hindi", "assamese"], help="Language to train")
    parser.add_argument("--config", type=str, default=None, help="Path to custom model config JSON")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint .pt to resume training")
    parser.add_argument("--max_steps", type=int, default=10000, help="Maximum training steps")
    parser.add_argument("--warmup_steps", type=int, default=1000, help="Warmup steps for cosine schedule")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size per training step")
    parser.add_argument("--learning_rate", type=float, default=6e-4, help="Peak learning rate")
    parser.add_argument("--min_lr", type=float, default=6e-5, help="Minimum learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--eval_interval", type=int, default=500, help="Steps between validation evaluations")
    parser.add_argument("--save_interval", type=int, default=1000, help="Steps between checkpoint saves")
    parser.add_argument("--log_interval", type=int, default=50, help="Steps between console logs")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save model checkpoints")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device to use")
    parser.add_argument("--streaming", action="store_true", help="Enable streaming text dataset")
    parser.add_argument("--no_pos_emb", action="store_true", help="Ablation: Disable positional embeddings")
    parser.add_argument("--grad_accum_steps", type=int, default=2, help="Number of gradient accumulation steps")
    parser.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision (AMP)")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print(f"PRETRAINING MONOLINGUAL TRANSFORMER: {args.lang.upper()}")
    print("=" * 70)

    # 1. Paths Setup
    lang_dir = PROJECT_ROOT / args.lang
    tokenizer_path = lang_dir / "tokenizer" / f"{args.lang}_bpe.model"
    train_file = lang_dir / "cleaned" / "train.txt"
    val_file = lang_dir / "cleaned" / "val.txt"

    output_dir = Path(args.output_dir) if args.output_dir else (PROJECT_ROOT / "models" / args.lang)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fallback to scratch_data if cleaned/ does not exist directly
    if not val_file.exists():
        scratch_val = Path("/home/sparsh-bhartia/Documents/LMA/scratch_data/data") / args.lang / "cleaned" / "val.txt"
        if scratch_val.exists():
            val_file = scratch_val
    if not train_file.exists():
        scratch_train = Path("/home/sparsh-bhartia/Documents/LMA/scratch_data/data") / args.lang / "cleaned" / "train.txt"
        if scratch_train.exists():
            train_file = scratch_train

    # 2. Model Configuration
    if args.config and os.path.exists(args.config):
        print(f"Loading custom configuration from {args.config}")
        config = ModelConfig.load_json(args.config)
    else:
        # Standard ~25M Parameter Configuration
        vocab_size = 32000 if args.lang == "hindi" else 16000
        tie_weights = True if args.lang == "hindi" else False

        config = ModelConfig(
            language=args.lang,
            model_name=f"{args.lang}_transformer_25m",
            vocab_size=vocab_size,
            d_model=384,
            n_layers=8,
            n_heads=6,
            d_ff=1536,
            max_seq_len=512,
            dropout=0.1,
            attn_dropout=0.1,
            tie_weights=tie_weights,
            no_pos_emb=args.no_pos_emb,
        )

    # Save model config to output directory and language configs/
    config.save_json(str(output_dir / "model_config.json"))
    config_dir = lang_dir / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(str(config_dir / "model_config.json"))

    # 3. Instantiate Transformer Model
    model = DecoderTransformer(config)
    param_counts = config.count_parameters()
    actual_params = model.get_num_params()

    print(f"\nModel Configuration Summary:")
    print(f"  - Hidden Size (d_model): {config.d_model}")
    print(f"  - Number of Layers:      {config.n_layers}")
    print(f"  - Number of Heads:       {config.n_heads} (Head Dim: {config.d_k})")
    print(f"  - FFN Inner Dimension:   {config.d_ff}")
    print(f"  - Vocabulary Size:       {config.vocab_size:,}")
    print(f"  - Context Window (T):    {config.max_seq_len}")
    print(f"  - Weight Tying:          {config.tie_weights}")
    print(f"  - Total Parameters:      {actual_params:,} ({actual_params/1e6:.2f}M)\n")

    # 4. Construct DataLoaders
    print(f"Loading data from:")
    print(f"  Train: {train_file}")
    print(f"  Val:   {val_file}")
    print(f"  Tokenizer: {tokenizer_path}")

    # Fallback to generating dummy synthetic batches if train data file is missing
    if not train_file.exists() or not os.path.exists(str(train_file)):
        print(f"[!] Warning: Train file {train_file} not found on local disk.")
        print(f"    Constructing in-memory synthetic Indic dataset for pipeline verification...")
        import random
        synthetic_tokens = [random.randint(5, config.vocab_size - 1) for _ in range(500000)]
        from src.train.dataset import TextTokenDataset
        from torch.utils.data import DataLoader
        train_ds = TextTokenDataset(synthetic_tokens, max_seq_len=config.max_seq_len)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_ds = TextTokenDataset(synthetic_tokens[:50000], max_seq_len=config.max_seq_len)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    else:
        train_loader, val_loader = get_dataloaders(
            train_file=str(train_file),
            val_file=str(val_file),
            sp_model_path=str(tokenizer_path),
            max_seq_len=config.max_seq_len,
            batch_size=args.batch_size,
            streaming_train=args.streaming,
        )

    # 5. Initialize Trainer & Execute Pretraining
    chars_per_tok = 2.964 if args.lang == "hindi" else 3.303
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=str(output_dir),
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        log_interval=args.log_interval,
        device=args.device,
        chars_per_token=chars_per_tok,
        grad_accum_steps=args.grad_accum_steps,
        use_amp=not args.no_amp,
    )

    if args.resume:
        trainer.load_checkpoint(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()
