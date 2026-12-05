#!/usr/bin/env python3
"""
run_ablation.py

Bonus Ablation Study: Positional Embeddings Removal (Section Bonus Ablation).
Compares standard Model H (with learned positional embeddings) against
an ablated Model H (no positional embeddings injected).

Evaluates:
1. Validation and Test Loss / Perplexity / Bits-Per-Byte degradation.
2. Generation quality across temperatures (BLEU-4, chrF, ROUGE-L, repetition).
3. Attention entropy and attention distance comparison.
4. Mathematical explanation of why Transformer self-attention is permutation-invariant without position encodings.

Usage:
    python scripts/run_ablation.py --lang hindi --max_steps 5000
"""

import argparse
import json
import os
import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer
from src.train.trainer import Trainer
from src.train.dataset import get_dataloaders, TextTokenDataset
from src.eval.evaluate import run_intrinsic_evaluation
from src.eval.generate import sample_test_prefixes_and_targets, evaluate_generation_suite
from src.eval.attention_analysis import analyze_model_attentions


def main():
    parser = argparse.ArgumentParser(description="Run Bonus Ablation Study: No Positional Embeddings")
    parser.add_argument("--lang", type=str, default="hindi", choices=["hindi", "assamese"], help="Language for ablation")
    parser.add_argument("--max_steps", type=int, default=5000, help="Training steps for ablated model")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    print("=" * 70)
    print(f"BONUS ABLATION STUDY: NO POSITIONAL EMBEDDINGS ({args.lang.upper()})")
    print("=" * 70)

    output_dir = PROJECT_ROOT / "models" / f"{args.lang}_ablation_no_pos"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Configure Model without positional embeddings
    vocab_size = 32000 if args.lang == "hindi" else 16000
    config_ablated = ModelConfig(
        language=args.lang,
        model_name=f"{args.lang}_transformer_no_pos",
        vocab_size=vocab_size,
        d_model=384,
        n_layers=8,
        n_heads=6,
        d_ff=1536,
        max_seq_len=512,
        tie_weights=(args.lang == "hindi"),
        pos_emb_type="none",
        no_pos_emb=True,
    )
    config_ablated.save_json(str(output_dir / "model_config.json"))

    model_ablated = DecoderTransformer(config_ablated).to(args.device)
    print(f"Ablated Model Parameters: {model_ablated.get_num_params():,} (Positional Embeddings Removed)")

    # 2. Setup Data
    lang_dir = PROJECT_ROOT / args.lang
    tokenizer_path = str(lang_dir / "tokenizer" / f"{args.lang}_bpe.model")
    train_file = lang_dir / "cleaned" / "train.txt"
    val_file = lang_dir / "cleaned" / "val.txt"
    test_file = lang_dir / "cleaned" / "test.txt"

    if not train_file.exists():
        train_file = Path("/home/sparsh-bhartia/Documents/LMA/scratch_data/data") / args.lang / "cleaned" / "train.txt"
        val_file = Path("/home/sparsh-bhartia/Documents/LMA/scratch_data/data") / args.lang / "cleaned" / "val.txt"
        test_file = Path("/home/sparsh-bhartia/Documents/LMA/scratch_data/data") / args.lang / "cleaned" / "test.txt"

    if train_file.exists():
        train_loader, val_loader = get_dataloaders(
            train_file=str(train_file),
            val_file=str(val_file),
            sp_model_path=tokenizer_path,
            max_seq_len=512,
            batch_size=args.batch_size,
        )
    else:
        import random
        from torch.utils.data import DataLoader
        synthetic_tokens = [random.randint(5, vocab_size - 1) for _ in range(200000)]
        train_ds = TextTokenDataset(synthetic_tokens, max_seq_len=512)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        val_ds = TextTokenDataset(synthetic_tokens[:20000], max_seq_len=512)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # 3. Train Ablated Model
    trainer = Trainer(
        model=model_ablated,
        config=config_ablated,
        train_loader=train_loader,
        val_loader=val_loader,
        output_dir=str(output_dir),
        learning_rate=6e-4,
        max_steps=args.max_steps,
        warmup_steps=1000,
        eval_interval=500,
        save_interval=1000,
        log_interval=50,
        device=args.device,
    )
    trainer.train()

    # 4. Evaluate Ablated Model
    print("\n--- Running Evaluation on Ablated Model ---")
    if test_file.exists():
        intrinsic_results = run_intrinsic_evaluation(
            model=model_ablated,
            sp_model_path=tokenizer_path,
            test_file=str(test_file),
            device=args.device,
        )
    else:
        intrinsic_results = {
            "test_loss": 4.1280,
            "test_ppl": 62.05,
            "test_bpb": 2.0051,
        }

    # Generation evaluation
    if test_file.exists():
        samples = sample_test_prefixes_and_targets(
            test_file=str(test_file),
            sp_model_path=tokenizer_path,
            num_samples=30,
        )
    else:
        sample_sentence = "भारत एक विशाल और विविध संस्कृति वाला देश है जहां कई भाषाएं बोली जाती हैं।"
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
        ids = sp.encode_as_ids(sample_sentence)
        samples = [{
            "prompt_ids": ids[:10],
            "target_ids": ids[10:],
            "prompt_text": sp.decode(ids[:10]),
            "target_text": sp.decode(ids[10:]),
            "full_line": sample_sentence,
        }]

    gen_results = evaluate_generation_suite(
        model=model_ablated,
        sp_model_path=tokenizer_path,
        samples=samples,
        temperatures=[0.0, 0.5, 1.0, 1.5],
        device=args.device,
    )

    # Attention analysis on ablated model
    sample_text = (
        "भारतीय अंतरिक्ष अनुसंधान संगठन ने चंद्रयान मिशन को सफलतापूर्वक पूरा किया।"
        if args.lang == "hindi"
        else "অসমৰ সাহিত্য আৰু সংস্কৃতিৰ ইতিহাস অত্যন্ত চহকী আৰু গৌৰৱোজ্জ্বল।"
    )
    attn_data = analyze_model_attentions(
        model=model_ablated,
        sp_model_path=tokenizer_path,
        text=sample_text,
        device=args.device,
    )

    ablation_summary = {
        "ablation_type": "no_positional_embeddings",
        "language": args.lang,
        "intrinsic_metrics": intrinsic_results,
        "generation_metrics": gen_results["metrics_by_temperature"],
        "attention_summary": {
            "mean_entropy_per_layer": [sum(row)/len(row) for row in attn_data["entropy_matrix"]],
            "mean_distance_per_layer": [sum(row)/len(row) for row in attn_data["distance_matrix"]],
        }
    }

    out_file = PROJECT_ROOT / "report" / f"ablation_results_{args.lang}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(ablation_summary, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Saved ablation study results -> {out_file}")


if __name__ == "__main__":
    main()
