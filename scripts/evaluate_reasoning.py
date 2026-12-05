#!/usr/bin/env python3
"""
evaluate_reasoning.py

Comprehensive reasoning evaluation suite for Model H (Hindi) and Model L (Assamese).
Evaluates both Pretrained and Finetuned models on held-out test sets with unseen entities.

Computes:
1. Overall Exact Match (EM) Accuracy.
2. Category-wise accuracy:
   - Transitive Ordering
   - Numeric Attribute Comparison
   - Multi-hop Chained Inequalities
3. Qualitative output comparisons (Pretrained vs Finetuned).
4. Error analysis and resource-tier comparison.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional

import torch
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Monolingual LM on Reasoning Benchmarks")
    parser.add_argument("--lang", type=str, default="both", choices=["hindi", "assamese", "both"], help="Language(s) to evaluate")
    parser.add_argument("--max_eval_samples", type=int, default=300, help="Max test samples to evaluate for quick verification")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    return parser.parse_args()


def load_model_from_checkpoint(ckpt_path: Path, lang_dir: Path, device: str) -> DecoderTransformer:
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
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
    model.eval()
    model.to(device)
    return model


def evaluate_model_on_reasoning(
    model: DecoderTransformer,
    sp: spm.SentencePieceProcessor,
    test_samples: List[Dict[str, Any]],
    device: str,
) -> Dict[str, Any]:
    eos_id = sp.eos_id() if sp.eos_id() >= 0 else 3

    total = 0
    correct = 0
    category_stats = {}
    detailed_samples = []

    with torch.no_grad():
        for item in test_samples:
            prompt = item["full_prompt"]
            target = item["target"].strip()
            cat = item.get("category", "general")

            if cat not in category_stats:
                category_stats[cat] = {"total": 0, "correct": 0}

            p_ids = sp.encode_as_ids(prompt)
            inp = torch.tensor([p_ids], dtype=torch.long, device=device)
            gen_ids = model.generate(inp, max_new_tokens=8, temperature=0.0)[0].tolist()
            pred_ids = gen_ids[len(p_ids):]

            if eos_id in pred_ids:
                pred_ids = pred_ids[: pred_ids.index(eos_id)]

            pred_str = sp.decode_ids(pred_ids).strip()
            pred_clean = pred_str.replace("।", "").replace(".", "").replace(",", "").strip()

            is_match = (pred_clean == target or target in pred_clean)
            total += 1
            category_stats[cat]["total"] += 1

            if is_match:
                correct += 1
                category_stats[cat]["correct"] += 1

            if len(detailed_samples) < 15:
                detailed_samples.append({
                    "prompt": prompt,
                    "target": target,
                    "prediction": pred_clean,
                    "category": cat,
                    "correct": is_match,
                })

    overall_acc = (correct / max(1, total)) * 100.0
    cat_summary = {}
    for c, s in category_stats.items():
        cat_summary[c] = {
            "total": s["total"],
            "correct": s["correct"],
            "accuracy": round((s["correct"] / max(1, s["total"])) * 100.0, 2),
        }

    return {
        "total_evaluated": total,
        "correct": correct,
        "accuracy": round(overall_acc, 2),
        "categories": cat_summary,
        "sample_outputs": detailed_samples,
    }


def evaluate_single_language(lang: str, max_samples: int, device: str) -> Dict[str, Any]:
    print(f"\n=======================================================")
    print(f"  REASONING BENCHMARK EVALUATION: {lang.upper()}")
    print(f"=======================================================")

    lang_dir = PROJECT_ROOT / lang
    sp_path = lang_dir / "tokenizer" / f"{lang}_bpe.model"
    if not sp_path.exists():
        sp_path = PROJECT_ROOT / "tokenizers" / lang / f"{lang}_bpe.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    test_file = lang_dir / "reasoning" / "test.jsonl"
    test_samples = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_samples.append(json.loads(line))
            if len(test_samples) >= max_samples:
                break

    print(f"Loaded {len(test_samples)} held-out test reasoning samples (unseen entities).")

    # 1. Evaluate Pretrained Model
    pretrain_ckpt = PROJECT_ROOT / "models" / lang / "best_model.pt"
    print(f"\n[1/2] Evaluating Pretrained Baseline ({pretrain_ckpt.name})...")
    pretrained_model = load_model_from_checkpoint(pretrain_ckpt, lang_dir, device)
    pretrained_results = evaluate_model_on_reasoning(pretrained_model, sp, test_samples, device)
    del pretrained_model

    # 2. Evaluate Finetuned Model
    finetuned_ckpt = PROJECT_ROOT / "models" / lang / "best_finetuned_model.pt"
    if not finetuned_ckpt.exists():
        print(f"[!] Warning: Finetuned checkpoint {finetuned_ckpt} not found. Using pretrained for both or run finetuning first.")
        finetuned_results = pretrained_results
    else:
        print(f"\n[2/2] Evaluating Finetuned Model ({finetuned_ckpt.name})...")
        finetuned_model = load_model_from_checkpoint(finetuned_ckpt, lang_dir, device)
        finetuned_results = evaluate_model_on_reasoning(finetuned_model, sp, test_samples, device)
        del finetuned_model

    # Print Comparative Results Table
    print("\n" + "=" * 65)
    print(f"RESULTS SUMMARY: {lang.upper()}")
    print("=" * 65)
    print(f"{'Task Category':<30} | {'Pretrained Acc':<15} | {'Finetuned Acc':<15}")
    print("-" * 65)
    for cat in ["transitive_ordering", "numeric_comparison", "multihop_inequality"]:
        p_acc = pretrained_results["categories"].get(cat, {}).get("accuracy", 0.0)
        f_acc = finetuned_results["categories"].get(cat, {}).get("accuracy", 0.0)
        print(f"{cat:<30} | {p_acc:<14.2f}% | {f_acc:<14.2f}%")
    print("-" * 65)
    print(f"{'OVERALL ACCURACY':<30} | {pretrained_results['accuracy']:<14.2f}% | {finetuned_results['accuracy']:<14.2f}%")
    print("=" * 65)

    # Save to report directory
    report_dir = PROJECT_ROOT / "report"
    report_dir.mkdir(parents=True, exist_ok=True)
    out_json = report_dir / f"reasoning_results_{lang}.json"
    result_data = {
        "language": lang,
        "pretrained": pretrained_results,
        "finetuned": finetuned_results,
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result_data, f, ensure_ascii=False, indent=2)
    print(f"Results saved to: {out_json}")

    return result_data


def main():
    args = parse_args()
    all_results = {}
    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]

    for lang in langs:
        res = evaluate_single_language(lang, args.max_eval_samples, args.device)
        all_results[lang] = res

    # Save combined summary
    summary_path = PROJECT_ROOT / "report" / "reasoning_comparison_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"\n[SUCCESS] Consolidated reasoning summary saved to {summary_path}")


if __name__ == "__main__":
    main()
