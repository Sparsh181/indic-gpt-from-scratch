"""
generate.py

Autoregressive text generation and generation quality evaluation.
Supports:
1. Greedy decoding (T=0.0)
2. Temperature sampling (T=0.5, 1.0, 1.5)
3. Top-k and Top-p (nucleus) filtering
4. Evaluation across BLEU-4, chrF, ROUGE-L, Distinct-1/2, Repetition rates.
5. Qualitative continuation tables.
"""

import json
import torch
import sentencepiece as spm
from typing import Dict, List, Optional, Tuple
from pathlib import Path

from src.model import ModelConfig, DecoderTransformer
from src.eval.metrics import compute_generation_metrics


def sample_test_prefixes_and_targets(
    test_file: str,
    sp_model_path: str,
    num_samples: int = 50,
    prefix_tokens: int = 15,
    target_tokens: int = 35,
) -> List[Dict[str, str]]:
    """
    Extracts prefix prompts and true continuations from held-out test data.
    """
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)
    samples = []

    with open(test_file, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            token_ids = sp.encode_as_ids(line)
            if len(token_ids) >= (prefix_tokens + target_tokens):
                prompt_ids = token_ids[:prefix_tokens]
                target_ids = token_ids[prefix_tokens : prefix_tokens + target_tokens]

                prompt_text = sp.decode(prompt_ids)
                target_text = sp.decode(target_ids)

                samples.append({
                    "prompt_ids": prompt_ids,
                    "target_ids": target_ids,
                    "prompt_text": prompt_text,
                    "target_text": target_text,
                    "full_line": line,
                })

                if len(samples) >= num_samples:
                    break

    return samples


def evaluate_generation_suite(
    model: DecoderTransformer,
    sp_model_path: str,
    samples: List[Dict[str, str]],
    temperatures: List[float] = [0.0, 0.5, 1.0, 1.5],
    max_new_tokens: int = 35,
    top_k: int = 50,
    top_p: float = 0.9,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Dict[str, float]]:
    """
    Evaluates generation across temperatures 0.0, 0.5, 1.0, 1.5.
    Returns quantitative metrics and qualitative sample continuations.
    """
    model.eval()
    model.to(device)
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)

    results_by_temp = {}
    qualitative_samples = {}

    references = [s["target_text"] for s in samples]

    for temp in temperatures:
        temp_name = "greedy" if temp == 0.0 else f"temp_{temp}"
        print(f"Generating continuations with temperature = {temp} ({temp_name})...")

        predictions = []
        sample_records = []

        for idx, sample in enumerate(samples):
            prompt_ids = torch.tensor([sample["prompt_ids"]], dtype=torch.long, device=device)

            with torch.no_grad():
                gen_ids = model.generate(
                    prompt_ids,
                    max_new_tokens=max_new_tokens,
                    temperature=temp,
                    top_k=top_k if temp > 0 else None,
                    top_p=top_p if temp > 0 else None,
                )

            # Extract newly generated tokens only
            new_tokens = gen_ids[0, len(sample["prompt_ids"]):].tolist()
            gen_text = sp.decode(new_tokens)
            predictions.append(gen_text)

            if idx < 5:  # Store top 5 qualitative examples
                sample_records.append({
                    "prompt": sample["prompt_text"],
                    "reference": sample["target_text"],
                    "generated": gen_text,
                })

        # Compute metrics
        metrics = compute_generation_metrics(predictions, references)
        results_by_temp[temp_name] = metrics
        qualitative_samples[temp_name] = sample_records

        print(f"  [{temp_name}] BLEU-4: {metrics['bleu_4']:.2f} | chrF: {metrics['chrf']:.2f} | ROUGE-L: {metrics['rouge_l']:.2f} | Distinct-1: {metrics['distinct_1']:.1f}% | Repetition: {metrics['repetition_rate_4gram']:.1f}%")

    return {
        "metrics_by_temperature": results_by_temp,
        "qualitative_samples": qualitative_samples,
    }
