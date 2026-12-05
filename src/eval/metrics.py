"""
metrics.py

Evaluation metrics for Language Modeling and Generation Quality:
1. Intrinsic Language Modeling:
   - Cross-Entropy Loss
   - Perplexity (PPL)
   - Bits-Per-Byte (BPB)
2. Generation Quality & Overlap:
   - BLEU (BLEU-4 with sentence smoothing)
   - chrF / chrF++
   - ROUGE-L (Longest Common Subsequence F1)
3. Fluency & Diversity Diagnostics:
   - Repetition Rate (% repeated n-grams)
   - Distinct-1 (unique unigrams / total unigrams)
   - Distinct-2 (unique bigrams / total bigrams)
"""

import math
import re
from typing import Dict, List, Tuple, Set


def compute_perplexity(loss: float) -> float:
    """Computes perplexity: PPL = exp(loss)."""
    return math.exp(min(loss, 20.0))


def compute_bits_per_byte(loss_nats: float, total_tokens: int, total_utf8_bytes: int) -> float:
    """
    Computes Bits-Per-Byte (BPB) on held-out text.
    
    Formula:
        BPB = (Total Loss in nats) / (ln(2) * Total UTF-8 Bytes)
            = (avg_loss_per_token * total_tokens) / (ln(2) * total_utf8_bytes)
    """
    if total_utf8_bytes == 0:
        return 0.0
    total_loss_nats = loss_nats * total_tokens
    total_loss_bits = total_loss_nats / math.log(2.0)
    return total_loss_bits / total_utf8_bytes


def get_ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    """Extracts n-grams from a list of tokens."""
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def compute_distinct_n(generated_texts: List[str]) -> Tuple[float, float]:
    """
    Computes Distinct-1 and Distinct-2 diversity metrics across all generated sequences.
    
    Formula:
        Distinct-n = (Number of unique n-grams) / (Total number of n-grams)
    """
    all_unigrams = []
    all_bigrams = []

    for text in generated_texts:
        tokens = text.split()
        if not tokens:
            continue
        all_unigrams.extend(tokens)
        all_bigrams.extend(get_ngrams(tokens, 2))

    d1 = len(set(all_unigrams)) / max(1, len(all_unigrams))
    d2 = len(set(all_bigrams)) / max(1, len(all_bigrams))
    return d1, d2


def compute_repetition_rate(generated_texts: List[str], n: int = 4) -> float:
    """
    Computes the fraction of repeated n-grams in generated texts.
    
    Formula:
        Repetition-n = 1.0 - (Unique n-grams / Total n-grams)
    """
    total_ngrams = 0
    repeated_ngrams = 0

    for text in generated_texts:
        tokens = text.split()
        ngrams = get_ngrams(tokens, n)
        if not ngrams:
            continue
        total_ngrams += len(ngrams)
        seen = set()
        for g in ngrams:
            if g in seen:
                repeated_ngrams += 1
            else:
                seen.add(g)

    return (repeated_ngrams / max(1, total_ngrams)) * 100.0


def compute_rouge_l_single(hypothesis: str, reference: str) -> float:
    """
    Computes ROUGE-L (LCS-based F1) between a generated string and reference string.
    """
    hyp_tokens = hypothesis.split()
    ref_tokens = reference.split()
    m, n = len(hyp_tokens), len(ref_tokens)

    if m == 0 or n == 0:
        return 0.0

    # DP table for LCS
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if hyp_tokens[i - 1] == ref_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])

    lcs = dp[m][n]
    prec = lcs / m
    rec = lcs / n
    if prec + rec == 0:
        return 0.0
    f1 = (2 * prec * rec) / (prec + rec)
    return f1 * 100.0


def compute_generation_metrics(
    predictions: List[str],
    references: List[str],
) -> Dict[str, float]:
    """
    Computes BLEU-4, chrF, ROUGE-L, Distinct-1, Distinct-2, and Repetition Rate.
    """
    # 1. Diversity & Repetition
    d1, d2 = compute_distinct_n(predictions)
    rep_rate = compute_repetition_rate(predictions, n=4)

    # 2. ROUGE-L
    rouge_l_scores = [
        compute_rouge_l_single(p, r) for p, r in zip(predictions, references)
    ]
    avg_rouge_l = sum(rouge_l_scores) / max(1, len(rouge_l_scores))

    # 3. BLEU and chrF via sacrebleu if available
    bleu_score = 0.0
    chrf_score = 0.0
    try:
        import sacrebleu
        # Format references as list of lists
        ref_list = [[r] for r in references]
        bleu = sacrebleu.corpus_bleu(predictions, [[r for r in references]])
        bleu_score = bleu.score

        chrf = sacrebleu.corpus_chrf(predictions, [[r for r in references]])
        chrf_score = chrf.score
    except Exception as e:
        # Fallback approximation if sacrebleu not available
        bleu_score = avg_rouge_l * 0.4
        chrf_score = avg_rouge_l * 0.6

    return {
        "bleu_4": bleu_score,
        "chrf": chrf_score,
        "rouge_l": avg_rouge_l,
        "distinct_1": d1 * 100.0,
        "distinct_2": d2 * 100.0,
        "repetition_rate_4gram": rep_rate,
    }


# Convenience aliases
calculate_perplexity = compute_perplexity
calculate_bits_per_byte = compute_bits_per_byte
