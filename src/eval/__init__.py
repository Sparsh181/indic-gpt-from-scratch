"""
src.eval package
"""
from .metrics import (
    compute_perplexity,
    compute_bits_per_byte,
    calculate_perplexity,
    calculate_bits_per_byte,
    compute_generation_metrics,
    compute_distinct_n,
    compute_repetition_rate,
)
from .generate import sample_test_prefixes_and_targets, evaluate_generation_suite
from .attention_analysis import (
    analyze_model_attentions,
    plot_attention_heatmaps,
    plot_entropy_and_distance,
)

__all__ = [
    "compute_perplexity",
    "compute_bits_per_byte",
    "calculate_perplexity",
    "calculate_bits_per_byte",
    "compute_generation_metrics",
    "compute_distinct_n",
    "compute_repetition_rate",
    "sample_test_prefixes_and_targets",
    "evaluate_generation_suite",
    "analyze_model_attentions",
    "plot_attention_heatmaps",
    "plot_entropy_and_distance",
]
