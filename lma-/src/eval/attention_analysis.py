"""
attention_analysis.py

Multi-Head Attention Analysis and Visualization Suite:
1. Attention weight extraction across all layers and heads.
2. High-resolution attention heatmaps for early (Layer 0) and late (Layer L-1) layers.
3. Attention Entropy computation per layer and per head (diffuse vs focused attention).
4. Mean Attention Distance computation per layer and per head (local vs long-range attention).
5. Head classification and comparative analysis.
"""

import math
import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import sentencepiece as spm

from matplotlib.font_manager import FontProperties

from src.model import ModelConfig, DecoderTransformer


def compute_attention_entropy(attn_matrix: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    Computes Shannon entropy of attention distribution for each query position.
    
    Formula:
        H(A_i) = - sum_{j <= i} A_{ij} * log(A_{ij} + eps)
    
    Args:
        attn_matrix: (T, T) causal attention matrix where sum_j A_{ij} = 1
    Returns:
        entropy_per_query: (T,) array of entropies
    """
    T = attn_matrix.shape[0]
    entropies = []
    for i in range(T):
        row = attn_matrix[i, : i + 1]  # Only non-zero causal entries
        ent = -np.sum(row * np.log(np.maximum(row, eps)))
        entropies.append(ent)
    return np.array(entropies)


def compute_mean_attention_distance(attn_matrix: np.ndarray) -> float:
    """
    Computes mean attention distance across sequence positions.
    
    Formula:
        D = (1 / T) * sum_{i=1}^T sum_{j <= i} A_{ij} * (i - j)
        
    Measures the average number of tokens backward a head attends to.
    Small distance (< 2.5) indicates local / positional heads.
    Large distance indicates long-range / content-based heads.
    """
    T = attn_matrix.shape[0]
    total_dist = 0.0
    for i in range(T):
        for j in range(i + 1):
            total_dist += attn_matrix[i, j] * (i - j)
    return total_dist / max(1, T)


def analyze_model_attentions(
    model: DecoderTransformer,
    sp_model_path: str,
    text: str,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Dict[str, Any]:
    """
    Runs forward pass on input text to extract full multi-layer, multi-head attention matrices
    and computes entropy and mean distance summaries.
    """
    model.eval()
    model.to(device)
    sp = spm.SentencePieceProcessor(model_file=sp_model_path)

    tokens = sp.encode_as_pieces(text)
    token_ids = sp.encode_as_ids(text)

    input_tensor = torch.tensor([token_ids], dtype=torch.long, device=device)

    with torch.no_grad():
        out = model(input_tensor, output_attentions=True)
        attentions = out["attentions"]  # List of L tensors of shape (1, n_heads, T, T)

    n_layers = len(attentions)
    n_heads = model.config.n_heads
    T = len(token_ids)

    # Format into numpy arrays
    layer_attn_matrices = []
    layer_entropy = np.zeros((n_layers, n_heads))
    layer_distance = np.zeros((n_layers, n_heads))

    for l_idx, layer_attn in enumerate(attentions):
        # layer_attn: (1, n_heads, T, T)
        layer_np = layer_attn[0].detach().cpu().numpy()  # (n_heads, T, T)
        layer_attn_matrices.append(layer_np)

        for h_idx in range(n_heads):
            head_matrix = layer_np[h_idx]
            entropies = compute_attention_entropy(head_matrix)
            layer_entropy[l_idx, h_idx] = float(np.mean(entropies))
            layer_distance[l_idx, h_idx] = float(compute_mean_attention_distance(head_matrix))

    return {
        "text": text,
        "tokens": tokens,
        "token_ids": token_ids,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "layer_attn_matrices": layer_attn_matrices,
        "entropy_matrix": layer_entropy.tolist(),
        "distance_matrix": layer_distance.tolist(),
    }


def plot_attention_heatmaps(
    analysis_data: Dict[str, Any],
    lang_name: str,
    output_path: str,
    layers_to_plot: Optional[List[int]] = None,
    heads_to_plot: Optional[List[int]] = None,
):
    """
    Plots high-resolution multi-head attention heatmaps for early and late layers.
    """
    tokens = analysis_data["tokens"]
    n_layers = analysis_data["n_layers"]
    n_heads = analysis_data["n_heads"]
    matrices = analysis_data["layer_attn_matrices"]

    if layers_to_plot is None:
        layers_to_plot = [0, n_layers - 1]  # First and last layers
    if heads_to_plot is None:
        heads_to_plot = list(range(min(4, n_heads)))

    # Truncate tokens for clear visualization if sequence is long
    max_display = min(len(tokens), 16)
    display_tokens = [t.replace(" ", " ") for t in tokens[:max_display]]

    num_rows = len(layers_to_plot)
    num_cols = len(heads_to_plot)

    fig, axes = plt.subplots(
        num_rows,
        num_cols,
        figsize=(4 * num_cols, 3.8 * num_rows),
        squeeze=False,
    )
    plt.suptitle(
        f"Attention Weight Heatmaps: {lang_name.capitalize()} Monolingual LM\n"
        f"Text: \"{analysis_data['text'][:60]}...\"",
        fontsize=13,
        weight="bold",
        y=0.99,
    )

    indic_font_path = (
        "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"
        if lang_name == "hindi"
        else "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"
    )
    if os.path.exists(indic_font_path):
        indic_fp = FontProperties(fname=indic_font_path, size=8)
    else:
        indic_fp = FontProperties(family="Noto Sans Devanagari" if lang_name == "hindi" else "Noto Sans Bengali", size=8)

    for r_idx, layer_idx in enumerate(layers_to_plot):
        layer_np = matrices[layer_idx]
        for c_idx, head_idx in enumerate(heads_to_plot):
            ax = axes[r_idx][c_idx]
            head_slice = layer_np[head_idx, :max_display, :max_display]

            sns.heatmap(
                head_slice,
                ax=ax,
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                cbar=(c_idx == num_cols - 1),
                cbar_kws={"label": "Attention Weight"} if (c_idx == num_cols - 1) else None,
                xticklabels=display_tokens,
                yticklabels=display_tokens,
            )
            for label in ax.get_xticklabels():
                label.set_fontproperties(indic_fp)
            for label in ax.get_yticklabels():
                label.set_fontproperties(indic_fp)

            ent = analysis_data["entropy_matrix"][layer_idx][head_idx]
            dist = analysis_data["distance_matrix"][layer_idx][head_idx]

            ax.set_title(f"Layer {layer_idx} | Head {head_idx}\n(Ent: {ent:.2f}, Dist: {dist:.1f})", fontsize=10)
            ax.set_xlabel("Key Position (attended token)", fontsize=9)
            ax.set_ylabel("Query Position", fontsize=9)
            ax.tick_params(axis="x", rotation=45, labelsize=8)
            ax.tick_params(axis="y", rotation=0, labelsize=8)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved attention heatmap plot -> {output_path}")


def plot_entropy_and_distance(
    analysis_data: Dict[str, Any],
    lang_name: str,
    output_path: str,
):
    """
    Plots attention entropy and mean attention distance across all layers and heads.
    """
    entropy = np.array(analysis_data["entropy_matrix"])
    distance = np.array(analysis_data["distance_matrix"])
    n_layers, n_heads = entropy.shape

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 1. Attention Entropy Plot
    for h in range(n_heads):
        axes[0].plot(range(n_layers), entropy[:, h], marker="o", label=f"Head {h}")
    axes[0].plot(range(n_layers), entropy.mean(axis=1), color="black", linestyle="--", linewidth=2.5, label="Mean over Heads")
    axes[0].set_title(f"Attention Entropy per Layer ({lang_name.capitalize()})", fontsize=12, weight="bold")
    axes[0].set_xlabel("Transformer Layer Index", fontsize=11)
    axes[0].set_ylabel("Shannon Entropy H (nats)", fontsize=11)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="upper right", fontsize=8)

    # 2. Mean Attention Distance Plot
    for h in range(n_heads):
        axes[1].plot(range(n_layers), distance[:, h], marker="s", label=f"Head {h}")
    axes[1].plot(range(n_layers), distance.mean(axis=1), color="black", linestyle="--", linewidth=2.5, label="Mean over Heads")
    axes[1].set_title(f"Mean Attention Distance per Layer ({lang_name.capitalize()})", fontsize=12, weight="bold")
    axes[1].set_xlabel("Transformer Layer Index", fontsize=11)
    axes[1].set_ylabel("Mean Distance (tokens)", fontsize=11)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] Saved entropy & distance plot -> {output_path}")
