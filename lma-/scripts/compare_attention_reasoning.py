#!/usr/bin/env python3
"""
compare_attention_reasoning.py

Comparative attention analysis for Phase 3:
1. Reuses the Phase 2 attention extraction toolkit.
2. Evaluates attention representations on both Pretrained and Finetuned models for identical reasoning prompts.
3. Compares early (Layer 0) and late (Layer 6) attention heatmaps side-by-side.
4. Computes Shannon attention entropy and mean attention distance across all layers.
5. Saves publication-grade comparison figures to report/figures/.
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import seaborn as sns
import torch
import sentencepiece as spm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer
from src.eval.attention_analysis import compute_attention_entropy, compute_mean_attention_distance


REASONING_PROMPTS = {
    "hindi": "तथ्य: राहुल अमित से लंबा है। अमित रोहन से लंबा है। प्रश्न: सबसे लंबा कौन है? उत्तर:",
    "assamese": "তথ্য: ৰাহুল অমিততকৈ ওখ। অমিত ৰোহনতকৈ ওখ। প্ৰশ্ন: আটাইতকৈ ওখ কোন? উত্তৰ:",
}


def load_model(ckpt_path: Path, lang_dir: Path, device: str) -> DecoderTransformer:
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "config" in checkpoint and checkpoint["config"] is not None:
        cfg = checkpoint["config"]
        config = ModelConfig(**cfg) if isinstance(cfg, dict) else cfg
    else:
        config = ModelConfig.load_json(str(lang_dir / "configs" / "model_config.json"))

    model = DecoderTransformer(config)
    state = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
    model.load_state_dict(state)
    model.eval()
    model.to(device)
    return model


def extract_attentions(
    model: DecoderTransformer,
    sp: spm.SentencePieceProcessor,
    prompt: str,
    device: str,
) -> Tuple[List[np.ndarray], List[str]]:
    token_ids = sp.encode_as_ids(prompt)
    tokens = [sp.id_to_piece(i) for i in token_ids]
    # Clean piece prefixes for display - strip SentencePiece meta symbol \u2581
    clean_tokens = [t.replace("\u2581", "").strip() for t in tokens]
    clean_tokens = [t if t else "_" for t in clean_tokens]

    inp = torch.tensor([token_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(inp, output_attentions=True)
        # attentions: list of (B=1, h, T, T) tensors
        attn_list = [a[0].cpu().numpy() for a in out["attentions"]]

    return attn_list, clean_tokens


def get_indic_font(lang: str, size: int = 9) -> Optional[FontProperties]:
    candidates = [
        Path("/usr/share/fonts/truetype/noto") / ("NotoSansDevanagari-Regular.ttf" if lang == "hindi" else "NotoSansBengali-Regular.ttf"),
        Path.home() / ".fonts" / ("NotoSansDevanagari-Regular.ttf" if lang == "hindi" else "NotoSansBengali-Regular.ttf"),
        Path.home() / ".fonts" / ("NotoSansDevanagari.ttf" if lang == "hindi" else "NotoSansBengali.ttf"),
        Path("/usr/share/fonts/google-noto") / ("NotoSansDevanagari-Regular.ttf" if lang == "hindi" else "NotoSansBengali-Regular.ttf"),
        Path("/usr/share/fonts/noto") / ("NotoSansDevanagari-Regular.ttf" if lang == "hindi" else "NotoSansBengali-Regular.ttf"),
        Path("/usr/share/fonts/lohit-devanagari/Lohit-Devanagari.ttf") if lang == "hindi" else Path("/usr/share/fonts/lohit-assamese/Lohit-Assamese.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSerif.ttf"),
    ]
    for c in candidates:
        if c.exists():
            return FontProperties(fname=str(c), size=size)
    return None


def plot_reasoning_comparison_heatmaps(
    lang: str,
    pre_attn: List[np.ndarray],
    ft_attn: List[np.ndarray],
    tokens: List[str],
    out_path: Path,
):
    """
    Plots a 2x2 comparison grid:
    Top Row: Pretrained (Layer 0 Head 0, Layer 6 Head 0)
    Bottom Row: Finetuned (Layer 0 Head 0, Layer 6 Head 0)
    """
    early_l = 0
    late_l = min(6, len(pre_attn) - 1)
    head_idx = 0

    T = len(tokens)
    # Truncate tokens for cleaner display if too long
    display_len = min(T, 20)
    sub_tokens = tokens[:display_len]

    fig, axes = plt.subplots(2, 2, figsize=(14, 12), dpi=300)
    sns.set_theme(style="white")

    # 1. Pretrained Layer 0
    m_p_early = pre_attn[early_l][head_idx][:display_len, :display_len]
    sns.heatmap(
        m_p_early,
        ax=axes[0, 0],
        cmap="Blues",
        xticklabels=sub_tokens,
        yticklabels=sub_tokens,
        cbar=True,
        square=True,
    )
    axes[0, 0].set_title(f"Pretrained Model — Layer {early_l}, Head {head_idx}\n(Local Prior Context)", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Query Position", fontsize=10)

    # 2. Pretrained Late Layer
    m_p_late = pre_attn[late_l][head_idx][:display_len, :display_len]
    sns.heatmap(
        m_p_late,
        ax=axes[0, 1],
        cmap="Blues",
        xticklabels=sub_tokens,
        yticklabels=sub_tokens,
        cbar=True,
        square=True,
    )
    axes[0, 1].set_title(f"Pretrained Model — Layer {late_l}, Head {head_idx}\n(Diffuse Next-Token Prior)", fontsize=11, fontweight="bold")

    # 3. Finetuned Layer 0
    m_f_early = ft_attn[early_l][head_idx][:display_len, :display_len]
    sns.heatmap(
        m_f_early,
        ax=axes[1, 0],
        cmap="YlOrRd",
        xticklabels=sub_tokens,
        yticklabels=sub_tokens,
        cbar=True,
        square=True,
    )
    axes[1, 0].set_title(f"Finetuned Model — Layer {early_l}, Head {head_idx}\n(Preserved Local Structure)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Key Position", fontsize=10)
    axes[1, 0].set_ylabel("Query Position", fontsize=10)

    # 4. Finetuned Late Layer
    m_f_late = ft_attn[late_l][head_idx][:display_len, :display_len]
    sns.heatmap(
        m_f_late,
        ax=axes[1, 1],
        cmap="YlOrRd",
        xticklabels=sub_tokens,
        yticklabels=sub_tokens,
        cbar=True,
        square=True,
    )
    axes[1, 1].set_title(f"Finetuned Model — Layer {late_l}, Head {head_idx}\n(Focused Comparative Reasoning)", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Key Position", fontsize=10)

    indic_fp = get_indic_font(lang)
    for ax in axes.flat:
        if indic_fp:
            for lbl in ax.get_xticklabels():
                lbl.set_fontproperties(indic_fp)
                lbl.set_rotation(45)
                lbl.set_ha("right")
            for lbl in ax.get_yticklabels():
                lbl.set_fontproperties(indic_fp)
                lbl.set_rotation(0)
        else:
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
            ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=8)

    plt.suptitle(
        f"Multi-Head Attention Adaptation on Reasoning: {lang.upper()}\n(Pretrained vs. Finetuned Comparative Analysis)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved comparative heatmap to: {out_path}")


def analyze_entropy_and_distance(
    attn_list: List[np.ndarray],
) -> Dict[str, Any]:
    n_layers = len(attn_list)
    n_heads = attn_list[0].shape[0]

    layer_entropies = []
    layer_distances = []

    for l in range(n_layers):
        head_ent = []
        head_dist = []
        for h in range(n_heads):
            mat = attn_list[l][h]
            ent = float(np.mean(compute_attention_entropy(mat)))
            dist = float(compute_mean_attention_distance(mat))
            head_ent.append(ent)
            head_dist.append(dist)
        layer_entropies.append(head_ent)
        layer_distances.append(head_dist)

    mean_entropy_per_layer = [float(np.mean(h)) for h in layer_entropies]
    mean_dist_per_layer = [float(np.mean(h)) for h in layer_distances]

    return {
        "entropy_per_layer": mean_entropy_per_layer,
        "distance_per_layer": mean_dist_per_layer,
    }


def compare_language_attentions(lang: str, device: str = "cpu"):
    lang_dir = PROJECT_ROOT / lang
    sp_path = lang_dir / "tokenizer" / f"{lang}_bpe.model"
    if not sp_path.exists():
        sp_path = PROJECT_ROOT / "tokenizers" / lang / f"{lang}_bpe.model"
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    pre_ckpt = PROJECT_ROOT / "models" / lang / "best_model.pt"
    ft_ckpt = PROJECT_ROOT / "models" / lang / "best_finetuned_model.pt"

    if not ft_ckpt.exists():
        print(f"[!] Finetuned checkpoint not found at {ft_ckpt}. Please run finetuning first.")
        return None

    prompt = REASONING_PROMPTS[lang]

    pre_model = load_model(pre_ckpt, lang_dir, device)
    pre_attn, tokens = extract_attentions(pre_model, sp, prompt, device)
    del pre_model

    ft_model = load_model(ft_ckpt, lang_dir, device)
    ft_attn, _ = extract_attentions(ft_model, sp, prompt, device)
    del ft_model

    out_fig = PROJECT_ROOT / "report" / "figures" / f"attention_reasoning_comparison_{lang}.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plot_reasoning_comparison_heatmaps(lang, pre_attn, ft_attn, tokens, out_fig)

    pre_metrics = analyze_entropy_and_distance(pre_attn)
    ft_metrics = analyze_entropy_and_distance(ft_attn)

    return {
        "pretrained": pre_metrics,
        "finetuned": ft_metrics,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Comparative Attention Analysis for Reasoning")
    parser.add_argument("--lang", type=str, default="both", choices=["hindi", "assamese", "both"], help="Language(s) to analyze")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu", help="Device")
    args = parser.parse_args()

    langs = ["hindi", "assamese"] if args.lang == "both" else [args.lang]
    results = {}
    for lang in langs:
        print(f"\nAnalyzing reasoning attentions for {lang.upper()}...")
        r = compare_language_attentions(lang, args.device)
        if r is not None:
            results[lang] = r

    if results:
        summary_file = PROJECT_ROOT / "report" / "attention_reasoning_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\n[SUCCESS] Attention reasoning comparison summary saved to: {summary_file}")


if __name__ == "__main__":
    main()
