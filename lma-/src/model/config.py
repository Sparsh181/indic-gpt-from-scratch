"""
config.py

Model configuration dataclass for Decoder-only Transformer Language Models.
Contains hyperparameters, validation logic, and exact parameter count computation.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


@dataclass
class ModelConfig:
    """Configuration hyperparameters for Decoder-only Transformer LM."""

    # Language / Model identification
    language: str = "hindi"  # 'hindi' (Model H) or 'assamese' (Model L)
    model_name: str = "model_h"

    # Architecture dimensions
    vocab_size: int = 32000  # 32000 for Hindi, 16000 for Assamese
    d_model: int = 384       # Hidden dimension (embedding dimension)
    n_layers: int = 8        # Number of Transformer decoder layers
    n_heads: int = 6         # Number of attention heads (d_k = d_model // n_heads = 64)
    d_ff: int = 1536         # Inner dimension of Feed-Forward Network (4 * d_model)
    max_seq_len: int = 512   # Maximum context window length (T)

    # Regularization / Dropout
    dropout: float = 0.1     # Embedding, residual, and FFN dropout
    attn_dropout: float = 0.1 # Attention matrix dropout

    # Positional embedding options
    pos_emb_type: str = "learned"  # 'learned', 'sinusoidal', or 'none' (for ablation)
    no_pos_emb: bool = False       # Set True for ablation experiments (Bonus)

    # Normalization & activation
    norm_type: str = "prenorm"     # 'prenorm' (standard modern) or 'postnorm'
    layer_norm_eps: float = 1e-5   # Epsilon for LayerNorm numerical stability
    activation: str = "gelu"       # 'gelu' or 'relu'

    # Weight sharing
    tie_weights: bool = True       # Whether to tie LM head weights to token embeddings
    bias: bool = True              # Whether Linear layers have additive bias terms

    # Initialization
    init_std: float = 0.02         # Standard deviation for Gaussian weight initialization

    def __post_init__(self):
        """Validate configuration hyperparameters."""
        assert self.d_model % self.n_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
        )
        if self.no_pos_emb:
            self.pos_emb_type = "none"

    @property
    def d_k(self) -> int:
        """Dimension of each individual attention head subspace (d_k = d / h)."""
        return self.d_model // self.n_heads

    def count_parameters(self) -> Dict[str, int]:
        """
        Calculates theoretical parameter counts broken down by component.
        """
        tok_emb = self.vocab_size * self.d_model
        pos_emb = self.max_seq_len * self.d_model if self.pos_emb_type == "learned" else 0

        bias_mha = 4 * self.d_model if self.bias else 0
        mha_params = 4 * (self.d_model * self.d_model) + bias_mha

        bias_ffn = (self.d_ff + self.d_model) if self.bias else 0
        ffn_params = (self.d_model * self.d_ff) + (self.d_ff * self.d_model) + bias_ffn

        ln_params = 2 * (2 * self.d_model)
        block_params = mha_params + ffn_params + ln_params
        all_blocks = self.n_layers * block_params

        final_ln = 2 * self.d_model
        lm_head = 0 if self.tie_weights else (self.vocab_size * self.d_model)

        total = tok_emb + pos_emb + all_blocks + final_ln + lm_head

        return {
            "token_embeddings": tok_emb,
            "positional_embeddings": pos_emb,
            "mha_per_block": mha_params,
            "ffn_per_block": ffn_params,
            "ln_per_block": ln_params,
            "single_block": block_params,
            "all_transformer_blocks": all_blocks,
            "final_layernorm": final_ln,
            "lm_head": lm_head,
            "total_parameters": total,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        return cls(**data)

    def save_json(self, file_path: str):
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load_json(cls, file_path: str) -> "ModelConfig":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
