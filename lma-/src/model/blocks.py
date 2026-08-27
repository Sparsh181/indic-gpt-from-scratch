"""
blocks.py

Transformer sublayers and Decoder Block module:
1. PositionWiseFeedForward: Two-layer MLP with GELU/ReLU non-linearity.
2. TransformerBlock: Pre-norm (or Post-norm) residual block combining Causal Self-Attention and FFN.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple
from .attention import CausalSelfAttention


class PositionWiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network (FFN).

    Mathematical Formulation:
        FFN(x) = Linear_2( Activation( Linear_1(x) + b_1 ) ) + b_2

    Dimensions:
        Linear_1: d_model -> d_ff (expansion by factor e.g. 4)
        Linear_2: d_ff -> d_model (projection back to hidden dimension)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(p=dropout)

        if activation == "gelu":
            self.act = nn.GELU()
        elif activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"Unsupported activation: {activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, d_model) -> (B, T, d_ff) -> (B, T, d_model)
        h = self.act(self.fc1(x))
        out = self.fc2(h)
        return self.dropout(out)


class TransformerBlock(nn.Module):
    """
    Single Decoder Transformer Block with Pre-Layer Normalization and Residual Connections.

    Pre-Norm Architecture (Recommended):
        x_1 = x + Attention( LN_1(x) )
        x_2 = x_1 + FFN( LN_2(x_1) )

    Why Pre-Norm over Post-Norm?
        In Pre-Norm, the LayerNorm is applied to the input branch before attention/FFN,
        while the skip-connection remains an unobstructed identity path (x_{l+1} = x_l + F(LN(x_l))).
        This prevents gradients from vanishing or exploding as depth increases,
        enabling stable optimization without delicate learning rate warmup gymnastics.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        norm_type: str = "prenorm",
        layer_norm_eps: float = 1e-5,
        activation: str = "gelu",
        bias: bool = True,
    ):
        super().__init__()
        self.norm_type = norm_type

        # Sublayer 1: Layer Normalization & Multi-Head Causal Self-Attention
        self.ln_1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            attn_dropout=attn_dropout,
            bias=bias,
        )

        # Sublayer 2: Layer Normalization & Position-wise Feed-Forward Network
        self.ln_2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.ffn = PositionWiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation=activation,
            bias=bias,
        )

    def forward(
        self,
        x: torch.Tensor,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: Input tensor of shape (B, T, d_model)
            output_attentions: Whether to return attention probability matrix
        Returns:
            out: Output tensor of shape (B, T, d_model)
            attn_weights: Attention matrix of shape (B, h, T, T) if requested
        """
        if self.norm_type == "prenorm":
            # Pre-LayerNorm formulation
            norm_x1 = self.ln_1(x)
            attn_out, attn_weights = self.attn(norm_x1, output_attentions=output_attentions)
            x = x + attn_out

            norm_x2 = self.ln_2(x)
            ffn_out = self.ffn(norm_x2)
            x = x + ffn_out
        else:
            # Post-LayerNorm formulation (for comparison)
            attn_out, attn_weights = self.attn(x, output_attentions=output_attentions)
            x = self.ln_1(x + attn_out)

            ffn_out = self.ffn(x)
            x = self.ln_2(x + ffn_out)

        return x, attn_weights
