"""
attention.py

Multi-Head Causal Self-Attention implemented from first principles in pure PyTorch.
Contains:
1. Linear projections for Queries, Keys, and Values (W_Q, W_K, W_V).
2. Explicit multi-head reshape and transpose operations.
3. Scaled dot-product attention with 1/sqrt(d_k) scaling factor.
4. Additive causal upper-triangular mask M preventing future token lookahead.
5. Softmax attention probabilities + attention dropout.
6. Multi-head concatenation and output linear projection W_O.
7. Return of attention weights for heatmaps, entropy, and distance analysis.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CausalSelfAttention(nn.Module):
    """
    Multi-Head Causal Self-Attention Layer.

    Mathematical Formulation:
        Q = X W_Q + b_Q,  K = X W_K + b_K,  V = X W_V + b_V
        Attention(Q, K, V) = Softmax( (Q K^T) / sqrt(d_k) + M ) V
        Output = (Attention(Q, K, V) concatenated over h heads) W_O + b_O

    Where:
        - X in R^{B x T x d} is the input sequence representation
        - h is the number of attention heads
        - d_k = d / h is the subspace dimensionality per head
        - M in R^{1 x 1 x T x T} is the additive upper-triangular causal mask:
              M_{ij} = 0      if j <= i (past and current tokens)
              M_{ij} = -inf   if j > i  (future tokens)
        - 1 / sqrt(d_k) is the temperature scale factor that stabilizes softmax gradients
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        attn_dropout: float = 0.1,
        bias: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_seq_len = max_seq_len

        # 1. First-principles Query, Key, Value projections
        # Each projection maps (B, T, d_model) -> (B, T, d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)

        # 2. Output projection: (B, T, d_model) -> (B, T, d_model)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)

        # 3. Regularization dropouts
        self.attn_dropout = nn.Dropout(p=attn_dropout)
        self.resid_dropout = nn.Dropout(p=dropout)

        # 4. Pre-register Causal Mask buffer
        # Lower-triangular matrix of 1s (0 on future positions)
        causal_mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(
            1, 1, max_seq_len, max_seq_len
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self,
        x: torch.Tensor,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass for Multi-Head Causal Self-Attention.

        Args:
            x: Input tensor of shape (B, T, d_model)
            output_attentions: If True, returns attention probability tensor of shape (B, h, T, T)

        Returns:
            out: Context output tensor of shape (B, T, d_model)
            attn_weights: Attention matrix (B, h, T, T) if output_attentions=True, else None
        """
        B, T, d = x.size()
        assert d == self.d_model, f"Expected input dimension {self.d_model}, got {d}"
        assert T <= self.max_seq_len, f"Sequence length {T} exceeds max {self.max_seq_len}"

        # Step 1: Linear projections for Q, K, V
        # Shape: (B, T, d_model)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # Step 2: Multi-head Reshape and Transpose
        # Reshape: (B, T, d_model) -> (B, T, n_heads, d_k)
        # Transpose: (B, T, n_heads, d_k) -> (B, n_heads, T, d_k)
        q = q.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        k = k.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)
        v = v.view(B, T, self.n_heads, self.d_k).transpose(1, 2)  # (B, h, T, d_k)

        # Step 3: Scaled Dot-Product Attention Scores
        # Q @ K^T computes pairwise dot products between queries and keys.
        # Shape: (B, h, T, d_k) @ (B, h, d_k, T) -> (B, h, T, T)
        # Scaling by 1 / sqrt(d_k) prevents dot products from exploding in variance.
        scale = 1.0 / math.sqrt(self.d_k)
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (B, h, T, T)

        # Step 4: Additive Causal Masking
        # Mask future positions (where causal_mask == 0) with a large negative constant (-1e9)
        # so that softmax assigns strictly 0 probability to future positions.
        mask_slice = self.causal_mask[:, :, :T, :T]  # (1, 1, T, T)
        scores = scores.masked_fill(mask_slice == 0, float("-1e9"))

        # Step 5: Softmax along Key dimension (last dimension)
        # Produces valid probability distribution over past and current positions: sum_j A_{ij} = 1
        attn_weights = F.softmax(scores, dim=-1)  # (B, h, T, T)

        # Apply attention dropout
        attn_probs = self.attn_dropout(attn_weights)

        # Step 6: Compute Context Representation
        # Weighted sum of values: (B, h, T, T) @ (B, h, T, d_k) -> (B, h, T, d_k)
        context = torch.matmul(attn_probs, v)

        # Step 7: Transpose back and Concatenate Heads
        # Transpose: (B, h, T, d_k) -> (B, T, h, d_k)
        # Contiguous flatten: (B, T, h, d_k) -> (B, T, d_model)
        context = context.transpose(1, 2).contiguous().view(B, T, self.d_model)

        # Step 8: Output Linear Projection & Residual Dropout
        out = self.out_proj(context)
        out = self.resid_dropout(out)

        if output_attentions:
            return out, attn_weights
        return out, None
