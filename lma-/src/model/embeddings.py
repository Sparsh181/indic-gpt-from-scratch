"""
embeddings.py

Input representation module for Decoder-only Transformer LM.
Implements:
1. TokenEmbeddings: Maps discrete token ids to dense vectors in R^{d_model}.
2. LearnedPositionalEmbedding: Trainable absolute position embeddings.
3. SinusoidalPositionalEmbedding: Fixed sinusoidal position encodings.
4. TransformerEmbedding: Combines token + positional embeddings with dropout.
"""

import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    Maps integer token IDs to continuous vectors.
    Shape: (Batch, Seq_Len) -> (Batch, Seq_Len, d_model)
    """
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding(x)


class LearnedPositionalEmbedding(nn.Module):
    """
    Trainable absolute positional embeddings.
    Assigns an independent learned vector to each position t in [0, max_seq_len - 1].
    
    Max Sequence Length Constraint:
    Because positional vectors are indexed by discrete integers in [0, max_seq_len - 1],
    the model cannot process sequence lengths exceeding max_seq_len without resizing or
    interpolating the embedding table.
    """
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(max_seq_len, d_model)
        self.max_seq_len = max_seq_len

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions)


class SinusoidalPositionalEmbedding(nn.Module):
    """
    Deterministic sinusoidal position encodings (Vaswani et al., 2017).
    PE(pos, 2i)   = sin(pos / 10000^{2i / d_model})
    PE(pos, 2i+1) = cos(pos / 10000^{2i / d_model})
    """
    def __init__(self, max_seq_len: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.pe[positions]


class TransformerEmbedding(nn.Module):
    """
    Combines token embeddings with positional embeddings and applies embedding dropout.
    
    Mathematical Formulation:
        E(x, pos) = Dropout( TokenEmb(x) + PosEmb(pos) )
        
    Input Shape:
        x: (Batch, Seq_Len)
    Output Shape:
        (Batch, Seq_Len, d_model)
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        pos_emb_type: str = "learned",
        no_pos_emb: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.pos_emb_type = pos_emb_type
        self.no_pos_emb = no_pos_emb

        # Token embedding lookup table: (vocab_size, d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Positional embedding lookup
        if no_pos_emb or pos_emb_type == "none":
            self.pos_embedding = None
        elif pos_emb_type == "learned":
            self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        elif pos_emb_type == "sinusoidal":
            self.pos_embedding = SinusoidalPositionalEmbedding(max_seq_len, d_model)
        else:
            raise ValueError(f"Unknown pos_emb_type: {pos_emb_type}")

        # Embedding dropout
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, input_ids: torch.Tensor, position_ids: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            input_ids: LongTensor of shape (B, T)
            position_ids: Optional LongTensor of shape (B, T) or (T,)
        Returns:
            Tensor of shape (B, T, d_model)
        """
        B, T = input_ids.size()
        assert T <= self.max_seq_len, (
            f"Sequence length {T} exceeds maximum sequence length {self.max_seq_len}"
        )

        # 1. Token Embeddings: (B, T) -> (B, T, d_model)
        tok_emb = self.token_embedding(input_ids)

        # 2. Positional Embeddings: (T,) -> (1, T, d_model) -> broadcast to (B, T, d_model)
        if self.pos_embedding is not None:
            if position_ids is None:
                position_ids = torch.arange(0, T, dtype=torch.long, device=input_ids.device)
            pos_emb = self.pos_embedding(position_ids)
            if pos_emb.dim() == 2:
                pos_emb = pos_emb.unsqueeze(0)  # (1, T, d_model)
            x = tok_emb + pos_emb
        else:
            # Ablation mode: No positional embeddings injected
            x = tok_emb

        # 3. Apply Dropout
        return self.dropout(x)
