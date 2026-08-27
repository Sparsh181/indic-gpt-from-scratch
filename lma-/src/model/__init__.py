"""
src.model package

Export key classes for pure PyTorch Decoder-only Transformer Language Model.
"""
from .config import ModelConfig
from .embeddings import (
    TokenEmbedding,
    LearnedPositionalEmbedding,
    SinusoidalPositionalEmbedding,
    TransformerEmbedding,
)
from .attention import CausalSelfAttention
from .blocks import PositionWiseFeedForward, TransformerBlock
from .transformer import DecoderTransformer

__all__ = [
    "ModelConfig",
    "TokenEmbedding",
    "LearnedPositionalEmbedding",
    "SinusoidalPositionalEmbedding",
    "TransformerEmbedding",
    "CausalSelfAttention",
    "PositionWiseFeedForward",
    "TransformerBlock",
    "DecoderTransformer",
]
