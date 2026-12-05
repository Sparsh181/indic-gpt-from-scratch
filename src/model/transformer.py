"""
transformer.py

Decoder-only Transformer Language Model from scratch in pure PyTorch.
Contains:
1. Input Embeddings (Token + Positional + Dropout)
2. Stack of N Transformer Blocks
3. Final Layer Normalization
4. Output LM Head (Linear projection to vocabulary logits)
5. Weight Tying support
6. Causal language modeling objective (Cross-Entropy loss)
7. Autoregressive text generation with greedy, temperature, top-k, and top-p decoding.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union

from .config import ModelConfig
from .embeddings import TransformerEmbedding
from .blocks import TransformerBlock


class DecoderTransformer(nn.Module):
    """
    Monolingual Decoder-Only Transformer Language Model.
    Designed from first principles for ~25M parameter capacity.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # 1. Input Representation Layer
        self.embeddings = TransformerEmbedding(
            vocab_size=config.vocab_size,
            d_model=config.d_model,
            max_seq_len=config.max_seq_len,
            dropout=config.dropout,
            pos_emb_type=config.pos_emb_type,
            no_pos_emb=config.no_pos_emb,
        )

        # 2. Transformer Decoder Layer Stack
        self.blocks = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                n_heads=config.n_heads,
                d_ff=config.d_ff,
                max_seq_len=config.max_seq_len,
                dropout=config.dropout,
                attn_dropout=config.attn_dropout,
                norm_type=config.norm_type,
                layer_norm_eps=config.layer_norm_eps,
                activation=config.activation,
                bias=config.bias,
            )
            for _ in range(config.n_layers)
        ])

        # 3. Final Layer Normalization
        self.ln_f = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)

        # 4. Output Language Modeling Head: (B, T, d_model) -> (B, T, vocab_size)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 5. Weight Tying: Tie token embedding weights with output projection weights
        if config.tie_weights:
            self.lm_head.weight = self.embeddings.token_embedding.weight

        # 6. Initialize weights
        self.apply(self._init_weights)

        # Apply special scaled init to residual output projections (per GPT-2 paper)
        for pn, p in self.named_parameters():
            if pn.endswith("out_proj.weight") or pn.endswith("fc2.weight"):
                torch.nn.init.normal_(p, mean=0.0, std=config.init_std / math.sqrt(2 * config.n_layers))

    def _init_weights(self, module: nn.Module):
        """Gaussian weight initialization with mean 0.0 and std 0.02."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def get_num_params(self, non_embedding: bool = False) -> int:
        """
        Return the exact number of trainable parameters in the model.
        """
        n_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if non_embedding and self.embeddings.pos_embedding is not None:
            n_params -= self.embeddings.pos_embedding.weight.numel()
        return n_params

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
    ) -> Dict[str, Union[torch.Tensor, List[torch.Tensor], None]]:
        """
        Forward pass for causal language modeling.

        Args:
            input_ids: LongTensor of shape (Batch, Seq_Len)
            targets: Optional LongTensor of shape (Batch, Seq_Len) for target token prediction
            output_attentions: If True, returns attention weights for all layers

        Returns:
            Dictionary containing:
                - 'logits': Tensor of shape (Batch, Seq_Len, vocab_size)
                - 'loss': Cross-entropy scalar loss (if targets is provided)
                - 'attentions': List of attention tensors [(B, h, T, T)] per layer (if output_attentions=True)
        """
        B, T = input_ids.size()
        assert T <= self.config.max_seq_len, (
            f"Sequence length {T} exceeds maximum sequence length {self.config.max_seq_len}"
        )

        # 1. Forward through Input Embeddings: (B, T) -> (B, T, d_model)
        x = self.embeddings(input_ids)

        # 2. Forward through Stacked Transformer Blocks
        all_attentions = [] if output_attentions else None
        for block in self.blocks:
            x, attn_weights = block(x, output_attentions=output_attentions)
            if output_attentions:
                all_attentions.append(attn_weights)

        # 3. Final Layer Normalization
        x = self.ln_f(x)  # (B, T, d_model)

        # 4. Output Logits: (B, T, d_model) -> (B, T, vocab_size)
        logits = self.lm_head(x)

        # 5. Compute Causal Language Modeling Objective (Cross-Entropy Loss)
        loss = None
        if targets is not None:
            if targets.shape == logits.shape[:-1]:
                # Targets are already shifted causal labels (e.g. from dataset chunking: x = t[:-1], y = t[1:])
                loss = F.cross_entropy(
                    logits.reshape(-1, self.config.vocab_size),
                    targets.reshape(-1),
                    ignore_index=-100,
                )
            else:
                # Sequence length differs: standard causal shift by 1
                shift_logits = logits[..., :-1, :].contiguous()
                shift_targets = targets[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, self.config.vocab_size),
                    shift_targets.reshape(-1),
                    ignore_index=-100,
                )

        return {
            "logits": logits,
            "loss": loss,
            "attentions": all_attentions,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        repetition_penalty: float = 1.0,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation from input prefix tokens.

        Args:
            input_ids: LongTensor of shape (B, T_prompt)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature (0.0 for greedy decoding, >0 for stochastic)
            top_k: Top-k filtering threshold
            top_p: Top-p (nucleus) filtering threshold
            repetition_penalty: Multiplier penalty (>1.0 reduces token repetition)
            eos_token_id: Optional End-of-Sequence token id to terminate early

        Returns:
            Generated sequence tensor of shape (B, T_prompt + generated_len)
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Crop input context if it exceeds max_seq_len
            x_cond = input_ids if input_ids.size(1) <= self.config.max_seq_len else input_ids[:, -self.config.max_seq_len:]

            # Forward pass to get logits at the last position
            outputs = self.forward(x_cond)
            logits = outputs["logits"][:, -1, :]  # (B, vocab_size)

            # Apply repetition penalty if enabled
            if repetition_penalty != 1.0:
                for b in range(input_ids.size(0)):
                    for prev_token in set(input_ids[b].tolist()):
                        if logits[b, prev_token] < 0:
                            logits[b, prev_token] *= repetition_penalty
                        else:
                            logits[b, prev_token] /= repetition_penalty

            # Greedy decoding (temperature == 0.0)
            if temperature == 0.0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Scale logits by temperature
                logits = logits / temperature

                # Apply top-k filtering
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("Inf")

                # Apply top-p (nucleus) filtering
                if top_p is not None and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    # Remove tokens with cumulative probability above threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    # Shift indices to the right to keep the first token above threshold
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    logits[indices_to_remove] = -float("Inf")

                # Sample from resulting probability distribution
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            # Append generated token to sequence
            input_ids = torch.cat((input_ids, next_token), dim=1)

            # Early stopping on EOS token
            if eos_token_id is not None and (next_token == eos_token_id).all():
                break

        return input_ids
