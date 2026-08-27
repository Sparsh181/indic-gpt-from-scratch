#!/usr/bin/env python3
"""
verify_causal_mask.py

Empirical verification of Causal Attention Masking (Requirement 2.1).

This script performs two rigorous empirical proofs:
1. Output Logits Invariance:
   Given input sequence X = [x_0, x_1, ..., x_t, x_{t+1}, ..., x_{T-1}]:
   We modify tokens at future positions t+1, t+2, ..., T-1 while keeping tokens 0..t fixed.
   We compute logits for both sequences and assert that the logits at position t remain
   STRICTLY IDENTICAL (maximum absolute difference == 0.0 within float precision).

2. Gradient Flow Invariance:
   We compute the gradient of the loss at position t with respect to future input embeddings at t+1...
   and assert that future tokens receive exactly ZERO gradient (dL / dX_{t+k} = 0 for k > 0).

Usage:
    python scripts/verify_causal_mask.py
"""

import sys
import torch
import torch.nn.functional as F
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.model import ModelConfig, DecoderTransformer


def verify_logits_invariance(model: DecoderTransformer, seq_len: int = 32, pivot_t: int = 15):
    """
    Empirically verifies that changing tokens at positions > pivot_t does NOT change
    the model predictions (logits) at positions <= pivot_t.
    """
    print("=" * 70)
    print("TEST 1: Empirical Causal Invariance Test on Output Logits")
    print("=" * 70)

    model.eval()
    vocab_size = model.config.vocab_size

    # Sequence A: Random tokens
    torch.manual_seed(42)
    seq_A = torch.randint(low=1, high=vocab_size, size=(1, seq_len))

    # Sequence B: Identical to Sequence A for positions 0..pivot_t,
    # but completely random / perturbed for future positions (pivot_t + 1 .. seq_len - 1)
    seq_B = seq_A.clone()
    seq_B[0, pivot_t + 1:] = torch.randint(low=1, high=vocab_size, size=(seq_len - pivot_t - 1,))

    print(f"Sequence Length: {seq_len}")
    print(f"Pivot Position t: {pivot_t}")
    print(f"Tokens 0..{pivot_t} are IDENTICAL in Seq A and Seq B.")
    print(f"Tokens {pivot_t + 1}..{seq_len - 1} are DIFFERENT in Seq A and Seq B.")

    with torch.no_grad():
        out_A = model(seq_A)
        logits_A = out_A["logits"]  # (1, seq_len, vocab_size)

        out_B = model(seq_B)
        logits_B = out_B["logits"]  # (1, seq_len, vocab_size)

    # Check differences at positions 0..pivot_t (Past and present)
    past_diff = (logits_A[0, :pivot_t + 1, :] - logits_B[0, :pivot_t + 1, :]).abs().max().item()
    print(f"\n[Check 1] Max absolute logit difference at positions <= {pivot_t}: {past_diff:.10e}")

    # Check differences at positions pivot_t + 1 .. seq_len - 1 (Future)
    future_diff = (logits_A[0, pivot_t + 1:, :] - logits_B[0, pivot_t + 1:, :]).abs().max().item()
    print(f"[Check 2] Max absolute logit difference at positions > {pivot_t}: {future_diff:.6f}")

    # Assertion
    assert past_diff < 1e-5, f"FAILED: Causal mask leak! Past logit diff: {past_diff}"
    assert future_diff > 1e-2, f"Warning: Future tokens produced no difference ({future_diff})"

    print("\n[PASSED] Strict causal invariance verified! Changing future tokens has ZERO effect on past logits.")


def verify_attention_matrix_masking(model: DecoderTransformer, seq_len: int = 16):
    """
    Empirically inspects the attention matrix A_{i, j} to verify that A_{i, j} == 0 for all j > i.
    """
    print("\n" + "=" * 70)
    print("TEST 2: Attention Weight Upper-Triangle Zero Verification")
    print("=" * 70)

    model.eval()
    dummy_input = torch.randint(1, 1000, (1, seq_len))
    with torch.no_grad():
        out = model(dummy_input, output_attentions=True)
        attentions = out["attentions"]

    for layer_idx, attn in enumerate(attentions):
        # attn: (1, n_heads, seq_len, seq_len)
        # Upper triangle without diagonal: positions where j > i
        upper_tri = torch.triu(attn[0], diagonal=1)
        max_upper = upper_tri.max().item()
        print(f"Layer {layer_idx}: Maximum upper-triangular attention weight = {max_upper:.10e}")
        assert max_upper == 0.0, f"Layer {layer_idx} has non-zero attention in future positions! Max: {max_upper}"

    print("\n[PASSED] All attention layers have strictly 0.0 attention weight on future tokens.")


def verify_gradient_isolation(model: DecoderTransformer, seq_len: int = 16, pivot_t: int = 8):
    """
    Verifies that the loss evaluated at position pivot_t does NOT propagate gradients
    to embeddings at positions > pivot_t.
    """
    print("\n" + "=" * 70)
    print("TEST 3: Backward Gradient Flow Isolation Test")
    print("=" * 70)

    model.train()
    model.zero_grad()

    # Create dummy embeddings directly with requires_grad
    input_ids = torch.randint(1, 1000, (1, seq_len))
    tok_emb = model.embeddings.token_embedding(input_ids)
    tok_emb.retain_grad()

    # Forward pass manually using embeddings
    pos_ids = torch.arange(0, seq_len, dtype=torch.long, device=input_ids.device)
    pos_emb = model.embeddings.pos_embedding(pos_ids).unsqueeze(0)
    x = model.embeddings.dropout(tok_emb + pos_emb)

    for block in model.blocks:
        x, _ = block(x)
    x = model.ln_f(x)
    logits = model.lm_head(x)  # (1, seq_len, vocab_size)

    # Compute loss ONLY at pivot_t
    target = torch.randint(1, 1000, (1,))
    loss_pivot = F.cross_entropy(logits[:, pivot_t, :], target)
    loss_pivot.backward()

    # Check gradients of tok_emb
    grad = tok_emb.grad[0]  # (seq_len, d_model)
    past_grad_norm = grad[:pivot_t + 1].norm().item()
    future_grad_norm = grad[pivot_t + 1:].norm().item()

    print(f"Gradient Norm on past positions (0..{pivot_t}): {past_grad_norm:.6f}")
    print(f"Gradient Norm on future positions ({pivot_t + 1}..{seq_len - 1}): {future_grad_norm:.10e}")

    assert future_grad_norm == 0.0, f"FAILED: Gradient leaked to future tokens! Norm: {future_grad_norm}"
    print("\n[PASSED] Zero backward gradient leakage to future positions confirmed.")


if __name__ == "__main__":
    print("Running Causal Attention Verification Suite...\n")
    config = ModelConfig(
        vocab_size=1000,
        d_model=128,
        n_layers=4,
        n_heads=4,
        d_ff=512,
        max_seq_len=64,
    )
    model = DecoderTransformer(config)

    verify_logits_invariance(model, seq_len=32, pivot_t=15)
    verify_attention_matrix_masking(model, seq_len=16)
    verify_gradient_isolation(model, seq_len=16, pivot_t=8)

    print("\n" + "*" * 70)
    print("ALL CAUSAL MASKING TESTS COMPLETED SUCCESSFULLY!")
    print("*" * 70)
