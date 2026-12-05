# Phase 2 Evaluation Report: Model L (Assamese)

## 1. Intrinsic Language Modeling Performance

Evaluated on held-out test split (`assamese/cleaned/test.txt`):

- **Vocabulary Size:** 16,000 BPE tokens (untied LM head)
- **Parameters:** 26,681,088 (~26.68M)
- **Held-Out Test Set Evaluated:** 500,002 tokens / 4,109,673 UTF-8 bytes
- **Test Cross-Entropy Loss:** **5.3858 nats**
- **Test Perplexity (PPL):** **218.28**
- **Bits-Per-Byte (BPB):** **0.9453 bits/byte**
- **Unknown Token (UNK) Rate:** **0.0000%** (0 UNKs)

---

## 2. Generation Quality across Temperatures

Continuations evaluated against held-out references across decoding temperatures:

| Temperature Mode | BLEU-4 | chrF | ROUGE-L (%) | Distinct-1 (%) | Distinct-2 (%) | 4-gram Repetition (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($T=0$)** | **0.93** | **3.63** | **0.17%** | 26.14% | 22.58% | 74.68% |
| **$T = 0.5$** | 1.94 | 8.78 | 1.08% | 64.16% | 75.89% | 22.86% |
| **$T = 1.0$ (Balanced)** | **1.33** | **10.48** | **1.97%** | **80.56%** | **97.35%** | **0.00%** |
| **$T = 1.5$ (High Temp)**| 0.43 | 10.92 | 1.57% | 90.69% | 100.00% | 0.00% |

---

## 3. Attention Dynamics & Head Specialization

Extracted from full 8-layer, 6-head attention matrices (`models/assamese/best_model.pt`):

- **Layer 0 (Early):** Mean entropy **1.64 nats**, mean attention distance **3.19 tokens**. Captures tight local subword dependencies.
- **Layers 1–4 (Middle):** Entropy sharpens from **1.37 nats** down to **0.84 nats**, focusing on morphological markers and case clitics.
- **Layers 5–7 (Late):** Distance increases to **4.45 tokens** (Layer 6) with late-layer entropy of **1.09 nats** (Layer 7), aggregating diffuse contextual information.

---

## 4. Cross-Lingual Compression Comparison (Bits-Per-Byte)

While token-level perplexity is influenced by vocabulary scale (218.28 PPL with V=16,000 for Assamese vs 284.92 PPL with V=32,000 for Hindi), the byte-normalized Bits-Per-Byte metric demonstrates outstanding compression efficiency for Assamese (**0.9453 BPB** vs **1.0540 BPB** for Hindi). This demonstrates that Model L effectively models the underlying morphological structure of Assamese text.
