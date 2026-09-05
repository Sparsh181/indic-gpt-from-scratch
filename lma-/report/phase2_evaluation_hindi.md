# Phase 2 Evaluation Report: Model H (Hindi)

## 1. Intrinsic Language Modeling Performance

Evaluated on held-out test split (`hindi/cleaned/test.txt`):

- **Vocabulary Size:** 32,000 BPE tokens (weight-tied)
- **Parameters:** 26,681,088 (~26.68M)
- **Held-Out Test Set Evaluated:** 500,002 tokens / 3,868,390 UTF-8 bytes
- **Test Cross-Entropy Loss:** **5.6522 nats**
- **Test Perplexity (PPL):** **284.92**
- **Bits-Per-Byte (BPB):** **1.0540 bits/byte**
- **Unknown Token (UNK) Rate:** **0.0000%** (0 UNKs)

---

## 2. Generation Quality across Temperatures

Continuations evaluated against held-out references across decoding temperatures:

| Temperature Mode | BLEU-4 | chrF | ROUGE-L (%) | Distinct-1 (%) | Distinct-2 (%) | 4-gram Repetition (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($T=0$)** | **1.62** | **11.71** | **2.47%** | 33.16% | 18.25% | 82.76% |
| **$T = 0.5$** | 1.88 | 11.97 | 2.48% | 51.64% | 53.61% | 38.22% |
| **$T = 1.0$ (Balanced)** | **2.49** | **16.60** | **4.00%** | **75.57%** | **89.88%** | **8.16%** |
| **$T = 1.5$ (High Temp)**| 1.74 | 16.21 | 3.37% | 78.00% | 97.95% | 1.25% |

---

## 3. Attention Dynamics & Head Specialization

Extracted from full 8-layer, 6-head attention matrices (`models/hindi/best_model.pt`):

- **Layer 0 (Early):** Mean entropy **1.59 nats**, mean attention distance **3.33 tokens**. High diagonal weight concentration acting as local n-gram feature aggregators.
- **Layers 1–4 (Middle):** Entropy focuses down from **1.34 nats** to **0.91 nats**, capturing localized grammatical dependencies and postposition structures.
- **Layers 5–7 (Late):** Attention distance broadens to **4.64 tokens** (Layer 6) with entropy at **1.18 nats** (Layer 7), aggregating longer-range semantic representations for final token projection.
