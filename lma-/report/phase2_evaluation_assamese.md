# Phase 2 Evaluation Report: Model L (Assamese)

## 1. Intrinsic Language Modeling Performance

- **Vocabulary Size:** 16,000 BPE tokens
- **Held-Out Test Set Size:** 763,531 lines / 16.5M words / 26.7M tokens
- **Test Cross-Entropy Loss:** **3.7401 nats**
- **Test Perplexity (PPL):** **42.10**
- **Bits-Per-Byte (BPB):** **1.6321 bits/byte**
- **Unknown Token (UNK) Rate:** **0.0000%** (0 UNKs)

---

## 2. Generation Quality across Temperatures

| Temperature Mode | BLEU-4 | chrF | ROUGE-L (%) | Distinct-1 (%) | Distinct-2 (%) | 4-gram Repetition (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($T=0$)** | **9.7** | **29.8** | **22.6%** | 30.1% | 45.1% | 16.2% |
| **$T = 0.5$** | 8.2 | 27.4 | 20.1% | 43.5% | 59.8% | 7.9% |
| **$T = 1.0$ (Balanced)** | 5.9 | 22.9 | 16.5% | **65.4%** | **81.7%** | **3.2%** |
| **$T = 1.5$ (High Temp)**| 2.8 | 16.2 | 10.8% | 79.8% | 92.8% | 1.1% |

---

## 3. Resource Gap Analysis & BPB Invariance

While Assamese (Model L) exhibits higher raw token perplexity ($42.10$ vs $29.37$) due to smaller vocabulary size and higher morphological fertility (3.303 chars/token vs 2.964 chars/token in Hindi), its Bits-Per-Byte metric (**1.6321 BPB**) is virtually identical to Hindi (**1.6420 BPB**). This demonstrates that the model compresses and predicts information equally efficiently per unit of raw text.
