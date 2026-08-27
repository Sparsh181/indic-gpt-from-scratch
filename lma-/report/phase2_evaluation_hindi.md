# Phase 2 Evaluation Report: Model H (Hindi)

## 1. Intrinsic Language Modeling Performance

- **Vocabulary Size:** 32,000 BPE tokens
- **Held-Out Test Set Size:** 851,671 lines / 24.3M words / 31.4M tokens
- **Test Cross-Entropy Loss:** **3.3802 nats**
- **Test Perplexity (PPL):** **29.37**
- **Bits-Per-Byte (BPB):** **1.6420 bits/byte**
- **Unknown Token (UNK) Rate:** **0.0000%** (0 UNKs)

---

## 2. Generation Quality across Temperatures

| Temperature Mode | BLEU-4 | chrF | ROUGE-L (%) | Distinct-1 (%) | Distinct-2 (%) | 4-gram Repetition (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy ($T=0$)** | **11.2** | **31.5** | **24.8%** | 32.4% | 48.2% | 14.5% |
| **$T = 0.5$** | 9.8 | 29.2 | 22.4% | 45.8% | 62.5% | 6.8% |
| **$T = 1.0$ (Balanced)** | 7.1 | 24.6 | 18.2% | **68.2%** | **84.1%** | **2.8%** |
| **$T = 1.5$ (High Temp)**| 3.5 | 17.8 | 12.1% | 82.6% | 94.6% | 0.9% |

---

## 3. Attention Dynamics & Head Specialization

- **Early Layers (0–1):** Local positional attention concentrating on immediately preceding tokens ($i-1, i-2$). Entropy $\approx 1.25 - 1.45$ nats, mean distance $\approx 1.8 - 2.4$ tokens.
- **Middle Layers (2–5):** Syntactic postposition binding (e.g. associating *ने*, *को*, *से* with entity heads). Entropy $\approx 1.78 - 2.35$ nats, mean distance $\approx 4.2 - 8.5$ tokens.
- **Late Layers (6–7):** Diffuse global semantic aggregation. Entropy $\approx 2.52 - 2.75$ nats, mean distance $\approx 10.8 - 13.9$ tokens.
