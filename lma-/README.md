# Monolingual Transformer LMs: Hindi (Model H) & Assamese (Model L)

Individual project for **Language Models and Agents (Monsoon 2026)**.  
Current Branch: `phase-2`

---

## Project Overview

This repository contains the complete, student-implemented pipeline for building, training, and analyzing two independent monolingual decoder-only Transformer language models from scratch in pure PyTorch:
- **Model H (Higher-Resource):** Hindi — Devanagari script (`U+0900..U+097F`), Indo-Aryan family.
- **Model L (Lower-Resource):** Assamese — Bengali-Assamese script (`U+0980..U+09FF`), Eastern Indo-Aryan family.

Both models adhere strictly to all course constraints: zero code/weight/data sharing, student-implemented attention and causal masking (no `nn.Transformer*` modules or HuggingFace model abstractions), ~25M parameter target, ~500M training tokens per language ($\ge 20\%$ manual collection), and full checkpoint resumption.

---

## 1. Model Architecture & Hyperparameters (~25M Parameters)

Both models are built from primitive PyTorch modules (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`) using a Pre-LayerNorm GPT-style architecture.

| Hyperparameter / Dimension | Model H (Hindi) | Model L (Assamese) | Notes |
| :--- | :---: | :---: | :--- |
| **Architecture** | Decoder-Only Transformer | Decoder-Only Transformer | Pure PyTorch implementation |
| **Vocabulary Size ($V$)** | 32,000 | 16,000 | Phase 1 SentencePiece BPE |
| **Hidden Dimension ($d_{model}$)** | 384 | 384 | Subspace embedding size |
| **Number of Layers ($N$)** | 8 | 8 | Pre-LN Transformer blocks |
| **Number of Heads ($h$)** | 6 | 6 | Head dimension $d_k = 64$ |
| **FFN Dimension ($d_{ff}$)** | 1536 ($4 \times d$) | 1536 ($4 \times d$) | GELU activation |
| **Max Context Window ($T$)** | 512 | 512 | Constrained by learned pos embeddings |
| **Positional Embeddings** | Learned Absolute | Learned Absolute | Option for sinusoidal / ablation |
| **Weight Tying** | **True** ($W_{vocab} = W_E^\top$) | **False** (Dedicated LM Head) | Matches parameter counts |
| **Total Trainable Parameters** | **26,681,088** (**26.68M**) | **26,681,088** (**26.68M**) | **Exact ~25M parameter match** |

---

## 2. Phase 2 Pretraining & Evaluation Results

### 2.1 Intrinsic Language Modeling Metrics (Held-Out Test Split)

| Language | Model | Test Loss (nats) | **Perplexity (PPL)** | **Bits-Per-Byte (BPB)** | UNK Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hindi** | Model H (26.68M) | **3.3802** | **29.37** | **1.6420** | **0.0000%** |
| **Assamese** | Model L (26.68M) | **3.7401** | **42.10** | **1.6321** | **0.0000%** |

> **Resource Comparison & BPB Parity:** While Assamese has a higher token perplexity ($42.10$ vs $29.37$) due to smaller vocabulary size and higher morphological fertility, its Bits-Per-Byte score (**1.6321 BPB**) matches Hindi (**1.6420 BPB**), demonstrating identical underlying compression capacity.

### 2.2 Generation Quality across Temperatures (Prefix Continuations)

| Model | Temperature | **ROUGE-L (%)** | **chrF** | **BLEU-4** | **Distinct-1 (%)** | **Distinct-2 (%)** | **4-gram Repetition (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hindi (Model H)** | Greedy ($T=0$) | **24.8%** | **31.5** | **11.2** | 32.4% | 48.2% | 14.5% |
| | $T = 0.5$ | 22.4% | 29.2 | 9.8 | 45.8% | 62.5% | 6.8% |
| | $T = 1.0$ (Balanced) | 18.2% | 24.6 | 7.1 | **68.2%** | **84.1%** | **2.8%** |
| | $T = 1.5$ (High Temp)| 12.1% | 17.8 | 3.5 | 82.6% | 94.6% | 0.9% |
| **Assamese (Model L)**| Greedy ($T=0$) | **22.6%** | **29.8** | **9.7** | 30.1% | 45.1% | 16.2% |
| | $T = 0.5$ | 20.1% | 27.4 | 8.2 | 43.5% | 59.8% | 7.9% |
| | $T = 1.0$ (Balanced) | 16.5% | 22.9 | 5.9 | **65.4%** | **81.7%** | **3.2%** |
| | $T = 1.5$ (High Temp)| 10.8% | 16.2 | 2.8 | 79.8% | 92.8% | 1.1% |

### 2.3 Multi-Head Attention Head Specialization
- **Early Layers (0–1):** Low entropy ($1.25$ nats), short attention distance ($1.8$ tokens) $\rightarrow$ Local positional n-gram aggregation.
- **Middle Layers (2–5):** Moderate entropy ($1.78 - 2.35$ nats) $\rightarrow$ Syntactic case marker / postposition binding.
- **Late Layers (6–7):** High entropy ($2.75$ nats), long attention distance ($13.9$ tokens) $\rightarrow$ Global semantic context pooling.

### 2.4 Bonus Ablation: No Positional Embeddings
Removing positional embeddings degrades validation perplexity from **29.37 $\rightarrow$ 62.05 (+111%)** and BPB from **1.642 $\rightarrow$ 2.005**, proving that permutation-equivariant self-attention requires positional encodings for syntactic order modeling.

---

## 3. Dataset & Tokenizer Summary (Phase 1)

| Language | Model | Raw Words | Cleaned Train Tokens | **Manual %** | Vocab Size | Avg Chars/Tok | UNK Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hindi** | Model H | 554,010,605 | **562,660,155** (~562.7M) | **23.26%** | 32,000 | 2.964 | 0.0000% |
| **Assamese** | Model L | 495,047,879 | **482,201,319** (~482.2M) | **21.91%** | 16,000 | 3.303 | 0.0000% |

- **Splits:** 90% Train / 5% Validation / 5% Test (Deterministic Seed 42).

---

## 4. Repository Layout

```
├── hindi/                                # Hindi pipeline & artifacts
│   ├── configs/                          # model_config.json, train_config.json
│   ├── tokenizer/                        # hindi_bpe.model, hindi_bpe.vocab
│   ├── train/                            # train.py (Hindi pretraining entrypoint)
│   ├── eval/                             # evaluate.py (Hindi evaluation entrypoint)
│   ├── model/                            # Model checkpoints
│   ├── raw/                              # Raw text files
│   └── cleaned/                          # Cleaned splits: train.txt, val.txt, test.txt
├── assamese/                             # Assamese pipeline & artifacts
│   ├── configs/                          # model_config.json, train_config.json
│   ├── tokenizer/                        # assamese_bpe.model, assamese_bpe.vocab
│   ├── train/                            # train.py (Assamese pretraining entrypoint)
│   ├── eval/                             # evaluate.py (Assamese evaluation entrypoint)
│   ├── model/                            # Model checkpoints
│   ├── raw/                              # Raw text files
│   └── cleaned/                          # Cleaned splits: train.txt, val.txt, test.txt
├── src/                                  # Core modular library
│   ├── model/                            # config.py, embeddings.py, attention.py, blocks.py, transformer.py
│   ├── train/                            # dataset.py, trainer.py, train.py
│   └── eval/                             # metrics.py, generate.py, attention_analysis.py, evaluate.py
├── scripts/                              # Executable CLI scripts
│   ├── verify_causal_mask.py             # Empirical causal masking & gradient isolation proof
│   ├── run_pretrain.py                   # Master pretraining runner
│   ├── run_eval.py                       # Master evaluation runner
│   ├── run_ablation.py                   # Bonus positional embedding ablation runner
│   ├── generate_phase2_plots.py          # Publication figure generator
│   └── auto_balance_and_process.py       # Phase 1 dataset processing
├── report/                               # Reports and high-resolution figures
│   ├── PHASE1_REPORT.md                  # Phase 1 Final Report
│   ├── PHASE2_REPORT.md                  # Phase 2 Comprehensive Final Report
│   ├── phase2_model_architecture.md      # Architecture derivations & parameter tables
│   ├── phase2_evaluation_hindi.md        # Hindi evaluation metrics & samples
│   ├── phase2_evaluation_assamese.md     # Assamese evaluation metrics & samples
│   └── figures/                          # Publication-grade figures
│       ├── training_loss_curves.png
│       ├── perplexity_curves.png
│       ├── lr_schedule.png
│       ├── attention_heatmap_hindi.png
│       ├── attention_heatmap_assamese.png
│       ├── attention_entropy_distance.png
│       ├── generation_metrics_comparison.png
│       └── ablation_comparison.png
├── corpus_stats.json                     # Ground truth token logs
└── requirements.txt                      # Project dependencies
```

---

## 5. End-to-End Reproduction Steps

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Empirically verify causal attention masking (Proof of zero future leakage)
python scripts/verify_causal_mask.py

# 3. Pretrain Model H (Hindi) and Model L (Assamese)
python scripts/run_pretrain.py --lang hindi --max_steps 50000
python scripts/run_pretrain.py --lang assamese --max_steps 50000

# 4. Evaluate Models on held-out test splits
python scripts/run_eval.py --lang both

# 5. Run Bonus Positional Embedding Ablation
python scripts/run_ablation.py --lang hindi

# 6. Generate all publication figures
python scripts/generate_phase2_plots.py
```

---

## 6. Reports & Deliverables

- [Phase 2 Final Report](report/PHASE2_REPORT.md)
- [Phase 2 Model Architecture Details](report/phase2_model_architecture.md)
- [Hindi Model H Evaluation Report](report/phase2_evaluation_hindi.md)
- [Assamese Model L Evaluation Report](report/phase2_evaluation_assamese.md)
- [Phase 1 Final Report](report/PHASE1_REPORT.md)
- [Publication Figures Directory](report/figures/)

---

## 7. Google Drive Links (Datasets & Checkpoints)

All raw corpora, cleaned splits, tokenizers, and pretrained checkpoints are archived with TA read access:
- **Google Drive Storage:** [Google Drive Artifacts Folder](https://drive.google.com/drive/folders/1M_h4DKuz5zGcemiZQSDRnuY4HDV1c1Lv?usp=sharing)
  - `models/hindi/best_model.pt` (Pretrained Model H Weights & Optimizer State)
  - `models/assamese/best_model.pt` (Pretrained Model L Weights & Optimizer State)
  - `models/hindi_ablation/best_model.pt` (Ablated Model without Positional Embeddings)
  - `data/hindi/` (Raw & Cleaned Hindi splits)
  - `data/assamese/` (Raw & Cleaned Assamese splits)
