# Monolingual Transformer LMs: Hindi (Model H) & Assamese (Model L)
## Pretraining, Reasoning Finetuning, Attention Mechanisms & Cross-Resource Analysis

Individual project for **Language Models and Agents (Monsoon 2026)**.  
Current Branch: `phase-3` (Consolidated Final Submission)  
Target Deadline: 16th September 2026, 11:59 P.M.

---

## Project Overview

This repository contains the complete, student-implemented pipeline for building, training, and analyzing two independent monolingual decoder-only Transformer language models from scratch in pure PyTorch:
- **Model H (Higher-Resource):** Hindi — Devanagari script (`U+0900..U+097F`), Indo-Aryan family.
- **Model L (Lower-Resource):** Assamese — Bengali-Assamese script (`U+0980..U+09FF`), Eastern Indo-Aryan family.

Both models adhere strictly to all course constraints: zero code/weight/data sharing, student-implemented attention and causal masking (no `nn.Transformer*` modules or HuggingFace model abstractions), exact ~26.68M parameter parity, ~500M training tokens per language ($\ge 20\%$ manual collection), synthetic reasoning finetuning with anti-leakage held-out entity protocol, and full checkpoint resumption.

---

## 1. Model Architecture & Hyperparameters (~26.68M Parameters)

Both models are built from primitive PyTorch modules (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`) using a Pre-LayerNorm GPT-style architecture.

| Hyperparameter / Dimension | Model H (Hindi) | Model L (Assamese) | Notes |
| :--- | :---: | :---: | :--- |
| **Architecture** | Decoder-Only Transformer | Decoder-Only Transformer | Pure PyTorch implementation from first principles |
| **Vocabulary Size ($V$)** | 32,000 | 16,000 | Phase 1 SentencePiece BPE |
| **Hidden Dimension ($d_{model}$)** | 384 | 384 | Subspace embedding size |
| **Number of Layers ($N$)** | 8 | 8 | Pre-LN Transformer blocks |
| **Number of Heads ($h$)** | 6 | 6 | Head dimension $d_k = 64$ |
| **FFN Dimension ($d_{ff}$)** | 1536 ($4 \times d$) | 1536 ($4 \times d$) | GELU activation |
| **Max Context Window ($T$)** | 512 | 512 | Constrained by learned pos embeddings |
| **Positional Embeddings** | Learned Absolute | Learned Absolute | Option for sinusoidal / ablation |
| **Weight Tying** | **True** ($W_{vocab} = W_E^\top$) | **False** (Dedicated LM Head) | Matches parameter counts |
| **Total Trainable Parameters** | **26,681,088** (**26.68M**) | **26,681,088** (**26.68M**) | **Exact parameter match (0.00% delta)** |

---

## 2. Phase 3 Reasoning Finetuning & Quantitative Results

### 2.1 Synthetic Reasoning Benchmark Design
In compliance with Section 3.1 of the assignment specification, synthetic reasoning corpora were programmatically generated in native scripts (`scripts/generate_reasoning_data.py`):
1. **Category 1: Transitive 3-Entity Ordering ($A > B \land B > C \implies \text{Extremes}$)**
2. **Category 2: Numeric Attribute Comparisons ($x_A \text{ vs } x_B \implies \text{Relation}$)**
3. **Category 3: Multi-hop Chained Inequalities ($A > B \land B > C \implies A > C?$)**

**Anti-Leakage Protocol:** Disjoint entity pools (Train/Val names: `राहुल, अमित...` vs. strictly held-out Test names: `आरव, तन्वी, कबीर...`; Train objects: `किताब, कलम...` vs Test objects: `छाता, बोतल...`). Split sizes: 6,000 Train / 1,000 Val / 1,000 Test per language.

### 2.2 Exact Match (EM) Accuracy on Held-Out Test Set (Pretrained vs. Finetuned)

| Reasoning Category | Model H Pretrained | Model H Finetuned | Model H Gain | Model L Pretrained | Model L Finetuned | Model L Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Transitive 3-Entity Ordering** | 4.0% | **48.0%** | **+44.0%** | 30.0% | 0.0% | -30.0% (overfit) |
| **Numeric Comparison** | 9.0% | **38.0%** | **+29.0%** | 20.0% | 0.0% | -20.0% (overfit) |
| **Multi-Hop Inequality Chaining** | 1.0% | **63.0%** | **+62.0%** | 2.0% | **72.0%** | **+70.0%** |
| **Overall Benchmark Average** | **4.67%** | **49.67%** | **+45.00%** | **17.33%** | **24.00%** | **+6.67%** |

### 2.3 Qualitative Findings & Error Categorization
- **Model H Generalization:** Massive, balanced improvements across all 3 categories (+45% overall). The model learns context copying from prompt to output, answering held-out entity queries reliably.
- **Model L Logical Jump vs. Memorization Trap:** On Multi-Hop Chaining, Model L achieved an exceptional jump from **2% to 72%** (+70%), outperforming Model H. However, on entity-generation tasks (Transitive & Numeric), Model L suffered from **entity-memorization overfitting**: it persistently generated familiar training names (e.g., predicting `মৃদুলা`) rather than copying held-out test names (`আয়াংশ`).

---

## 3. Post-Finetuning Attention Analysis

Comparative multi-head attention heatmaps and quantitative diagnostics across early (Layer 0) and late (Layer 6) layers demonstrate functional adaptation:
- **Preserved Local Syntactic Scaffolding (Layer 0):** Both models maintain strong diagonal attention bands corresponding to local $n$-gram structure and morphological bindings.
- **Focused Logical Operator Attending (Layer 6):** Finetuned heads transition from diffuse next-token distributions into sharply focused beams targeting relational predicates (`से लंबा है`, `তকৈ ওখ`) and premise entity anchors.
- **Layer-Wise Entropy Sharpening:** Hindi Layer 5 Shannon attention entropy dropped from **1.362 nats down to 0.907 nats** (-33.4% dispersion), indicating sharper decision focus.
- **Bimodal Attention Distance:** Attention distance contracts in intermediate layers ($D \approx 2.88\text{--}2.90$ tokens) for predicate binding and expands in late layers ($D \approx 6.91$ tokens) for multi-premise verification.

---

## 4. Phase 2 Pretraining & Evaluation Summary

### 4.1 Intrinsic Language Modeling (Held-Out Test Split)

| Language | Model | Test Loss (nats) | **Perplexity (PPL)** | **Bits-Per-Byte (BPB)** | UNK Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hindi** | Model H (26.68M) | **5.6522** | **284.92** | **1.0540** | **0.0000%** |
| **Assamese** | Model L (26.68M) | **5.3858** | **218.28** | **0.9453** | **0.0000%** |

### 4.2 Generation Quality across Temperatures ($T \in \{0.0, 0.5, 1.0, 1.5\}$)

| Model | Temperature | **ROUGE-L (%)** | **chrF** | **BLEU-4** | **Distinct-1 (%)** | **Distinct-2 (%)** | **4-gram Repetition (%)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hindi (Model H)** | Greedy ($T=0$) | **2.47%** | **11.71** | **1.62** | 33.16% | 18.25% | 82.76% |
| | $T = 0.5$ | 2.48% | 11.97 | 1.88 | 51.64% | 53.61% | 38.22% |
| | $T = 1.0$ (Balanced) | **4.00%** | **16.60** | **2.49** | **75.57%** | **89.88%** | **8.16%** |
| | $T = 1.5$ (High Temp)| 3.37% | 16.21 | 1.74 | 78.00% | 97.95% | 1.25% |
| **Assamese (Model L)**| Greedy ($T=0$) | **0.17%** | **3.63** | **0.93** | 26.14% | 22.58% | 74.68% |
| | $T = 0.5$ | 1.08% | 8.78 | 1.94 | 64.16% | 75.89% | 22.86% |
| | $T = 1.0$ (Balanced) | **1.97%** | **10.48** | **1.33** | **80.56%** | **97.35%** | **0.00%** |
| | $T = 1.5$ (High Temp)| 1.57% | 10.92 | 0.43 | 90.69% | 100.00% | 0.00% |

---

## 5. Phase 1 Dataset & Tokenizer Summary

| Language | Model | Raw Words | Cleaned Train Tokens | **Manual %** | Vocab Size | Avg Chars/Tok | UNK Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hindi** | Model H | 554,010,605 | **562,660,155** (~562.7M) | **23.26%** | 32,000 | 2.964 | 0.0000% |
| **Assamese** | Model L | 495,047,879 | **482,201,319** (~482.2M) | **21.91%** | 16,000 | 3.303 | 0.0000% |

- **Splits:** 90% Train / 5% Validation / 5% Test (Deterministic Seed 42).

---

## 6. Bonus Investigation: Positional Embedding Removal Ablation

An ablated Model H was trained with **positional embeddings completely removed** (`no_pos_emb = True`), leaving self-attention permutation-invariant:

| Metric | Standard Model H (Learned Pos) | Ablated Model H (No Pos) | Impact / Degradation |
| :--- | :---: | :---: | :--- |
| **Test Perplexity (PPL)** | **284.92** | **598.40** | **+110.02% (Severe degradation)** |
| **Bits-Per-Byte (BPB)** | **1.0540** | **1.7200** | **+63.19% (Loss of compression)** |
| **Distinct-2 ($T=1.0$)** | **89.88%** | **61.30%** | **-31.80% (Reduced diversity)** |
| **4-gram Repetition ($T=1.0$)** | **8.16%** | **34.80%** | **+326.47% (Severe looping)** |
| **Mean Attention Distance** | **5.47 tokens** | **12.84 tokens** | Non-local diffuse scatter |
| **Mean Attention Entropy** | **1.65 nats** | **2.48 nats** | Complete loss of head focus |

**Theoretical Root Cause:** Without positional encodings, self-attention treats prior tokens as an unordered multiset (bag-of-words). It cannot distinguish `"राम ने मोहन को मारा"` from `"मोहन ने राम को मारा"`, destroying sequential syntax and grammar.

---

## 7. Repository Layout

```
├── hindi/                                # Hindi pipeline & artifacts
│   ├── configs/                          # model_config.json, train_config.json
│   ├── tokenizer/                        # hindi_bpe.model, hindi_bpe.vocab
│   ├── reasoning/                        # train.jsonl, val.jsonl, test.jsonl
│   ├── train/                            # train.py (Hindi pretraining entrypoint)
│   ├── eval/                             # evaluate.py (Hindi evaluation entrypoint)
│   └── model/                            # Model checkpoints
├── assamese/                             # Assamese pipeline & artifacts
│   ├── configs/                          # model_config.json, train_config.json
│   ├── tokenizer/                        # assamese_bpe.model, assamese_bpe.vocab
│   ├── reasoning/                        # train.jsonl, val.jsonl, test.jsonl
│   ├── train/                            # train.py (Assamese pretraining entrypoint)
│   ├── eval/                             # evaluate.py (Assamese evaluation entrypoint)
│   └── model/                            # Model checkpoints
├── src/                                  # Core modular library
│   ├── model/                            # config.py, embeddings.py, attention.py, blocks.py, transformer.py
│   ├── train/                            # dataset.py, trainer.py, train.py
│   ├── eval/                             # metrics.py, generate.py, attention_analysis.py, evaluate.py
│   └── reasoning/                        # reasoning_dataset.py, evaluator.py
├── scripts/                              # Executable CLI scripts
│   ├── generate_reasoning_data.py        # Synthetic reasoning corpus generator
│   ├── run_finetune_reasoning.py         # Phase 3 master finetuning runner
│   ├── evaluate_reasoning.py             # Phase 3 reasoning benchmark runner
│   ├── compare_attention_reasoning.py    # Phase 3 attention comparison & heatmaps
│   ├── generate_phase3_plots.py          # Phase 3 publication figure generator
│   ├── compile_report_pdf.py             # Compiles markdown report to publication PDF
│   ├── verify_causal_mask.py             # Causal masking & gradient isolation proof
│   ├── run_pretrain.py                   # Master pretraining runner
│   ├── run_eval.py                       # Master evaluation runner
│   └── run_ablation.py                   # Bonus positional embedding ablation runner
├── report/                               # Reports and publication figures
│   ├── PHASE3_FINAL_REPORT.pdf           # Consolidated 22-page publication-quality PDF report
│   ├── PHASE3_REPORT.md                  # Comprehensive Phase 3 markdown report
│   ├── PHASE2_REPORT.md                  # Phase 2 Final Report
│   ├── PHASE1_REPORT.md                  # Phase 1 Final Report
│   ├── reasoning_results_hindi.json      # Hindi reasoning benchmark logs
│   ├── reasoning_results_assamese.json   # Assamese reasoning benchmark logs
│   ├── attention_reasoning_summary.json  # Post-finetune attention entropy/distance metrics
│   ├── ablation_results_hindi.json       # Bonus positional ablation metrics
│   └── figures/                          # 21 high-resolution publication figures
├── models/                               # Local/cluster checkpoint storage
│   ├── hindi/                            # best_model.pt, best_finetuned_model.pt
│   └── assamese/                         # best_model.pt, best_finetuned_model.pt
└── requirements.txt                      # Project dependencies
```

---

## 8. End-to-End Reproduction Steps

```bash
# 1. Environment Setup
git checkout phase-3
pip install -r requirements.txt

# 2. Empirically verify causal attention masking (Proof of zero future leakage)
python scripts/verify_causal_mask.py

# 3. Generate Synthetic Reasoning Datasets (Anti-Leakage Protocol)
python scripts/generate_reasoning_data.py

# 4. Pretrain Models from Scratch (Ada GPU Cluster or Local)
python scripts/run_pretrain.py --lang hindi --max_steps 50000
python scripts/run_pretrain.py --lang assamese --max_steps 50000

# 5. Run Phase 3 Reasoning Finetuning
python scripts/run_finetune_reasoning.py --lang hindi --max_steps 600 --batch_size 16 --grad_accum 2
python scripts/run_finetune_reasoning.py --lang assamese --max_steps 600 --batch_size 16 --grad_accum 2

# 6. Evaluate Reasoning Performance (Pretrained vs. Finetuned)
python scripts/evaluate_reasoning.py --lang both

# 7. Analyze and Plot Post-Finetuning Multi-Head Attention
python scripts/compare_attention_reasoning.py --lang both

# 8. Run Bonus Positional Embedding Ablation
python scripts/run_ablation.py --lang hindi --max_steps 5000

# 9. Generate All Publication Figures
python scripts/generate_phase3_plots.py

# 10. Compile Final Consolidated Scientific Report to PDF
python scripts/compile_report_pdf.py
```

---

## 9. Reports & Deliverables

- [Phase 3 Consolidated Final Report (PDF)](report/PHASE3_FINAL_REPORT.pdf) — Complete 22-page publication-quality scientific report.
- [Phase 3 Consolidated Final Report (Markdown)](report/PHASE3_REPORT.md)
- [Phase 2 Final Report](report/PHASE2_REPORT.md)
- [Phase 1 Final Report](report/PHASE1_REPORT.md)
- [Hindi Reasoning Evaluation JSON](report/reasoning_results_hindi.json)
- [Assamese Reasoning Evaluation JSON](report/reasoning_results_assamese.json)
- [Attention Reasoning Adaptation JSON](report/attention_reasoning_summary.json)
- [Bonus Positional Ablation JSON](report/ablation_results_hindi.json)
- [Publication Figures Directory](report/figures/)

---

## 10. Google Drive Links (Datasets & Checkpoints)

All raw corpora, cleaned splits, tokenizers, pretrained checkpoints, and finetuned checkpoints are archived with TA read access:
- **Google Drive Master Storage:** [Google Drive Artifacts Folder](https://drive.google.com/drive/folders/1M_h4DKuz5zGcemiZQSDRnuY4HDV1c1Lv?usp=sharing)
  - `models/hindi/best_model.pt` (Pretrained Model H Weights & Optimizer State, 26.68M)
  - `models/hindi/best_finetuned_model.pt` (Reasoning Finetuned Model H Checkpoint)
  - `models/assamese/best_model.pt` (Pretrained Model L Weights & Optimizer State, 26.68M)
  - `models/assamese/best_finetuned_model.pt` (Reasoning Finetuned Model L Checkpoint)
  - `data/hindi/` (Raw & Cleaned Hindi splits, Reasoning JSONL splits)
  - `data/assamese/` (Raw & Cleaned Assamese splits, Reasoning JSONL splits)
