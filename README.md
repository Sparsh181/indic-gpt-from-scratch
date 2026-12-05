# Indic GPT from Scratch: Hindi & Assamese Language Models

Two **26.7M-parameter GPT-style language models** for Hindi and Assamese. I wrote everything from first principles in **pure PyTorch**, from corpus collection to reasoning finetuning: no `nn.Transformer`, no Hugging Face model classes.

The project compares a **higher-resource** language (Hindi, Devanagari script) with a **lower-resource** one (Assamese, Bengali–Assamese script). Both models have exactly the same parameter count and were trained the same way on about 500M tokens each.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![SentencePiece](https://img.shields.io/badge/Tokenizer-SentencePiece%20BPE-4B8BBE)
![SLURM](https://img.shields.io/badge/Cluster-SLURM%20GPU-555555)

---

## Highlights

- **Transformer written from scratch.** Multi-head causal self-attention with an explicit additive mask, Pre-LayerNorm blocks, GELU feed-forward layers, learned positional embeddings, and optional weight tying. Built only from `nn.Linear`, `nn.Embedding`, `nn.LayerNorm` and `nn.Dropout`.
- **Causality checked by tests.** `scripts/verify_causal_mask.py` changes future tokens and checks that past logits stay *exactly* the same (max difference 0.0). It also checks that attention weights on future tokens are 0 and that no gradient reaches future positions.
- **A ~1B-token corpus built from scratch.** Crawlers and cleaners for Archive.org, news sites, Wikipedia and Wikisource, combined with FineWeb-2, HPLT v2, Sangraha and IndicCorp v2. The pipeline does Unicode/script normalisation, deduplication (xxhash) and deterministic 90/5/5 splits. Over 20% of each corpus was collected by hand rather than downloaded.
- **Custom tokenizers.** SentencePiece BPE with a 32k vocabulary (Hindi) and a 16k vocabulary (Assamese), with 0.00% unknown tokens on held-out text.
- **Exact parameter match.** Both models have **26,681,088** parameters. The Hindi model ties its input and output embeddings (32k vocab); the Assamese model has a separate output layer (16k vocab).
- **GPU training on a SLURM cluster.** AdamW, cosine learning-rate schedule with warmup, mixed precision (AMP), gradient accumulation and clipping, and checkpoints that can resume training.
- **Reasoning finetuning with no leakage.** A synthetic benchmark in each native script, with separate pools of names and objects for training and testing. Finetuning raised Hindi exact-match accuracy from **4.7% to 49.7%** on unseen entities.
- **Interpretability.** Attention heatmaps, and attention entropy and distance per layer, before and after finetuning.

---

## Architecture

```
tokens ─► token embedding (V×384) + learned positional embedding (512×384)
        ─► 8 × [ LayerNorm ─► 6-head causal self-attention ─► residual
                 LayerNorm ─► FFN 384→1536→384 (GELU)      ─► residual ]
        ─► final LayerNorm ─► LM head (tied to embeddings for Hindi)
        ─► next-token logits
```

| | Hindi model | Assamese model |
|---|:---:|:---:|
| Layers / heads / d_model / d_ff | 8 / 6 / 384 / 1536 | 8 / 6 / 384 / 1536 |
| Context length | 512 | 512 |
| Vocabulary (SentencePiece BPE) | 32,000 | 16,000 |
| Weight tying | yes | no |
| **Trainable parameters** | **26,681,088** | **26,681,088** |

Code: [`src/model/attention.py`](src/model/attention.py), [`blocks.py`](src/model/blocks.py), [`embeddings.py`](src/model/embeddings.py), [`transformer.py`](src/model/transformer.py)

---

## Data

| Language | Raw words | Cleaned training tokens | Collected by hand | Avg chars / token |
|---|---:|---:|---:|---:|
| Hindi | 554.0M | 562.7M | 23.3% | 2.96 |
| Assamese | 495.0M | 482.2M | 21.9% | 3.30 |

Sources: Archive.org bulk text, crawled news, Wikipedia and Wikisource (collected by hand), plus FineWeb-2, HPLT v2, Sangraha-verified and IndicCorp v2 (downloaded). The cleaned Hindi corpus is public on Hugging Face: [`sparks18/lma-hindi-dataset`](https://huggingface.co/datasets/sparks18/lma-hindi-dataset).

---

## Results

### Pretraining (20k steps, ~328M tokens seen per model, one GPU)

| Model | Test loss (nats) | Perplexity | Bits per byte |
|---|:---:|:---:|:---:|
| Hindi | 5.652 | 284.9 | 1.054 |
| Assamese | 5.386 | 218.3 | 0.945 |

<p align="center"><img src="report/figures/training_loss_curves.png" width="49%"> <img src="report/figures/perplexity_curves.png" width="49%"></p>

Generated text was also scored with ROUGE-L, chrF, BLEU-4, distinct-n and repetition rate at temperatures 0, 0.5, 1.0 and 1.5. At T = 1.0 the Hindi model reaches chrF 16.6, distinct-2 of 89.9% and only 8.2% repeated 4-grams (see [`report/eval_results_*.json`](report/)).

### Reasoning finetuning (exact match on held-out entities, 100 test questions per category)

Three synthetic task types: **transitive ordering** (A > B, B > C → who is largest?), **numeric comparison**, and **multi-hop inequality chaining**. All names and objects in the test set are absent from the training set.

| Task | Hindi pretrained | Hindi finetuned | Assamese pretrained | Assamese finetuned |
|---|:---:|:---:|:---:|:---:|
| Transitive ordering | 4% | **48%** | 30% | 0% |
| Numeric comparison | 9% | **38%** | 20% | 0% |
| Multi-hop chaining | 1% | **63%** | 2% | **72%** |
| **Average** | 4.7% | **49.7%** | 17.3% | 24.0% |

<p align="center"><img src="report/figures/reasoning_accuracy_comparison.png" width="85%"></p>

**What this shows.** The Hindi model improved on every task. The Assamese model made the biggest single jump (multi-hop chaining, 2% → 72%). On tasks that require copying a new name from the prompt, however, it overfit: it kept producing names it had seen in training instead of the unseen test names. This is the kind of failure you would expect from a model with less pretraining data.

### Attention after finetuning

Early layers keep their local diagonal (n-gram) attention patterns. Later layers focus sharply on the comparison words and the entities in the premises. Mean attention entropy in Hindi layer 5 fell from **1.36 to 0.91 nats** after finetuning.

<p align="center"><img src="report/figures/attention_reasoning_comparison_hindi.png" width="80%"></p>

---

## Repository layout

```
├── src/
│   ├── model/        # config, embeddings, causal attention, transformer blocks, decoder LM
│   ├── train/        # token-packing dataset, trainer (AMP, cosine LR, checkpointing)
│   ├── eval/         # perplexity / BPB, generation metrics, attention analysis
│   └── reasoning/    # reasoning-finetuning dataset
├── scripts/          # corpus crawlers & cleaning, tokenizer training, pretraining / finetuning /
│                     # evaluation runners, SLURM jobs, plotting, causal-mask verification
├── hindi/ assamese/  # per-language configs, tokenizers, reasoning splits, entrypoints
├── models/           # training logs, metrics and configs (checkpoints are not in git)
└── report/           # write-ups for each phase, JSON results, 21 figures
```

---

## Quick start

```bash
pip install -r requirements.txt

# Check that the attention mask never leaks future tokens
python scripts/verify_causal_mask.py

# Pretrain (expects cleaned corpora under hindi/cleaned, assamese/cleaned)
python src/train/train.py --lang hindi --max_steps 20000 --batch_size 16 --grad_accum_steps 2
python src/eval/evaluate.py --lang hindi --checkpoint models/hindi/best_model.pt

# Reasoning benchmark: generate data, finetune, evaluate, analyse attention
python scripts/generate_reasoning_data.py
python scripts/run_finetune_reasoning.py --lang hindi --max_steps 600 --batch_size 16
python scripts/evaluate_reasoning.py --lang both
python scripts/compare_attention_reasoning.py --lang both
```

On a SLURM cluster, submit from the repository root: `sbatch scripts/train_hindi.sbatch`, `sbatch scripts/finetune_ada.sbatch`.

---

## Reports

A detailed write-up of each stage is in [`report/`](report/): [data & tokenizers](report/PHASE1_REPORT.md), [pretraining & evaluation](report/PHASE2_REPORT.md), and [reasoning finetuning & attention analysis](report/PHASE3_REPORT.md) ([PDF](report/PHASE3_REPORT.pdf)).

---

*Built by Sparsh Bhartia as the individual project for the Language Models and Agents course at IIIT Hyderabad (Monsoon 2026).*
