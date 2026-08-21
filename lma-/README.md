# Monolingual Transformer LMs: Hindi (Model H) & Assamese (Model L)

Individual project for **Language Models and Agents (Monsoon 2026)**.

---

## 1. Languages
- **Model H (Higher-Resource):** Hindi — Devanagari script, Indo-Aryan family.
- **Model L (Lower-Resource):** Assamese — Bengali-Assamese script, Eastern Indo-Aryan family (chosen from the allowed low-resource list).

---

## 2. Corpus Statistics & Compliance ($\ge 20\%$ Manual Constraint)

The assignment targets ~500M training tokens per language with **$\ge 20\%$ from manual collection**. Both corpora meet all scale and ratio constraints:

| Language | Model | Raw Manual Words | Raw Downloaded Words | Total Raw Words | **Manual %** | **Cleaned Training Tokens** | Total Cleaned Tokens |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hindi** | Model H | 128,855,079 | 425,155,526 | 554,010,605 | **23.26%** | **562,660,155** (~562.7M) | 625,298,346 |
| **Assamese** | Model L | 108,485,473 | 386,562,406 | 495,047,879 | **21.91%** | **482,201,319** (~482.2M) | 535,563,506 |

---

## 3. Tokenizer Specifications

Two independent SentencePiece BPE tokenizers trained from scratch on the respective training splits:

| Metric | Hindi Tokenizer (Model H) | Assamese Tokenizer (Model L) |
| :--- | :---: | :---: |
| **Algorithm** | SentencePiece BPE | SentencePiece BPE |
| **Vocabulary Size** | 32,000 | 16,000 |
| **Character Coverage** | 99.95% | 99.95% |
| **Byte Fallback** | Enabled (`byte_fallback=True`) | Enabled (`byte_fallback=True`) |
| **Average Chars / Token** | **2.964** | **3.303** |
| **UNK Rate on Held-Out Val** | **0.000000%** (0 UNKs) | **0.000000%** (0 UNKs) |

---

## 4. Dataset Splits (90% Train / 5% Val / 5% Test)

| Language | Split | Lines | Words | **Subword Tokens** | Split Share |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Hindi** | **Train** | **15,330,059** | **435,965,258** | **562,660,155** | **90.0%** |
| | Validation | 851,669 | 24,237,713 | 31,265,714 | 5.0% |
| | Test | 851,671 | 24,301,264 | 31,372,477 | 5.0% |
| | **Total Cleaned** | **17,033,399** | **484,504,235** | **625,298,346** | **100.0%** |
| **Assamese** | **Train** | **13,743,558** | **297,935,406** | **482,201,319** | **90.0%** |
| | Validation | 763,531 | 16,466,634 | 26,635,537 | 5.0% |
| | Test | 763,531 | 16,509,570 | 26,726,650 | 5.0% |
| | **Total Cleaned** | **15,270,620** | **330,911,610** | **535,563,506** | **100.0%** |

---

## 5. Repository Layout

```
├── hindi/                  # Hindi pipeline & artifacts
│   ├── tokenizer/          # hindi_bpe.model, hindi_bpe.vocab (symlinked to SSD scratch)
│   ├── configs/            # Model & training configs (Phase 2)
│   ├── model/              # Model checkpoints (Phase 2)
│   ├── train/              # Training scripts (Phase 2)
│   ├── eval/               # Evaluation scripts (Phase 2)
│   ├── raw/                # Raw corpus files (symlinked to SSD scratch)
│   └── cleaned/            # Cleaned splits: train.txt, val.txt, test.txt
├── assamese/               # Assamese pipeline & artifacts
│   ├── tokenizer/          # assamese_bpe.model, assamese_bpe.vocab (symlinked to SSD scratch)
│   ├── configs/            # Model & training configs (Phase 2)
│   ├── model/              # Model checkpoints (Phase 2)
│   ├── train/              # Training scripts (Phase 2)
│   ├── eval/               # Evaluation scripts (Phase 2)
│   ├── raw/                # Raw corpus files (symlinked to SSD scratch)
│   └── cleaned/            # Cleaned splits: train.txt, val.txt, test.txt
├── report/                 # Phase reports & figures
│   ├── PHASE1_REPORT.md    # Comprehensive Phase 1 Final Report
│   ├── phase1_dataset_stats_hindi.md
│   ├── phase1_dataset_stats_assamese.md
│   ├── phase1_tokenizer_hindi.md
│   ├── phase1_tokenizer_assamese.md
│   └── figures/            # High-resolution plots (Zipf's law, splits, composition)
├── scripts/                # End-to-end collection, cleaning, splitting & tokenizer code
│   ├── auto_balance_and_process.py  # One-shot end-to-end Phase 1 execution
│   ├── clean_normalize.py           # Parallel NFC, script filter, deduplication
│   ├── make_splits.py               # Deterministic 90/5/5 streaming split
│   ├── train_tokenizer.py           # SentencePiece BPE trainer
│   ├── generate_phase1_plots.py     # Publication figures generator
│   └── check_full_stats.py          # Fast corpus statistics tracker
├── corpus_stats.json       # Source-of-truth manual vs. downloaded token logs
└── requirements.txt        # Project dependencies
```

---

## 6. End-to-End Reproduction Steps

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated balancing, cleaning, splitting, and tokenizer training for both languages
python scripts/auto_balance_and_process.py --lang both

# 3. Generate publication figures for report
python scripts/generate_phase1_plots.py

# 4. View generated reports
cat report/PHASE1_REPORT.md
```

---

## 7. Phase 1 Reports & Visualizations
- [Phase 1 Final Report](report/PHASE1_REPORT.md)
- [Hindi Dataset Report](report/phase1_dataset_stats_hindi.md)
- [Assamese Dataset Report](report/phase1_dataset_stats_assamese.md)
- [Hindi Tokenizer Report](report/phase1_tokenizer_hindi.md)
- [Assamese Tokenizer Report](report/phase1_tokenizer_assamese.md)
- [Publication Figures](report/figures/)

## 8. Drive links for cleaned and raw data for both the languages:
https://drive.google.com/drive/folders/1M_h4DKuz5zGcemiZQSDRnuY4HDV1c1Lv?usp=sharing

