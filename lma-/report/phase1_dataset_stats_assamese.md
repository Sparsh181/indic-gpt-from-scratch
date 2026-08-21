# Phase 1 Dataset Statistics Report: Assamese

## 1. Overview
- **Language:** Assamese
- **Target Corpus Size:** ~500M tokens
- **Manual Requirement:** $\ge 20\%$
- **Total Raw Words:** 495,047,879
- **Raw Manual Share:** 21.91%
- **Total Cleaned Subword Tokens:** 535,563,506 (Train: 482,201,319)

## 2. Corpus Sources & Composition

| Source Name | Category | Tokens (Whitespace) | Status / Logged At |
|---|---|---|---|
| `archive_org_bulk_assamese` | **Manual** | 61,530,399 | 2026-08-20T09:10:27.121269+00:00 |
| `archive_org_massive_assamese` | **Manual** | 43,782,041 | 2026-08-20T09:10:27.262773+00:00 |
| `as_news_bulk` | **Manual** | 80,908 | 2026-08-20T09:10:27.270636+00:00 |
| `as_wikipedia` | **Manual** | 535,928 | 2026-08-20T09:10:27.344920+00:00 |
| `as_wikisource` | **Manual** | 248,941 | 2026-08-20T09:10:27.375404+00:00 |
| `assamese_deep_news` | **Manual** | 2,307,256 | 2026-08-20T09:10:27.706528+00:00 |
| `fineweb2_assamese` | **Downloaded** | 87,387,343 | 2026-08-20T09:10:28.241146+00:00 |
| `hplt2_assamese` | **Downloaded** | 75,447,054 | 2026-08-20T09:10:28.646409+00:00 |
| `indiccorp_v2_as` | **Downloaded** | 2,432,644 | 2026-08-20T09:10:29.002526+00:00 |
| `indiccorp_v2_assamese` | **Downloaded** | 72,454,668 | 2026-08-20T09:10:29.383404+00:00 |
| `sangraha_verified_assamese` | **Downloaded** | 148,840,697 | 2026-08-20T09:10:30.023839+00:00 |

### Summary Table

| Category | Token Count | Percentage |
|---|---|---|
| **Manual Collection** | 108,485,473 | 21.91% |
| **Downloaded Public Corpora** | 386,562,406 | 78.09% |
| **Total** | 495,047,879 | 100.00% |

## 3. Dataset Splits (Cleaned Corpus)

| Split | Lines | Words | Subword Tokens | Split Share |
|---|---|---|---|---|
| Train | 13,743,558 | 297,935,406 | 482,201,319 | 90.0% |
| Validation | 763,531 | 16,466,634 | 26,635,537 | 5.0% |
| Test | 763,531 | 16,509,570 | 26,726,650 | 5.0% |
| **Total Cleaned** | **15,270,620** | **330,911,610** | **535,563,506** | **100.0%** |

## 4. Preprocessing & Cleaning Steps

1. **Unicode NFC Normalization:** Standardizes combined characters and diacritics via `unicodedata.normalize('NFC')` and `ftfy.fix_text`.
2. **Whitespace Normalization:** Collapses tabs, consecutive spaces, and line breaks into standard single spaces.
3. **Minimum Length Filtering:** Removes lines with fewer than 5 characters to eliminate noise.
4. **Script Ratio Filtering:** Enforces that $\ge 40\%$ of alphabetic characters belong to the target script (Bengali-Assamese).
5. **Fast Deduplication:** Hash-based deduplication (`xxhash`/`MD5`) to eliminate duplicate lines.
