# Phase 1 Dataset Statistics Report: Hindi

## 1. Overview
- **Language:** Hindi
- **Target Corpus Size:** ~500M tokens
- **Manual Requirement:** $\ge 20\%$
- **Total Raw Words:** 554,010,605
- **Raw Manual Share:** 23.26%
- **Total Cleaned Subword Tokens:** 625,298,346 (Train: 562,660,155)

## 2. Corpus Sources & Composition

| Source Name | Category | Tokens (Whitespace) | Status / Logged At |
|---|---|---|---|
| `archive_org_bulk_hindi` | **Manual** | 128,290,148 | 2026-08-20T08:55:03.877334+00:00 |
| `fineweb2_hindi` | **Downloaded** | 126,395,970 | 2026-08-20T08:55:04.556912+00:00 |
| `hi_news_bulk` | **Manual** | 564,931 | 2026-08-20T08:55:04.620650+00:00 |
| `hplt2_hindi` | **Downloaded** | 130,064,221 | 2026-08-20T08:55:05.210003+00:00 |
| `indiccorp_v2_hi` | **Downloaded** | 4,855,974 | 2026-08-20T08:55:05.871356+00:00 |
| `sangraha_verified_hindi` | **Downloaded** | 163,839,361 | 2026-08-20T08:55:06.590207+00:00 |

### Summary Table

| Category | Token Count | Percentage |
|---|---|---|
| **Manual Collection** | 128,855,079 | 23.26% |
| **Downloaded Public Corpora** | 425,155,526 | 76.74% |
| **Total** | 554,010,605 | 100.00% |

## 3. Dataset Splits (Cleaned Corpus)

| Split | Lines | Words | Subword Tokens | Split Share |
|---|---|---|---|---|
| Train | 15,330,059 | 435,965,258 | 562,660,155 | 90.0% |
| Validation | 851,669 | 24,237,713 | 31,265,714 | 5.0% |
| Test | 851,671 | 24,301,264 | 31,372,477 | 5.0% |
| **Total Cleaned** | **17,033,399** | **484,504,235** | **625,298,346** | **100.0%** |

## 4. Preprocessing & Cleaning Steps

1. **Unicode NFC Normalization:** Standardizes combined characters and diacritics via `unicodedata.normalize('NFC')` and `ftfy.fix_text`.
2. **Whitespace Normalization:** Collapses tabs, consecutive spaces, and line breaks into standard single spaces.
3. **Minimum Length Filtering:** Removes lines with fewer than 5 characters to eliminate noise.
4. **Script Ratio Filtering:** Enforces that $\ge 40\%$ of alphabetic characters belong to the target script (Devanagari).
5. **Fast Deduplication:** Hash-based deduplication (`xxhash`/`MD5`) to eliminate duplicate lines.
