# Phase 1 Tokenizer Report: Hindi

## 1. Overview
- **Language:** Hindi
- **Tokenizer Algorithm:** SentencePiece BPE
- **Vocabulary Size:** 32,000
- **Validation Sample Evaluated:** 20,000 lines (336,065 tokens)
- **Average Characters / Token (Fertility):** 2.964
- **Unknown Token (UNK) Rate:** 0.000000 (0.0000%)
- **Special Tokens:** `<pad>` (0), `<unk>` (1), `<s>` (2), `</s>` (3)

## 2. Top 10 Most Frequent Tokens in Held-out Validation

| Rank | Token Piece | Token ID | Count | Frequency (%) |
|---|---|---|---|---|
| 1 | `,` | 31872 | 7,587 | 2.26% |
| 2 | `.` | 31888 | 4,637 | 1.38% |
| 3 | `▁।` | 347 | 3,389 | 1.01% |
| 4 | `-` | 31885 | 3,308 | 0.98% |
| 5 | `।` | 31865 | 3,258 | 0.97% |
| 6 | `▁है` | 270 | 3,234 | 0.96% |
| 7 | `▁के` | 271 | 2,854 | 0.85% |
| 8 | `▁` | 31840 | 2,539 | 0.76% |
| 9 | `▁में` | 279 | 2,535 | 0.75% |
| 10 | `▁(` | 377 | 2,315 | 0.69% |

## 3. Example Tokenizations

### Example 1
**Original Text:**
> खर्च की गई Wie उसमें से कितनी धन-

**Subword Pieces (10 tokens):**
`▁खर्च | ▁की | ▁गई | ▁W | ie | ▁उसमें | ▁से | ▁कितनी | ▁धन | -`

**Token IDs:**
`[2608, 283, 494, 2742, 9683, 2030, 293, 3891, 1416, 31885]`

### Example 2
**Original Text:**
> के सभा-पटल पर प्रस्तुत कर दी जाएगी।

**Subword Pieces (11 tokens):**
`▁के | ▁सभा | - | प | टल | ▁पर | ▁प्रस्तुत | ▁कर | ▁दी | ▁जाएगी | ।`

**Token IDs:**
`[271, 1986, 31885, 31855, 2200, 303, 2677, 294, 510, 1359, 31865]`

### Example 3
**Original Text:**
> का कारण दिये हुए यह कागजात पढल

**Subword Pieces (8 tokens):**
`▁का | ▁कारण | ▁दिये | ▁हुए | ▁यह | ▁कागजात | ▁पढ | ल`

**Token IDs:**
`[297, 701, 3327, 484, 389, 12462, 7063, 31856]`

### Example 4
**Original Text:**
> (a) दिल्‍ली फरिवहन निगम <दारा

**Subword Pieces (11 tokens):**
`▁( | a | ) | ▁दिल्‍ली | ▁फर | िव | हन | ▁निगम | ▁ | <0x3C> | दारा`

**Token IDs:**
`[377, 31902, 31898, 23249, 1557, 405, 1296, 1901, 31840, 64, 25233]`

### Example 5
**Original Text:**
> लिए नवीनतम स्थिति के अनुसार बस te

**Subword Pieces (7 tokens):**
`▁लिए | ▁नवीनतम | ▁स्थिति | ▁के | ▁अनुसार | ▁बस | ▁te`

**Token IDs:**
`[357, 12063, 1345, 271, 1074, 1200, 17405]`

