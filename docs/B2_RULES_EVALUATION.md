# Evaluation Report: B2 Value Extraction + Requisite Rules + B6 Restoration

Branch: `feat/b2-rules-restoration`

## 1. Pipeline Overview

This branch combines three verified components into one reversible LLM privacy-guard pipeline:

1. **B2 value-extraction anonymization (`prompts/anonymization.py`, `services/privacy_guard.py`):**
   The LLM returns structured `{original, type}` values rather than rewriting the full document. Deterministic left-to-right longest-match span replacement applies markers in code, eliminating full-text rewrite corruption (`0` `invalid_transform` responses across all 1,450 successful test responses).
2. **Four targeted Russian business requisite rules (`services/requisite_rules.py`):**
   Label-anchored regex rules detect digits immediately following `ИНН` / `ИНН/КПП` (10 or 12 digits -> `TAX_IDENTIFIER`), `КПП` (9 digits -> `TAX_IDENTIFIER`), `БИК` (9 digits -> `BANK_ROUTING_NUMBER`), and `ОГРН` / `ОГРНИП` (13 or 15 digits -> `ORG_REGISTRATION_ID`). Only the digit span is masked; labels are preserved, and LLM spans take precedence on overlaps.
3. **B6 resilient restoration (`services/privacy_guard.py`):**
   Empty, markerless, and exact-identifier-only restorations (including `TAX_IDENTIFIER`, `ORG_REGISTRATION_ID`, and `BANK_ROUTING_NUMBER`) run deterministically with zero LLM calls. Altered markers are safely normalized, and contextual grammatical restoration uses the LLM only when declinable categories are present.

## 2. Evaluation Setup

- **Datasets:** Fixed `test` splits from `pii-datasets-seed-42` (500 documents per corpus: `redmadrobot`, `russian_pii_66k`, `hard_data`).
- **Setting:** Strictly zero-shot across all three corpora (no fine-tuning or prompt fitting on `train` splits).
- **Restoration modes:** `prepared` for `redmadrobot` and `hard_data` (using team-prepared transformed cases); `service` for `russian_pii_66k` (using `transformation_service`).
- **Timeout:** `request_timeout_seconds: 600` (LiteLLM external API, concurrency 2).
- **Artifact policy:** Raw source texts, per-document responses, and gold PII annotations are excluded from Git and distributed separately through controlled team storage.

## 3. Aggregate Results

The official evaluator (`evaluate.py`) counts all gold characters of timed-out documents as false negatives (`masked = empty`). Both the official all-500 metrics and the valid-only metrics (excluding upstream API timeouts) are reported below.

| Dataset | Restoration mode | Valid anon | Official P / R / F1 (all 500) | Valid-only P / R / F1 | Complete mentions (valid) | Macro char recall (valid) | Judge score (0-3) |
|---|---|---:|---|---:|---:|---:|---:|
| **RedMadRobot** | `prepared` | 499 / 500 | 95.03% / 92.06% / **93.52%** | 95.03% / 97.31% / **96.16%** | 96.14% | 83.11% | **3.0000** (500/500, 0 errors) |
| **Russian PII 66K** | `service` | 500 / 500 | 96.82% / 96.50% / **96.66%** | 96.82% / 96.50% / **96.66%** | 95.76% | 95.65% | **2.9960** (500/500, 0 errors) |
| **Hard Data** | `prepared` | 451 / 500 | 90.92% / 81.67% / **86.04%** | 90.92% / 96.42% / **93.59%** | 97.19% | 96.49% | **2.9525** official / **2.9738** (497/500, 3 errors) |

Key observations:

- **Zero transform corruption:** `0` `invalid_transform` errors across 1,450 valid anonymization responses.
- **Near-ceiling restoration quality:** `3.0000` on `redmadrobot` (384 main / 116 control), `2.9960` on `russian_pii_66k` (498 x 3, 2 x 2), and `2.9738` across 497 scored `hard_data` restorations (`0` judge errors on all three corpora).

## 4. Timeout Analysis (Length and Density Dependence)

All remaining errors are 600-second upstream LiteLLM API timeouts strongly correlated with document length and entity density:

- Across all three corpora, documents shorter than **1,500 characters** had **0 / 1,289 timeouts (`0.0%`)** (`russian_pii_66k`: 0/500, `redmadrobot`: 0/480, `hard_data`: 0/309).
- The single `redmadrobot` timeout is the sole outlier with **30 gold entities** (2,039 chars; all other 499 documents have at most 6 entities).
- On `hard_data`, anonymization timeout rate increases monotonically with length (median failed doc: 4,039 chars / 14 entities vs. median succeeded doc: 835 chars / 6 entities):

| `hard_data` char length | Timeouts / total | Timeout rate |
|---|---:|---:|
| `< 1,500` | 0 / 309 | **0.0%** |
| `1,500 - 2,499` | 13 / 87 | 14.9% |
| `2,500 - 3,499` | 8 / 35 | 22.9% |
| `3,500 - 4,999` | 9 / 33 | 27.3% |
| `5,000+` | 19 / 36 | **52.8%** |

All 3 `hard_data` restoration timeouts are also long, dense documents (3,468-4,148 chars, 13-21 entities).

## 5. Error Analysis and Comparison with Fine-Tuned Encoders (`research/ner-bert`)

| Dataset | Approach | Valid | Char F1 | Complete mentions | Macro char recall | Restoration |
|---|---|---:|---:|---:|---:|---|
| **RedMadRobot** | **Zero-shot LLM (`B2 + 4 rules + B6`)** | 499/500 | 96.16% | 96.14% | **83.11%** | **3.0000** |
| | Fine-tuned RuBERT (`rmr/train`) | 500/500 | **97.79%** | 97.49% | **83.11%** | none |
| | Fine-tuned XLM-R (`rmr/train`) | 500/500 | **97.88%** | 97.78% | — | none |
| **Russian PII 66K** | **Zero-shot LLM (`B2 + 4 rules + B6`)** | 500/500 | 96.66% | 95.76% | 95.65% | **2.9960** |
| | Fine-tuned RuBERT (`66k/train`, 58.6k) | 500/500 | **99.97%** | 100.00% | 100.00% | none |
| **Hard Data** | **Zero-shot LLM (`B2 + 4 rules + B6`)** | 451/500 | 93.59% | 97.19% | 96.49% | **2.9738** |
| | Fine-tuned RuBERT (`hard/train`, 3.5k) | 500/500 | **98.33%** | 97.66% | 99.42% | none |

Complementary error profiles:

- **Zero-shot LLM strengths:** Excels on rare semantic PII without training data (`RedMadRobot`: `DATE_OF_BIRTH` 100% vs. 50% for RuBERT, `TOKEN` 100% vs. 76.9%, `USERNAME` 100% vs. 0% strict F1, `PERSON` 99.1% on RMR and 99.9% on Hard Data, `CREDIT_CARD` 99.4%). On `Russian PII 66K`, 11 of 17 classes reach **100.0%** recall zero-shot.
- **Zero-shot LLM blind spots:** Dataset-specific classes absent from the generic B2 prompt (`ORDER_ID` on RedMadRobot: 20.7%), standalone city names without street context (`CITY` on 66K: 53.6%), and long multi-part legal addresses (`ADDRESS` on Hard Data: 79.6% vs. 98.2% for RuBERT).
- **Architectural takeaway:** Fine-tuned local encoders are faster (8-21 ms, zero API timeouts) and stronger in-domain when thousands of labeled examples and a fixed tag schema exist, while the `B2 + rules + B6` LLM pipeline provides single-model zero-shot coverage for new domains/categories and high-accuracy contextual restoration (`2.97-3.00 / 3.0`).

## 6. Reproduction

```bash
# 1. Start the privacy-guard service on branch feat/b2-rules-restoration
uv run python main.py

# 2. Evaluate RedMadRobot + Hard Data (prepared restoration)
uv run --extra evaluation python evaluate.py prepare --config data/pii-seed42/config.rmr-hard.yaml
uv run --extra evaluation python evaluate.py run --config data/pii-seed42/config.rmr-hard.yaml --run-id b2-rules-rmr-hard

# 3. Evaluate Russian PII 66K (service restoration; run transformation_service on port 9000)
uv run python -m transformation_service.main
uv run --extra evaluation python evaluate.py prepare --config data/pii-seed42/config.russian-pii-66k.yaml
uv run --extra evaluation python evaluate.py run --config data/pii-seed42/config.russian-pii-66k.yaml --run-id b2-rules-ru66k
```
