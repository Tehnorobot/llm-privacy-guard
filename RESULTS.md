# Experimental Results

[Overview](README.md) · [Methodology](METHODOLOGY.md) · [Error analysis](ERROR_ANALYSIS.md) · [Reproduction](REPRODUCE.md)

Scores in this document are percentages, except where specified
otherwise. Tables round for presentation; complete precision is
available in [summary.csv](results/summary.csv).

## 1. Selected models

| Dataset | Model | Run budget | Selected epoch | Validation entity F1 | Validation char F1 |
|---|---|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 16 | 13 | 90.65 | 96.68 |
| RedMadRobot | XLM-R | 16 | 9 | 88.64 | 97.86 |
| Russian PII 66K | RuBERT | 3 | 2 | 99.40 | 99.97 |
| Russian PII 66K | XLM-R | 3 | 2 | 95.70 | 99.81 |
| Hard Data | RuBERT | 4 | 4 | 95.34 | 97.86 |
| Hard Data | XLM-R | 4 | 3 | 92.06 | 97.74 |

The registry [selected_models.json](results/selected_models.json)
identifies each checkpoint, its base-model revision, its validation
scores and the fingerprints of the checkpoint and frozen data files.
No test-based ranking was used to choose the six models.

## 2. Test masking and entity recognition

| Dataset | Model | Char precision | Char recall | Char F1 | Complete mentions | Strict entity F1 | Entity macro F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 97.74 | 97.84 | 97.79 | 97.49 | 93.20 | 66.16 |
| RedMadRobot | XLM-R | 97.45 | 98.33 | 97.88 | 97.78 | 88.13 | 59.02 |
| Russian PII 66K | RuBERT | 99.94 | 100.00 | 99.97 | 100.00 | 99.19 | 98.37 |
| Russian PII 66K | XLM-R | 99.67 | 100.00 | 99.84 | 100.00 | 96.19 | 95.09 |
| Hard Data | RuBERT | 97.41 | 99.27 | 98.33 | 97.66 | 94.30 | 83.90 |
| Hard Data | XLM-R | 96.83 | 99.55 | 98.17 | 98.12 | 92.77 | 81.28 |

![Character-level masking quality](figures/02_masking_quality.png)

*Figure 1. Selected checkpoints. Bars start at 95%, not zero; gray tracks
end at 100%. The labels show the actual scores.*

RuBERT has higher strict typed-entity F1 on every corpus, but the
character-level comparison is less one-sided. XLM-R has slightly higher
character F1 on RedMadRobot and higher recall on RedMadRobot and Hard
Data. Both 66K models reach 100% character recall and complete mention
recall on that test set.

![Character and typed-entity scores across all experiments](figures/03_entity_character_gap.png)

*Figure 2. Open circles require exact boundaries and type; filled circles
measure coverage of gold characters. All eight runs are included.*

The two metrics answer different questions: a boundary discrepancy can
make the strict prediction incorrect while the private value remains
fully hidden. This effect is particularly visible with XLM-R's
SentencePiece tokenizer. Entity recognition still matters whenever the
type or exact extracted value is needed downstream.

## 3. Full comparison of eight training runs

| Dataset | Backbone | Epochs | Best epoch | Val entity F1 | Test char P | Test char R | Test char F1 | Test entity F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 8 | 6 | 89.80 | 97.17 | 98.28 | 97.72 | 91.49 |
| RedMadRobot | RuBERT | 16 | 13 | 90.65 | 97.74 | 97.84 | 97.79 | 93.20 |
| RedMadRobot | XLM-R | 8 | 8 | 85.58 | 96.94 | 98.84 | 97.88 | 87.66 |
| RedMadRobot | XLM-R | 16 | 9 | 88.64 | 97.45 | 98.33 | 97.88 | 88.13 |
| Russian PII 66K | RuBERT | 3 | 2 | 99.40 | 99.94 | 100.00 | 99.97 | 99.19 |
| Russian PII 66K | XLM-R | 3 | 2 | 95.70 | 99.67 | 100.00 | 99.84 | 96.19 |
| Hard Data | RuBERT | 4 | 4 | 95.34 | 97.41 | 99.27 | 98.33 | 94.30 |
| Hard Data | XLM-R | 4 | 3 | 92.06 | 96.83 | 99.55 | 98.17 | 92.77 |

The longer RedMadRobot runs improve validation strict F1 for both
architectures. The change in test character F1 is small: about +0.073
percentage points for RuBERT and +0.001 percentage points for XLM-R.
The 8-epoch XLM-R run has the highest observed RedMadRobot test character
recall (98.84%), but is not the final selected model under the
pre-existing validation strict-F1 rule. This distinction illustrates the
importance of choosing the selection criterion according to the task.

## 4. Learning dynamics and epoch budgets

![Validation strict typed-entity F1 by epoch](figures/04_validation_entity_f1.png)

*Figure 3. Solid curves denote the final selected runs. Dashed curves
are the remaining candidates. Stars indicate the selected checkpoint;
outlined circles indicate the best checkpoint of the other runs.
Each dataset has its own vertical scale.*

![Validation character F1 by epoch](figures/05_validation_character_f1.png)

*Figure 4. The checkpoint annotations are based on strict validation
F1, not on the character-F1 maximum.*

![Mean training loss on a logarithmic scale](figures/06_training_loss.png)

*Figure 5. Mean training loss by epoch; a smaller training loss does
not by itself imply improved validation performance.*

### RedMadRobot

The 16-epoch runs reach their selected checkpoints before the last
epoch (RuBERT at 13, XLM-R at 9). Strict validation performance becomes
less monotonic after the initial improvement. The test comparison
shows no substantial character-F1 advantage from the longer schedule.

### Russian PII 66K

Validation strict F1 is effectively near its observed plateau by epoch
2 (99.40% for RuBERT and 95.70% for XLM-R). Both decrease slightly at
epoch 3 even as training loss continues to fall. Character validation
F1 continues to improve marginally, but the absolute changes are very
small. Additional epochs are therefore a lower-priority hypothesis than
evaluating harder or independently sampled templates. The current
three-epoch run does not prove that no future training schedule could
improve performance.

### Hard Data

RuBERT's validation strict F1 increased from 92.03% to 94.63%, 94.97%
and 95.34% over epochs 1–4, with the maximum occurring at the last
observed epoch. This is the strongest candidate for a longer
6–8-epoch experiment with a new learning-rate schedule and a
validation-based stopping/selection rule. XLM-R's strict F1 peaked at
epoch 3 (92.06%) and declined slightly at epoch 4 (91.99%), despite
continuing loss reduction. Both models' epoch-4 character-validation
F1 is approximately 97.86%; the metric chosen for checkpoint selection
can affect privacy-oriented outcomes.

No longer Hard Data runs are included in these results. The
recommendation is a prospective experiment, not evidence that more
epochs will improve test quality.

## 5. Computational cost

All rows below use the same local MPS timing protocol described in
[METHODOLOGY.md](METHODOLOGY.md). Training time is elapsed time until
the test phase started; latency is measured separately using the
archived checkpoint.

| Dataset | Backbone | Epochs | Train + val (min) | Mean (ms) | Median (ms) | P95 (ms) | Docs/s |
|---|---|---:|---:|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 8 | 10.7 | 10.88 | 7.87 | 22.24 | 91.94 |
| RedMadRobot | RuBERT | 16 | 21.4 | 10.88 | 7.86 | 22.24 | 91.93 |
| RedMadRobot | XLM-R | 8 | 12.5 | 10.97 | 7.78 | 19.97 | 91.20 |
| RedMadRobot | XLM-R | 16 | 25.0 | 12.06 | 8.43 | 29.27 | 82.95 |
| Russian PII 66K | RuBERT | 3 | 46.1 | 8.16 | 7.81 | 10.41 | 122.58 |
| Russian PII 66K | XLM-R | 3 | 55.2 | 7.89 | 7.54 | 9.96 | 126.73 |
| Hard Data | RuBERT | 4 | 188.7 | 45.70 | 20.62 | 182.33 | 21.88 |
| Hard Data | XLM-R | 4 | 214.7 | 47.27 | 20.90 | 172.27 | 21.16 |

![Training and validation elapsed time](figures/07_training_time.png)

*Figure 6. The actual elapsed time varies strongly by corpus, window
count and epoch budget. Separate axes are used to keep the smaller
experiments readable.*

![Warmed local median and p95 latency](figures/08_inference_latency.png)

*Figure 7. Median and 95th-percentile latency for the six selected
checkpoints. The horizontal axis is logarithmic.*

RedMadRobot and 66K have median latency around 7.5–8.4 ms per document.
Hard Data's median is about 21 ms and its p95 is much larger,
approximately 172–182 ms, consistent with variable multi-window
document lengths. These timings do not establish production throughput
or an end-to-end speedup over the LLM-based service: such a comparison
must account for deployment hardware, HTTP overhead, concurrency,
document length and model loading policy.

## 6. Interpretation and next steps

- The six selected models establish strong within-corpus character-level
  masking baselines. RuBERT is particularly strong in exact typed
  recognition, whereas XLM-R can conceal more gold characters while
  removing more non-reference text.
- Privacy-first model selection should explicitly consider character
  recall and complete mention recall on validation, with a stated
  precision or utility constraint. It should not be retroactively
  optimized using these test scores.
- Prioritize review of names and addresses, then fully missed identifiers.
  See [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) for the actual error counts.
- A controlled longer RuBERT experiment on Hard Data and a frozen
  cross-domain evaluation are useful follow-ups. Comparisons against
  B0/B2 require identical document IDs, reference annotations, masking
  policy, metric rules and an explicitly reported common set of
  successful responses.

The results are descriptive single-seed comparisons; small differences
are not evidence of statistical significance or universal architectural
superiority.
