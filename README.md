# Local PII Detection with Transformer Encoders

**RuBERT vs. XLM-RoBERTa · an experimental study within LLM Privacy Guard**

## Overview

This study evaluates whether locally fine-tuned token classifiers can
identify personally identifiable information (PII) and provide the
character spans needed for deterministic text masking. It investigates
the detection component, not the complete reversible delegation system.
No external LLM calls were used in training or NER evaluation.

Two pretrained encoders were fine-tuned independently on each of three
fixed datasets: RedMadRobot, Russian PII 66K and Hard Data. Eight full
training runs produced six validation-selected checkpoints. Each run was
evaluated on the same 500 held-out documents of its corpus. All 4,000
archived test outputs were independently rescored as actual text
replacements, and local inference reproduced every archived prediction.

## Main results

Scores are percentages. Models were selected by validation strict entity
micro-F1, not by their test scores.

| Dataset | RuBERT char F1 | XLM-R char F1 | RuBERT entity F1 | XLM-R entity F1 |
|---|---:|---:|---:|---:|
| RedMadRobot | 97.79 | **97.88** | **93.20** | 88.13 |
| Russian PII 66K | **99.97** | 99.84 | **99.19** | 96.19 |
| Hard Data | **98.33** | 98.17 | **94.30** | 92.77 |

![Character-level quality across the three datasets](figures/02_masking_quality.png)

*Figure 1. Validation-selected checkpoints. The plots use a magnified
95–100% range; the numerical values are the actual percentages.*

The main observations are:

- Both encoders perform substantially better on character coverage
  than on exact typed spans. Tokenization and entity boundaries matter.
- RuBERT has higher strict typed-entity F1 on all three sets, but XLM-R
  has higher character recall on RedMadRobot and Hard Data.
- Both models cover every annotated test character on Russian PII 66K;
  this near-ceiling result does not establish generalization beyond that
  synthetic corpus.
- On the reference Apple Silicon machine, median warmed per-document
  inference is approximately 8 ms for RedMadRobot and 66K, and 21 ms for
  Hard Data. These are local timings, not service/API latency.

## Reading guide

For local testing, see [Testing a checkpoint](REPRODUCE.md#testing-a-checkpoint).
The standalone `predict.py` script returns typed character spans from an
extracted checkpoint. It does not require the service or the evaluation pipeline.

| Document | What it contains |
|---|---|
| [METHODOLOGY.md](METHODOLOGY.md) | Data, architectures, preprocessing, training, model selection and evaluation |
| [RESULTS.md](RESULTS.md) | Complete experimental comparison, learning curves, timings and interpretation |
| [ERROR_ANALYSIS.md](ERROR_ANALYSIS.md) | False positives, false negatives, entity categories and failure patterns |
| [REPRODUCE.md](REPRODUCE.md) | [Model archive inventory](REPRODUCE.md#model-archives), training settings and figure generation |

Browse the [figure gallery](figures/index.html) for all 16 figures in PNG
and SVG. Machine-readable evidence is provided in
[summary.csv](results/summary.csv), [by_type.csv](results/by_type.csv)
and [selected_models.json](results/selected_models.json), together with
per-run configurations and training histories in [results/experiments/](results/experiments/).

## Scope and artifact policy

The evaluation measures masking against a fixed reference annotation.
It does not establish resistance to indirect re-identification or
measure grammatical restoration, model integration, downstream agent
utility or end-to-end delegating-agent safety. These remain separate
evaluation questions for LLM Privacy Guard.

The report contains aggregate metrics, model/checkpoint fingerprints,
training logs and figures. Raw source documents, per-document masking
journals, PII mappings and model weights are retained in the restricted
local experiment directories, rather than distributed with this report.
