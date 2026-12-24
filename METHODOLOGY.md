# Methodology

[Overview](README.md) · [Results](RESULTS.md) · [Error analysis](ERROR_ANALYSIS.md) · [Reproduction](REPRODUCE.md)

## 1. Research questions

1. How accurately can pretrained transformer encoders, after independent
   fine-tuning, identify PII on three fixed corpora?
2. How do RuBERT and XLM-RoBERTa compare in character coverage, exact typed
   entity recognition and the precision–recall trade-off?
3. What are the observed learning dynamics and local inference costs,
   including performance on longer documents?

The unit of inference is one complete text document. The target is a set
of typed character spans. The subsequent masking step replaces those
spans in code without rewriting any other part of the text.

## 2. Datasets and frozen splits

| Dataset | Train | Validation | Test | Test gold mentions | Train classes | Test classes |
|---|---:|---:|---:|---:|---:|---:|
| RedMadRobot | 2,107 | 234 | 500 | 677 | 17 | 15 |
| Russian PII 66K | 58,637 | 6,515 | 500 | 1,602 | 17 | 17 |
| Hard Data | 3,559 | 395 | 500 | 4,882 | 12 | 9 |

![Fixed data split sizes](figures/01_dataset_splits.png)

*Figure 1. The logarithmic vertical scale exposes the large differences
in training set size while keeping fixed test sizes visible.*

- **RedMadRobot:** team-reviewed version of
  [redmadrobot-rnd/pii_benchmark](https://huggingface.co/datasets/redmadrobot-rnd/pii_benchmark).
  It includes short PII examples and documents with no target annotations.
  The revised team annotations, rather than an arbitrary upstream
  snapshot, determine the evaluation reference.
- **Russian PII 66K:** Roman Khomutov's
  [wolframko/russian-pii-66k](https://huggingface.co/datasets/wolframko/russian-pii-66k),
  CC BY 4.0, adapted to the common character-span format with stable IDs
  and frozen splits. It contains short synthetic PII-bearing texts. The
  500 test examples were selected from annotated documents.
- **Hard Data:** a team-reviewed laboratory corpus, with much longer
  source texts and denser PII annotations. The frozen test set favors
  shorter and medium-length documents. External redistribution is not
  assumed to be authorized.

The team prepared the splits with seed 42. Each validation set is
approximately 10% of the original training partition. Validation
selection considered label presence, mention frequencies, length,
negative-document frequency and normalized-text/template uniqueness.
The three existing test sets were not modified during NER training.
All train/validation/test files carry SHA-256 fingerprints in the
[experiment configurations](results/experiments/). Each model uses
its own dataset's original class taxonomy; no cross-corpus label mapping
or joint training is performed.

The common JSONL format contains `id`, `text`, `entities` and
`ignore_regions`. Entity spans use zero-based, end-exclusive Python
character offsets. Documents with no PII are legitimate negative inputs.
Splits and character ranges are validated before training. An example
of the schema, using fictional text:

```json
{"id":"example","text":"Contact: Ada.","entities":[{"start":9,"end":12,"type":"PERSON"}],"ignore_regions":[]}
```

## 3. Models and training targets

| Backbone | Pretrained checkpoint | Pinned revision |
|---|---|---|
| RuBERT | [DeepPavlov/rubert-base-cased](https://huggingface.co/DeepPavlov/rubert-base-cased) | `4036cab694767a299f2b9e6492909664d9414229` |
| XLM-R | [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |

Both backbones use a newly initialized token classification head and
full fine-tuning. The label vocabulary consists of `O` and `B-<TYPE>` /
`I-<TYPE>` for each training entity type (35 labels for RedMadRobot
and 66K; 25 for Hard Data). The two encoders retain their respective
tokenizers, WordPiece and SentencePiece.

### Input processing and span decoding

1. Tokenize the unchanged source text with character offsets.
2. Convert gold spans to document-global BIO tags.
3. Split long sequences into overlapping windows. A token contributes
   to loss/prediction in the window where it has the most surrounding
   context; special tokens, padding and ignored regions are excluded from
   supervised loss.
4. Perform encoder token classification and select the highest-scoring
   BIO label for each owned token.
5. Reassemble the document-level tags and decode typed character spans.

In the XLM-R tokenizer, standalone whitespace markers can have overlapping
offsets with lexical tokens. They remain contextual input but are excluded
from the supervised and decoded lexical spans. When a gold boundary
falls inside an indivisible token, the enabled boundary-expansion mode
labels that token as a whole; the original gold offsets remain unchanged.
RuBERT's 66K and Hard Data runs also enabled this mode. This is a
representation limitation, not a change to the evaluation target.

## 4. Experimental configuration

The archived runs used the following actual settings, not the example
defaults in earlier working notes:

| Dataset | Architecture | Epoch budget | Training batch | Accumulation | Max. length / overlap | Eval batch |
|---|---|---:|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 8, 16 | 4 | 4 | 256 / 64 | 4 |
| RedMadRobot | XLM-R | 8, 16 | 4 | 4 | 256 / 64 | 4 |
| Russian PII 66K | RuBERT | 3 | 16 | 2 | 96 / 16 | 32 |
| Russian PII 66K | XLM-R | 3 | 16 | 2 | 128 / 16 | 32 |
| Hard Data | RuBERT | 4 | 8 | 2 | 256 / 64 | 16 |
| Hard Data | XLM-R | 4 | 8 | 2 | 256 / 64 | 16 |

Common settings: seed 42, AdamW optimizer, learning rate 2e-5,
linear decay with 10% warmup, float32, gradient checkpointing,
dynamic padding and length-bucketed batches. The training scripts
use a token-weighted mean cross-entropy objective and clip gradients.

For Hard Data, all positive training windows were retained while
O-only windows were deterministically subsampled at a 1:1 target ratio.
The resulting windows per epoch were 34,022 for RuBERT and 35,532 for
XLM-R. This changes the training class exposure, not the fixed document
split. Validation and test always use all windows. The 66K documents fit
in single windows with the chosen tokenizer-specific maximum lengths.

Full runs were executed on a local Apple Silicon machine with PyTorch
2.15.0, Transformers 5.22.1 and the MPS backend. Model/tokenizer weights
were retrieved from the explicitly pinned local cache. No cloud
training or LLM generation was used. Exact run settings, data fingerprints
and code fingerprints are in each archived `config.json`.

## 5. Checkpoint selection

After each complete epoch, the model was evaluated on the validation
partition. The best checkpoint is the first epoch achieving the maximum
strict typed entity micro-F1 within its run. For each dataset/backbone
pair, the best checkpoints of the completed runs were then compared using
the same validation criterion. This selects six checkpoints from eight
full runs.

The 8- and 16-epoch budgets correspond to separate from-base training
runs with different learning-rate schedules, not a continuation of one
8-epoch run. Tests were evaluated for each completed run, but the
selection rule uses validation scores only. The test corpus is not
used to optimize weights or select a checkpoint. The final registry is
[selected_models.json](results/selected_models.json).

## 6. Evaluation protocol

### Exact typed entities

An entity is a true positive only when its start offset, end offset and
type all match a gold entity. Count unique typed spans within the
document. A wrong type or boundary produces a false-positive prediction
and a false-negative gold entity, even when the characters are correctly
hidden. Predictions entirely inside ignored regions are excluded from
strict scoring. Micro-F1 pools counts across documents and classes;
macro-F1 averages per-class F1 over classes with nonzero gold support.

### Character-level masking

Let G be the set of gold non-whitespace character positions and M the set
of non-whitespace positions actually replaced in the same source
document. Both exclude ignored regions. Entity types do not affect this
binary score.

- TP = |G ∩ M|: correctly hidden character positions.
- FP = |M − G|: masking outside the reference.
- FN = |G − M|: gold character positions left visible.

Both metric families use:

```
Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 TP / (2 TP + FP + FN)
```

Counts are pooled before the calculation (micro-averaging). Zero
denominators are represented by zero in the experiment metrics.
**Complete mention recall** is the fraction of gold mentions for which
all evaluated characters are masked. **Exact documents** requires the
complete predicted typed-span set to match the corresponding gold set.
Character recall and complete mention recall are especially relevant for
PII disclosure; character precision indicates how much non-reference
text may be removed.

### Independent masking audit

The archived predictions were converted to standard text-and-mapping
responses using only their predicted offsets. For identical typed
values the same document-local marker is reused; unknown pre-existing
markers are preserved. The evaluator's alignment reconstructs the
source text and identifies the actual replacement positions. The common
evaluation metrics are then applied to those positions. No gold
annotation is used to create the mask.

Across all eight runs, the independent character counts, precision,
recall, F1 and complete mention recall matched the archived NER results.
All 4,000 local responses were processed successfully. Each audit
manifest identifies the frozen test data, archived predictions and
evaluator implementation by SHA-256. A synthetic status 200 in the
local journal indicates successful response construction and does not
represent an actual HTTP response.

### Inference timing

Each checkpoint was loaded once and warmed using three fictional
documents. All 500 test documents were then processed one by one,
without gold spans or ignore annotations supplied to inference.
Up to eight windows were processed per forward batch. Measurements
include tokenization, model execution, decoding and construction of the
masked text and metadata; MPS work is synchronized around timing.
Model loading, independent metric scoring, network and HTTP overhead
are excluded. Reported values are mean, median, 95th percentile and
document throughput. The same replay reproduced all 4,000 archived
predicted span sets.

## 7. Validity boundaries

- The three corpora have different taxonomies, text lengths, annotation
  policies and PII densities. Compare architectures within each corpus.
- The code evolved between some runs (recorded script hashes differ).
  Tokenizer-specific window geometry also differs. These are observed
  experiments with comparable fixed tests, not a fully isolated
  architectural ablation.
- Each configuration has one recorded training seed. No across-seed
  uncertainty or statistical-significance claim is made.
- RedMadRobot test documents were previously examined by the team.
  Near-ceiling synthetic 66K performance is not proof of unseen-template
  or cross-domain generalization.
- Masking against gold is not an exhaustive privacy or restoration
  guarantee. Annotation omissions, boundary ambiguity and indirect
  identifiers remain relevant limitations.
