# Reproducing the Experiments

[Overview](README.md) · [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Error analysis](ERROR_ANALYSIS.md)

## Model archives

Each link opens one fine-tuned checkpoint on Google Drive. The ZIP files
are stored outside Git and contain models, not datasets. Choose the
checkpoint for the target corpus: label vocabularies differ across datasets.

**Access:** Anyone with a link can access the corresponding archive.
Check sharing permissions before publishing this page, especially for Hard Data.

| Archive name | Dataset | Backbone | Training run | Selected epoch |
|---|---|---|---|---:|
| [`hard_data-rubert-epoch-04.zip`](https://drive.google.com/file/d/14BInY_Vg02KIWqyx0LEliangSEeg2WOX/view?usp=drivesdk) | hard_data | RuBERT | `rubert-v1` | 4 |
| [`hard_data-xlmr-epoch-03.zip`](https://drive.google.com/file/d/1-YChvG-Ow3I2Xyqq9rOl6E287KwkJ1GC/view?usp=drivesdk) | hard_data | XLM-R | `xlmr-v1-4epochs` | 3 |
| [`redmadrobot-rubert-epoch-13.zip`](https://drive.google.com/file/d/1NhQ-BeLNydq8tVUkgcKVII9YxTPG8kLI/view?usp=drivesdk) | redmadrobot | RuBERT | `rubert-v2-16epochs` | 13 |
| [`redmadrobot-xlmr-epoch-09.zip`](https://drive.google.com/file/d/1jMuT8UsgT3sMDoU2ymI9EXkUISi_0oP1/view?usp=drivesdk) | redmadrobot | XLM-R | `xlmr-v2-16epochs` | 9 |
| [`russian_pii_66k-rubert-epoch-02.zip`](https://drive.google.com/file/d/1ucZMZt6p1DR6cM3nSD64GJ4qmyLdYS7o/view?usp=drivesdk) | russian_pii_66k | RuBERT | `rubert-v1` | 2 |
| [`russian_pii_66k-xlmr-epoch-02.zip`](https://drive.google.com/file/d/1mt12hdo6ZgpSiEM8AZdtGqFpJNI_NZul/view?usp=drivesdk) | russian_pii_66k | XLM-R | `xlmr-v1-3epochs` | 2 |

Each archive preserves the checkpoint path in the
[model registry](results/selected_models.json). For example:

```text
runs/redmadrobot/rubert-v2-16epochs/checkpoints/epoch-13/
├── config.json            # Model architecture and BIO label mapping
├── model.safetensors      # Fine-tuned weights
├── tokenizer.json         # Tokenizer vocabulary and processing rules
└── tokenizer_config.json  # Tokenizer settings
```

Extract into a private directory outside the repository. Match the dataset,
run and epoch to the registry and verify each extracted file's byte count
and SHA-256 against its `files` entry. These hashes identify individual
files, not ZIP containers. Load the tokenizer and model from the same
directory. For long documents, use the window length and overlap from the
corresponding experiment configuration.

Archives exclude training data, other checkpoints, predictions, masking
journals and mappings. Distribution requires appropriate access permissions,
particularly for Hard Data.

### Testing a checkpoint

From the research directory, with the dependencies in `requirements.txt`
installed, run the following example. Replace `/private/models` with the
directory where you extracted the corresponding ZIP.

```bash
printf '%s' 'Contact: demo@example.com' | python3.12 predict.py \
  /private/models/runs/redmadrobot/rubert-v2-16epochs/checkpoints/epoch-13
```

The output is a JSON array of typed spans with zero-based, end-exclusive
character offsets. The script reads one document from standard input,
uses CPU by default and supports `--device mps`. No dataset, API or
external evaluator is required. The input text is not logged.

## 1. Inputs and environment

For training, keep the fixed team data folder next to the research directory:

```text
Anonymization project/
├── datasets/seed-42/
│   ├── redmadrobot/{train,val,test}/evaluation.jsonl
│   ├── russian_pii_66k/{train,val,test}/evaluation.jsonl
│   └── hard_data/{train,val,test}/evaluation.jsonl
└── ner_bert_publish/
    ├── predict.py
    ├── train.py
    ├── ner.py
    ├── test_ner.py
    ├── plot_training.py
    ├── build_research_assets.py
    ├── runs/                        # Private; excluded from Git
    └── results/
```

Obtain the authorized shared seed-42 split archive from the team.
The SHA-256 values of all nine JSONL files are recorded in the
experiment configurations and [selected model registry](results/selected_models.json).
Do not regenerate the splits or substitute the original RedMadRobot
annotation for the reviewed reference.

The reference training environment used Python 3.12, PyTorch 2.15.0,
Transformers 5.22.1 and Apple MPS. For figures, Python with Matplotlib 3.9.4 and NumPy is sufficient;
the plotting script supports Python 3.9.

From the research directory:

```bash
PY=python3.12
"$PY" -m pip install -r requirements.txt
"$PY" -c 'import torch, transformers; print(torch.__version__, transformers.__version__, torch.backends.mps.is_available())'
python3 -c 'import matplotlib, numpy; print(matplotlib.__version__, numpy.__version__)'
```

The training script uses a local Hugging Face cache and forbids remote
custom code. On a new machine, arrange access to and prefetch the
two pinned model revisions described in [METHODOLOGY.md](METHODOLOGY.md).
The pretrained weights differ from the fine-tuned checkpoints.

## 2. Code and data checks

```bash
"$PY" -B -m unittest -v test_ner.py

"$PY" -B train.py --check --check-model \
  --data ../datasets/seed-42/redmadrobot \
  --model DeepPavlov/rubert-base-cased
```

For other datasets/backbones, use the matching `--max-length`,
`--stride`, boundary-expansion and compact settings shown below.
When using `--check`, the script validates and tokenizes data without
training. A short training smoke test can be run with
`--epochs 1 --max-steps 10` and a new output directory; this skips
the full test evaluation.

## 3. Training configurations

The following helper expresses the actual epoch budgets and core
hyperparameters of all eight completed runs, using the current unified
training implementation. Each invocation writes to a new run directory;
it will not overwrite archived experiments. On macOS, `caffeinate -i`
can keep the machine awake during training.

```bash
PY=python3.12
RUBERT=DeepPavlov/rubert-base-cased
XLMR=FacebookAI/xlm-roberta-base

run_training() {
  local dataset="$1"
  local name="$2"
  local model="$3"
  shift 3
  caffeinate -i "$PY" -u train.py \
    --data "../datasets/seed-42/$dataset" \
    --output "runs/$dataset/$name" \
    --model "$model" --device mps --seed 42 --lr 2e-5 "$@"
}
```

Choose **one** of the commands below for the experiment to reproduce.
Each is a full training run, including validation and final test.

### RedMadRobot

```bash
run_training redmadrobot reproduce-rubert-8 "$RUBERT" \
  --epochs 8 --batch-size 4 --grad-accum 4 --eval-batch-size 4 \
  --max-length 256 --stride 64

run_training redmadrobot reproduce-rubert-16 "$RUBERT" \
  --epochs 16 --batch-size 4 --grad-accum 4 --eval-batch-size 4 \
  --max-length 256 --stride 64

run_training redmadrobot reproduce-xlmr-8 "$XLMR" \
  --epochs 8 --batch-size 4 --grad-accum 4 --eval-batch-size 4 \
  --max-length 256 --stride 64 --allow-boundary-expansion

run_training redmadrobot reproduce-xlmr-16 "$XLMR" \
  --epochs 16 --batch-size 4 --grad-accum 4 --eval-batch-size 4 \
  --max-length 256 --stride 64 --allow-boundary-expansion
```

### Russian PII 66K

```bash
run_training russian_pii_66k reproduce-rubert-3 "$RUBERT" \
  --epochs 3 --batch-size 16 --grad-accum 2 --eval-batch-size 32 \
  --max-length 96 --stride 16 --allow-boundary-expansion

run_training russian_pii_66k reproduce-xlmr-3 "$XLMR" \
  --epochs 3 --batch-size 16 --grad-accum 2 --eval-batch-size 32 \
  --max-length 128 --stride 16 --allow-boundary-expansion
```

### Hard Data

```bash
run_training hard_data reproduce-rubert-4 "$RUBERT" \
  --epochs 4 --batch-size 8 --grad-accum 2 --eval-batch-size 16 \
  --max-length 256 --stride 64 --compact \
  --allow-boundary-expansion --negative-window-ratio 1

run_training hard_data reproduce-xlmr-4 "$XLMR" \
  --epochs 4 --batch-size 8 --grad-accum 2 --eval-batch-size 16 \
  --max-length 256 --stride 64 --compact \
  --allow-boundary-expansion --negative-window-ratio 1
```

The current code fingerprints match the last Hard Data XLM-R run, but
not all earlier training snapshots. The original fingerprints are
recorded alongside the parameters in each
[experiment configuration](results/experiments/). The commands above
therefore reproduce the **experimental settings** with the current
unified code; they do not promise bitwise identical retraining of older
snapshots or cross-device determinism.

## 4. Evaluation and masking audit

At the end of training, `train.py` automatically reloads the
validation-selected checkpoint and creates test span predictions plus
strict and character metrics. To plot a new run:

```bash
RUN=runs/redmadrobot/reproduce-rubert-16
python3 plot_training.py "$RUN" --formats png svg
```

The independent masking audit and timing benchmark were separate local
checks. Their aggregate results are included for inspection, but the
internal audit and document-review tools are outside this package.
See [Methodology](METHODOLOGY.md) for the protocol and each
`masking_audit/manifest.json` for the evaluator source fingerprints.

The original experiments produced these local artifacts:

| Local artifact | Purpose |
|---|---|
| `test_predictions.jsonl` | Archived test predictions as typed character spans |
| `masking_audit/anonymization.responses.jsonl` | Actual masked text and restoration mapping, in the evaluator-compatible journal format |
| `masking_audit/document.metrics.jsonl` | Character-level totals per document |
| `masking_audit/entity.statistics.jsonl` | Actual replacement/entity statistics |
| `masking_audit/report.json` | Aggregated independent scores, error summary and per-class counts |
| `masking_audit/errors.html` and `errors.json` | Detailed visual review of reference/prediction differences |
| `inference_benchmark/benchmark.json` and `latency.jsonl` | Aggregate timings and per-document latency/replay checks |

In the original study the journal's 200 status is a synthetic,
successful local response, not an actual HTTP status. No external
model sees the data. Treat predictions, original text, mappings and
document-level review files as restricted artifacts.

## 5. Rebuilding the report figures

To reproduce the published figures from the already packaged,
aggregate result files (no model, weights or dataset required):

```bash
python3 -B build_research_assets.py --figures-only --output .
```

The 16 figures are regenerated in PNG and SVG under `figures/`.
The HTML gallery is generated at the same time. To export a different
completed-run audit collection into a new directory, pass
`--source results/<audit-directory> --output <new-report-directory>`
without `--figures-only`. The exporter refuses to overwrite an existing
results directory and replaces machine-specific configuration/checkpoint
paths in the exported copies with logical relative paths.

## 6. Artifact inventory and verification

The [results directory](results/) contains:

- `summary.csv`: eight complete run-level rows, metrics and timings.
- `by_type.csv`: strict span and character-error counters by class.
- `selected_models.json`: six checkpoint locations, revisions, metrics
  and SHA-256/size fingerprints.
- `experiments/<dataset>/<run>/`: portable copies of the configurations,
  numeric training progress logs, validation histories, checkpoint
  selection records, test metrics and aggregate masking/inference audit.

The report includes neither checkpoint weights nor per-document text,
mapping, prediction or latency journals. The plot inputs and portable
copies were created from the stage-one audit; original run artifacts
remain unchanged. The stage-one audit checked all 4,000 prediction
replays against frozen references and repeated local inference reproduced
every predicted span set. This validates archived inference and scoring
on the reference machine, not universal retraining determinism.

Before sharing data or checkpoints, verify permissions and any dataset
or base-model license obligations. Keep private documents, API keys,
virtual environments, and large weight files outside ordinary Git
history; distribute approved checkpoints and data through a separate
controlled channel.
