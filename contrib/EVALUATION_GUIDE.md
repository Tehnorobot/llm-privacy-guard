# Running Evaluations

## Install and Configure

From the repository root, install the evaluation dependencies:

```bash
uv sync --frozen --extra evaluation --extra dev
cp .env.example .env
```

Set the shared `LITELLM_BASE_URL` and `LITELLM_API_KEY` in `.env`, then select the
models independently:

- `LITELLM_MODEL`: the privacy guard's anonymization and restoration model.
- `LITELLM_JUDGE_MODEL`: the evaluator's restoration judge.
- `LITELLM_TRANSFORMATION_MODEL`: the external masked-text transformation model.

The two YAML files reference the corresponding role-specific variables. Model
names must be available on the configured gateway; they may be different or equal
by explicit choice. The judge and transformation model default to the shared
gateway and key. Set `base_url` or `api_key_env` in the corresponding model section
to use another gateway or key variable. Never put an actual key in YAML.

Edit [config.yaml](../config.yaml):

- Set local dataset file or directory paths under `datasets`.
- Keep processor names `redmadrobot`, `redact`, and `nemotron`.
- Set the target address and both endpoint paths under `system`.
- Set `transformer.url` to the transformation service's full operation URL.
- Choose the judge and local language model settings under `models`.
- Set `evaluation.restoration_modes` to `[prepared]`, `[service]`,
  `[prepared, service]` (the default), or `[]` for anonymization only.
- Set `evaluation.prepared_cases` to a reviewed JSONL file, or keep `null` while
  that set is unavailable. The prepared mode is then explicitly not configured.

Paths are relative to the YAML file that contains them, regardless of the shell's
current directory. The project-root `.env` supplies connection defaults; existing
environment variables take precedence. The local language model downloads on
first use if its configured directory has no model configuration. Dataset files
are supplied locally and are never downloaded by the evaluator.

## Start Services

Start the target implementation separately. For this repository's service,
configure [the RuBERT checkpoints and LiteLLM](../README.md#run-the-service)
before running the following command.

```bash
uv run --frozen python main.py
```

In another terminal, start the transformation service:

```bash
uv run --frozen python -m transformation_service.main
```

Its listen address, port, and model settings belong exclusively to
[transformation_service/config.yaml](../transformation_service/config.yaml).
Its fixed task is in `transformation_service/prompts.py`. It calls the remote
LiteLLM gateway; it does not host the LLM's weights.

This server is needed only when `service` is selected during `prepare`.
For prepared-only evaluation, skip starting it and configure:

```yaml
evaluation:
  restoration_modes: [prepared]
  prepared_cases: data/prepared/restoration.prepared.jsonl
  prepared_data_dir: data/evaluation_prepared
```

Keep the other evaluation fields from your configuration. Prepared-only mode
requires a case file and does not call an external transformation model. The judge
is still called during `run`.

The target uses port 8000 by default and the transformation service uses port
9000. Both expose `/docs`. The evaluation process itself does not expose HTTP
routes and does not start either service automatically.

## Prepare Once

```bash
uv run --frozen --extra evaluation python evaluate.py prepare \
  --config config.yaml --dataset redmadrobot redact nemotron
```

Preparation validates source annotations, identifies languages, creates the gold
mapping, calls the transformation service with masked text only, and saves fixed
inputs under `evaluation.prepared_data_dir`. It also validates any supplied
prepared cases. Do not regenerate inputs for each target implementation.

When only `prepared` is selected, the transformation call is skipped. Run
`prepare` before `run` even with a ready-made case file: it creates the canonical
documents, language annotations, and validated manifest. Choose a new
`prepared_data_dir` when changing modes or case files.

Records with bad offsets or token alignment are excluded with their ID and reason.
Explicit target spans take precedence over overlapping context-dependent ignored
regions; these resolutions appear in `manifest.corrections`. Contradictory
disclosure annotations exclude the document with a recorded reason. Unknown
labels require shared policy review before continuing.
Review excluded documents and policy regions in the manifest;
excluded documents also appear in the report. Each missing or failed transformation
gets up to three requests per `prepare`, with one- and two-second retry delays.
Successful validated replies are reused; all attempts remain in the response log.
If failures persist, preparation stays incomplete. Repeat the same `prepare`
command to retry unresolved cases without regenerating successful texts.

## Share Fixed Evaluation Inputs

This workflow evaluates an implementation against a completed Red Mad Robot
preparation in `prepared` mode. It reuses fixed documents and restoration cases
across machines. All commands below run from the evaluator repository root.

### Files to Distribute

The owner of the comparison set supplies:

- The complete `evaluation.prepared_data_dir`, including `manifest.json` and
  `preparation.json`.
- The evaluation configuration used for that preparation.
- The evaluator source version to use across the comparison, including `uv.lock`,
  and the shared judge model name and gateway address.

The `data/` directory is excluded from Git. Transfer prepared data separately
from the repository, preserving filenames and contents. It includes original
text, reference annotations, and restoration metadata. Credentials remain local.

### 1. Install the Evaluator

Use the supplied evaluator version as a separate checkout from the implementation
under test. This keeps the evaluator identical across competing approaches.
Install its dependencies:

```bash
uv sync --frozen --extra evaluation
```

### 2. Place the Prepared Data

Copy the received prepared directory into `data/evaluation_prepared/`. For the
prepared-only set, the resulting layout is:

```text
llm-privacy-guard/
  config.yaml
  evaluate.py
  data/
    evaluation_prepared/
      anonymization.jsonl
      restoration.jsonl
      restoration.prepared.jsonl
      language.annotations.jsonl
      manifest.json
      preparation.json
```

`anonymization.jsonl` already contains original documents and reference spans.
The original CSV, JSON, or Parquet dataset exports are not needed for this
workflow. A restoration JSONL file alone is insufficient for full evaluation.

### 3. Configure the Implementation and Local Paths

Save the supplied evaluation configuration as `config.yaml` in the repository
root, then create a configuration for the implementation being tested:

```bash
cp config.yaml config.shared.yaml
```

Update the following fields in `config.shared.yaml`. The example shows the
sections to edit; retain all other fields from the supplied configuration:

```yaml
system:
  name: approach-v2
  base_url: http://127.0.0.1:8000
  endpoints:
    anonymize: /v1/anonymize
    deanonymize: /v1/deanonymize

evaluation:
  restoration_modes: [prepared]
  prepared_data_dir: data/evaluation_prepared
  prepared_cases: data/evaluation_prepared/restoration.prepared.jsonl
  artifacts_dir: artifacts/evaluation
```

Set `system.name` to the implementation's label and the address and endpoint paths
to its actual API. Keep the `datasets.redmadrobot` entry in the configuration;
its raw-source `path` is used by `prepare` and is not read during this `run`.
Relative paths resolve against `config.shared.yaml`.

Keep the supplied judge settings, prompt, language processing rules, and language
detector weights/tokenizer identical across implementations. The detector uses
`models.language_detector.path`; missing weights download on first use. For an
offline installation, copy the matching model directory to that configured path.

### 4. Configure Judge Access and Start the Target

Create `.env` from the example if it does not already exist:

```bash
cp .env.example .env
```

Set `LITELLM_BASE_URL`, `LITELLM_API_KEY`, and `LITELLM_JUDGE_MODEL` to the supplied
judge gateway, a valid local credential, and the shared judge model name. The
model name must resolve to the same judge model for every participant. If the
supplied YAML contains an explicit judge `base_url` or `api_key_env`, configure
that address or named environment variable instead.

Start the implementation under test with its own startup command and model
settings. Its anonymization and restoration API must follow the
[document contracts](../docs/API.md). For this repository's service, follow
[the startup instructions](../README.md#run-the-service).

### 5. Run and Read the Results

With the target API running, execute:

```bash
uv run --frozen --extra evaluation python evaluate.py run \
  --config config.shared.yaml --dataset redmadrobot --run-id approach-v2
```

Use `run` directly on the transferred completed preparation. Another `prepare`
and a running transformation service are not needed. The evaluator calls the
target API and judge, and performs local language detection.

The prepared set can be used for a new run with updated evaluator code as long
as its data format, restoration modes, and language settings remain compatible.
All participants in a comparison use the same evaluator version. Continuing an
existing run requires the evaluator version recorded for that run.

For the paths above, results appear in `artifacts/evaluation/approach-v2/`:

- `report.md`: summary metrics.
- `report.json`: detailed counts, groups, errors, and judge score distributions.
- Response journals: target outputs and individual judge replies, described in
  [Reading Evaluation Results](#reading-evaluation-results).

Choose a new run ID for each new implementation or experiment. Reuse an existing
ID only to resume the same evaluation with unchanged inputs and settings.

### Starting from Raw Files Instead

When receiving raw dataset exports and only a restoration case JSONL file,
follow [Install and Configure](#install-and-configure), set the dataset and case
paths, select `[prepared]`, and run [Prepare Once](#prepare-once) in a new local
prepared-data directory. This validates and annotates the supplied cases without
calling the transformation service. Then run the evaluation as above.

## Evaluate a Small Subset

A smoke evaluation checks the complete pipeline on a small set of documents.
Use it to verify dataset conversion, target API integration, judging, and report
generation before a full-corpus comparison.

Point `datasets.<name>.path` to a source file containing the selected records.
For prepared mode, provide restoration cases with the same document IDs. Use
separate `prepared_data_dir` and `artifacts_dir` paths for the subset.

[config.smoke.yaml](../config.smoke.yaml) configures a ten-document Red Mad Robot
evaluation with prepared restoration cases. Supply its local input files:

- `data/smoke/redmadrobot/source.json`: an array of source records containing
  `text`, `tokens`, and `ner_tags`.
- `data/smoke/redmadrobot/restoration.prepared.jsonl`: matching restoration cases
  in the [shared format](../docs/EVALUATION.md#restoration-modes).

With the target API running, prepare and evaluate the subset:

```bash
uv run --frozen --extra evaluation python evaluate.py prepare \
  --config config.smoke.yaml --dataset redmadrobot
uv run --frozen --extra evaluation python evaluate.py run \
  --config config.smoke.yaml --dataset redmadrobot --run-id smoke-10
```

This configuration uses the target API and judge without the transformation
service. Reports are written to `artifacts/evaluation_smoke/smoke-10/`.
Subset scores describe only the selected documents. Use identical full-corpus
inputs when comparing implementation quality.

## Evaluate Each Implementation

```bash
uv run --frozen --extra evaluation python evaluate.py run \
  --config config.yaml --dataset redmadrobot redact nemotron --run-id baseline-v1
```

The one command performs target anonymization, restoration in the selected
modes, judge assessment, language annotation, and final metrics. Read
`artifacts/evaluation/baseline-v1/report.md` and `report.json`.

To compare the next implementation, update only `system.name`, `system.base_url`,
and its endpoint paths if needed. Keep prepared data and evaluation settings fixed
and choose a different run ID. The transformation service is not needed during
`run` because its replies were already saved.

`system.name` labels the evaluated implementation; set it to the approach being
tested. The `baseline-v1` run ID above is an example supplied through `--run-id`.

Repeat the exact command with the same run ID to continue an interrupted run.
Already recorded responses and judgments are reused. Changing settings or inputs
under an existing run ID is rejected. Omitting `--run-id` creates a new ID from the
target name and a UTC timestamp; the command prints the report path on completion.

Exit status 0 means a complete result. Status 1 means a report exists but judge,
language, or diagnostic issues leave the result incomplete. Status 2 indicates
invalid inputs or configuration. Target failures remain in the evaluated counts
and do not alone make the calculation incomplete. An unconfigured prepared mode
is clearly reported and is not mistaken for a successful prepared-set test.

## Reading Evaluation Results

Each run writes to `<artifacts_dir>/<run-id>/`. Paths in the following table are
relative to that directory. `<mode>` is `prepared` or `service`; only selected
restoration modes have results.

| File | Contents and use |
|---|---|
| `report.md` | Summary metrics by dataset and document language, restoration status, and source coverage |
| `report.json` | Metric counts, score distributions, errors, and entity language groups for analysis |
| `anonymization.responses.jsonl` | Target anonymization replies, including masked text and restoration metadata |
| `entity.statistics.jsonl` | Coverage of each reference entity and the spans actually masked by the target |
| `restoration/<mode>/responses.jsonl` | Target restoration replies containing the restored text |
| `restoration/<mode>/judge.responses.jsonl` | Individual judge replies and assessment errors |
| `restoration/<mode>/entity.statistics.jsonl` | Located restored entities, their languages, and restoration diagnostics |
| `restoration/<mode>/language.annotations.jsonl` | Document languages of restored texts and annotation errors |
| `language.annotations.jsonl` | Cached language-detector predictions for text contexts |
| `config.snapshot.yaml` | Evaluation settings used for the run, including judge settings and target endpoints |
| `judge.prompt.txt` | Exact judge instructions used for the run |
| `run.json` | Run status and fingerprints used to validate continuation and saved files |

The corresponding prepared inputs are under `evaluation.prepared_data_dir`:

| File | Contents and use |
|---|---|
| `anonymization.jsonl` | Original documents, reference entities, document languages, and ignored regions |
| `restoration.<mode>.jsonl` | Changed masked texts and metadata sent to the restoration endpoint |
| `manifest.json` | Input fingerprints, annotation corrections, excluded documents, and preparation status |

JSONL contains one JSON object per line. Match `id` across canonical documents,
restoration inputs, target replies, judge replies, and entity statistics to trace
one example through the evaluation. The root language prediction cache uses a
context hash as its `id`, rather than a document ID.

These files contain original private values and are ignored by Git. Keep the
canonical data available when recalculating a report.

### Response Fields

Both `anonymization.responses.jsonl` and restoration `responses.jsonl` use the same
HTTP record format:

| Field | Meaning |
|---|---|
| `id` | Canonical document ID |
| `http_status` | HTTP status returned by the target; `null` if no response was received |
| `response_body` | Exact HTTP body as a string; `null` if unavailable |
| `error` | Transport failure category, or `null` when the request returned a response |

Decode `response_body` as JSON to read a successful reply. An anonymization reply
contains `text` and `metadata.mapping`; each mapping entry has `original` and
`type`. A restoration reply contains `text`. See the [API contracts](../docs/API.md)
for the complete formats. A null `error` alone does not establish success: inspect
the HTTP status and response contract as well.

Judge records contain `id`, `response`, and `error`. `response` is the raw judge
reply, expected to be a string containing one integer from 0 to 3. `error` records
an assessment failure; `service_error` means the target restoration failed and
the judge was not called. The [judge rubric](../docs/EVALUATION.md#restoration-judge-mean)
defines the scores and their aggregation.

### Entity and Language Fields

Character spans use zero-based Unicode character positions: `start` is inclusive
and `end` is exclusive. Anonymization spans refer to the original document;
restoration spans refer to the actual restored text.

| Field | Meaning |
|---|---|
| `anonymization[].entity_index` | Zero-based position in the canonical document's `entities` list |
| `anonymization[].masked_chars` | Non-whitespace reference characters covered by the target's replacements |
| `replacements[]` | Actual masked spans, with `start`, `end`, and `marker` |
| `restoration[].marker` | Known marker from the restoration input metadata |
| `restoration[].occurrence` | Zero-based occurrence of that marker in the changed input |
| `restoration[].span` | Located restored span, or `null` when coordinates cannot be established |
| `restoration[].location_status` | `located`, `unresolved`, `placeholder_remaining`, or `service_error` |
| `languages` | Language tags for the annotated document or entity, always a list |
| `context_languages` | Language tags for the entity's surrounding text |
| `diagnostics` | Detected restoration issues, such as an incorrect exact identifier |
| `judge_conflict` | A positive judge score conflicts with a critical restoration diagnostic |

Language tags include `en` for English, `ru` for Russian, `und` for an undetermined
language, and `zxx` for technical values without a linguistic language. An empty
list means no language annotation is available. An `unresolved` location means
the evaluator could not determine unique coordinates; it does not itself mean
the value was restored incorrectly.

The root language cache stores `text` and `tokens`. Each token has `start`, `end`,
the detector's raw `label`, and confidence `score`; these offsets refer to the
cached context. Restoration document annotations instead contain `id`,
`languages`, `error`, and `status` (`processed` or `service_error`).

### Report Fields

| Field in `report.json` | Meaning |
|---|---|
| `run_id`, `status` | Run identifier and overall completeness |
| `results[]` | Dataset totals and separate document-language groups; rows with `languages` are subsets of dataset totals |
| `results[].anonymization` | Character counts (`tp_char`, `fp_char`, `fn_char`), precision, recall, F1, complete-mention recall, and processing errors |
| `results[].restoration.<mode>` | Attempted cases, main cases, judge mean, counts for scores 0–3, errors, and mode status |
| `results[].restoration.<mode>.controls` | Cases without known markers, counted separately from the main judge mean |
| `entity_groups[]` | Anonymization coverage grouped by dataset, entity type, entity languages, and context languages |
| `restoration_entity_groups.<mode>[]` | Restored occurrence counts grouped by dataset, type, languages, and location status |
| `language_annotation_errors` | Documents whose language annotations could not be completed |
| `excluded_documents`, `ignored_regions`, `ignored_chars` | Source coverage and the regions omitted from scoring |
| `transformation_errors` | Recorded failures while preparing transformed inputs |

Metric definitions, denominators, and handling of missing scores are specified in
the [evaluation protocol](../docs/EVALUATION.md#metrics).

Open JSONL files in an editor or use `jq` to inspect records. For example, decode
successful anonymization replies from a run:

```bash
jq 'select(.http_status == 200) | {id, response: (.response_body | fromjson)}' \
  artifacts/evaluation/baseline-v1/anonymization.responses.jsonl
```

Request durations and network diagnostics are in `logs/evaluation.jsonl` and the
corresponding server logs. See [Diagnostic logs](../docs/DIAGNOSTICS.md) for fields
and request correlation.

## Recalculating Reports and Development Checks

Optional offline recalculation from Python requires no model weights or services:

```python
from pathlib import Path

from evaluation.scoring import score_run

report = score_run(Path("artifacts/evaluation/baseline-v1"))
```

Development checks use small English fixtures and simulated services:

```bash
uv run --frozen --extra dev python -m pytest -q
uv run --frozen --extra dev ruff check .
uv run --frozen --extra dev ruff format --check .
```

They do not require dataset downloads, model weights, or LiteLLM credentials.
See [Evaluation Protocol](../docs/EVALUATION.md) for formats, formulas, the judge
rubric, source policy, and comparison requirements.

## Inspecting Diagnostic Logs

The evaluator and services write structured logs automatically. Follow their
request events in another terminal:

```bash
tail -f logs/transformation_service.jsonl logs/evaluation.jsonl
```

For target operations, also inspect `logs/privacy_guard.jsonl`. Match `request_id` across
the evaluator and server logs; `document_id` identifies the benchmark document.
The upstream provider's request ID, when available, can be used to search remote
LiteLLM logs.

See [Diagnostic logs](../docs/DIAGNOSTICS.md) for exact recorded fields and content
boundaries. Request/response texts remain in benchmark artifacts, not these logs.
