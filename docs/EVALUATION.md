# Evaluation Protocol

The evaluator compares implementations through HTTP. It does not import their
detectors, prompts, anonymization logic, or restoration logic. All implementations
receive the same original documents and the same independently prepared
restoration inputs. A successful API response is not itself evidence of quality.

## Two Stages

```text
prepare
  local datasets + gold annotations
    -> exact original documents, entity positions, and language annotations
    -> gold-masked documents + private mappings
    -> transformation service receives masked text only
    -> fixed transformed inputs, raw responses, and content fingerprints

run (once per implementation)
  original text -> target anonymization endpoint -> character and mention metrics
  prepared transformed text + mapping -> target restoration endpoint -> judge
  service-transformed text + mapping  -> target restoration endpoint -> judge
    -> actual entity language annotations -> JSON and Markdown reports
```

Gold means the dataset's reference annotations, reviewed under the shared
protection policy. Restoration inputs are created from gold, rather than the
target's anonymization output: a missed detection must not change the inputs
received by competing restorers. The external transformation service receives
neither original values nor mappings. The judge receives both when assessing
restoration.

`prepare` runs once for a comparison series. `run` performs target requests,
judging, language annotation, and metric calculation. The
CLI selects datasets by their keys in [config.yaml](../config.yaml).

`evaluation.restoration_modes` selects `[prepared]`, `[service]`,
`[prepared, service]` (the default), or `[]` for anonymization only. The list
must contain unique modes. Only selected modes are prepared, requested, scored,
and shown in reports. Anonymization is evaluated in every selection.
An anonymization-only run uses no judge or transformation service.

Prepared-only evaluation requires `evaluation.prepared_cases`; `prepare` then
validates the supplied cases and performs local dataset/language preparation
without calling the transformer. `transformer` can be omitted entirely. Service
mode requires `transformer.url` and creates fixed transformed inputs through that
service. An unused prepared-case path is ignored in service-only mode. Changing
selected modes requires preparing a new comparison series in a new directory.

Every record in the selected source files is processed. To evaluate a subset,
provide a file containing only the selected records. If a source directory
contains several released subsets or duplicate exports, choose the intended files before preparing
the series. All supported files inside that directory are read.

## Components

| Module | Responsibility |
|---|---|
| [evaluate.py](../evaluate.py) | Two-command CLI and resource lifecycle |
| [config.py](../config.py) | Validated YAML settings and relative paths |
| [datasets/base.py](../evaluation/datasets/base.py) | Common abstract dataset processor and local file readers |
| [datasets](../evaluation/datasets) | Source-specific conversion to the shared document format |
| [policy.py](../evaluation/policy.py) | Common label mapping and explicit exclusion decisions |
| [preparation.py](../evaluation/preparation.py) | Reference data validation, mappings, and manifest |
| [transformation.py](../evaluation/transformation.py) | HTTP transformation and fixed restoration inputs |
| [client.py](../evaluation/client.py) | Single-document HTTP requests and raw result handling |
| [runner.py](../evaluation/runner.py) | Target requests, judge calls, annotations, and restart handling |
| [alignment.py](../evaluation/alignment.py) | Actual anonymization spans and conservative restoration locations |
| [language.py](../evaluation/language.py) | Local language identification and context cache |
| [judge.py](../evaluation/judge.py) | Four-field judge requests and strict score parsing |
| [litellm_model.py](../models/llms/litellm_model.py) | Shared model transport, completion validation, and diagnostics for all model roles |
| [prompts.py](../evaluation/prompts.py) | Fixed English judge instructions |
| [metrics.py](../evaluation/metrics.py) | Pure counts and aggregation formulas |
| [scoring.py](../evaluation/scoring.py) | Recalculate a saved run without network or models |
| [report.py](../evaluation/report.py) | Dataset, document-language, and entity-language reports |
| [transformation_service](../transformation_service) | Independent HTTP paraphrasing service |

Processors implement `BaseDatasetProcessor.load(path)` and yield
`EvaluationDocument`. Their implementation must live in `evaluation/datasets/`
and expose `DatasetProcessor`; configuration selects a module name, never an
arbitrary Python file. Shared metrics and protection rules remain outside the
dataset processors.

## Source Data and Protection Policy

| Dataset | Accepted local source | Conversion |
|---|---|---|
| [Red Mad Robot](https://huggingface.co/datasets/redmadrobot-rnd/pii_benchmark) | CSV; JSON/JSONL or Parquet exports with `text`, `tokens`, `ner_tags` | Align BIO tokens against the original text, including punctuation; matching ignores case, source text does not change |
| [REDACT](https://huggingface.co/datasets/guneeshv/REDACT-PII-Benchmark) | JSON array or equivalent export with `record_id`, `text`, `axes`, `entities` | Validate each `entity_string` against its character range; use complete disclosed values under the shared policy |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | Parquet, JSON, or JSONL with `uid`, `text`, `spans` | Parse list-valued or serialized spans; evaluate original `text`, never `text_tagged` |

REDACT access and acceptance of its dataset terms are handled by the person
placing the files locally. The evaluator does not download datasets or substitute
another corpus. Parquet reading requires the `evaluation` dependency extra.

The ten target categories are `PERSON`, `PHONE`, `EMAIL`, `ADDRESS`,
`DATE_OF_BIRTH`, `PERSONAL_ID`, `BANK_ACCOUNT`, `CREDIT_CARD`, `IP_ADDRESS`, and
`TOKEN`. Public organizations, ordinary dates, professions, and other explicitly
out-of-policy categories remain negative examples: masking them adds false
positives. This policy intentionally covers fewer categories than the full
source datasets, including their medical and demographic labels.

Context-dependent labels such as a bare city, generic code, ambiguous account
number, or corporate/person tax identifier are excluded using `ignore_regions`.
Nemotron's `DEVICE_IDENTIFIER` follows the same rule as `DEVICE_ID`: a generic
device identifier does not establish a personal identity-document category.
Its span is excluded while the document's other annotations remain evaluable.
Partial, obfuscated, and non-disclosed REDACT annotations are also excluded.
Each such decision, source label, document ID, and range appears in the manifest.
Excluded regions are not treated as correctly detected entities or safe negatives.
The report includes their number and non-whitespace character count.

Invalid offsets, mismatched annotation strings, unalignable token sequences, and
broken BIO sequences quarantine the entire source document. Each excluded ID and
reason is retained in the manifest and report, and preparation prints the count.
The document is never treated as a negative example or a target-service failure.
An explicit target annotation takes precedence over a context-dependent ignored
region. For example, a city nested in a personal address remains part of that
address's gold span. Only the overlapping portion is removed from the ignored
region; any remainder stays excluded. The original spans and resulting ignored
fragments are recorded under `manifest.corrections`. No source text or gold target
boundary changes. This rule is identical for all dataset processors.

Contradictory disclosure annotations (the same material marked both disclosed and
uncertain) exclude the document with `conflicting_disclosure_annotations`; the
evaluator does not promote that uncertainty into a positive target. Unknown source
labels still stop preparation for shared policy review. No original text or
coordinate is automatically repaired.
Review exclusions before freezing a series; every implementation must use the same
canonical sources and policy. Exclusions
mean that the resulting scores are for this project's reviewed policy, not the
original dataset's full published benchmark task.

## Shared Document Format

Each line of `anonymization.jsonl` is a JSON object:

```json
{
  "id": "nemotron:example-001",
  "dataset": "nemotron",
  "text": "Email john@example.com.",
  "languages": ["en"],
  "language_source": "dataset",
  "entities": [
    {
      "start": 6,
      "end": 22,
      "type": "EMAIL",
      "languages": ["zxx"],
      "context_languages": ["en"]
    }
  ],
  "ignore_regions": []
}
```

`start` is inclusive and `end` exclusive, measured in Python Unicode character
positions: `text[start:end]`. They are not byte offsets or model token positions.
Original whitespace, line breaks, capitalization, and Unicode are preserved.
Duplicate annotations are removed and entities are sorted by `(start, end, type)`.
An entity's zero-based position in that list identifies it within the document.
REDACT record numbers are not globally unique in the released file. Its document
IDs use `redact:<record_id>:<content fingerprint>` and remain stable when rows are
reordered. Identical duplicate records are still rejected.
Nemotron reuses UIDs for US and international variants. When `locale` is present,
its document IDs use `nemotron:<uid>:<locale>`; exports containing unique UIDs but
no locale use `nemotron:<uid>`. Locale distinguishes source records, not languages.

## Language Identification

The local detector is [MixLID](https://huggingface.co/nlpai-lab/MixLID), a token
classifier with Russian and English support and MIT-licensed weights. It is loaded
using standard Transformers classes without executing remote model code. Missing
weights are downloaded to `models.language_detector.path` on first use. Subsequent
loads use that local directory. Model and tokenizer contents are fingerprinted.
The model processes long texts in overlapping token windows and retains the first
prediction for each character range, including the end of a document.

Reliable source languages are used directly for the document. Otherwise the model
processes the document. REDACT's primary language is insufficient when its axes
declare code switching: the model determines the actual list instead. Nemotron's
documented English language is used, rather than guessing from its country locale.

Every gold entity is classified by the model in its containing paragraph, even
when the document language is known. The same applies to actual replacements and
unambiguously located restored values. Identical contexts reuse persisted raw
token predictions. Entity languages are never copied from the document language.

All normalized language fields are lists:

- `["en"]`, `["ru"]`, or `["en", "ru"]`: detected language or languages;
- `["und"]`: insufficient evidence for the text that is present;
- `["en", "und"]`: part of the alphabetic material remains unresolved;
- `["zxx"]`: no applicable natural language, including technical identifiers;
- `[]`: no located value or no alphabetic surrounding context to classify.

Confidence and minimum-letter thresholds are post-processing settings, not model
loading options. Short names can legitimately remain `und`. The model is still
called for technical values; the shared post-processing policy assigns `zxx`
afterwards. `context_languages` describes surrounding text with the current
entity and other supplied technical spans excluded. Thresholds must be reviewed
on human-checked examples before comparing systems; they are not claimed to be
calibrated for these datasets.

Reports group documents by their original language lists. Restored text does not
move a document between groups. Entity groups expose recall and complete-mention
recall by type, value languages, and context languages. Actual restored entity
languages and positions are retained in per-mode statistics; a document-level
judge score is not presented as an individual entity's score.

## Restoration Modes

`restoration.jsonl` holds gold-masked seed documents. Repeated identical values
of one category share a marker; source marker-like literals are not overwritten.
Overlapping same-category spans are merged for masking while individual gold
mentions remain available for recall. A strictly nested target is masked together
with its outer target, using the outer category; every nested gold mention remains
available for recall. Equal spans with different categories and crossing spans of
different categories exclude the source document with
`conflicting_target_annotations` rather than choosing an arbitrary category.

**Service mode** sends those masked seeds to the transformation service once.
Returned texts are joined with private mappings locally and saved in
`restoration.service.jsonl`. Marker spelling and occurrence counts must remain
unchanged. Failures remain in `transformation.responses.jsonl` and the manifest;
an incomplete preparation cannot be evaluated as a smaller successful corpus.
Fact preservation is requested in the transformation prompt, not proven by
placeholder validation.

**Prepared mode** reads independently authored changed texts from
`evaluation.prepared_cases`. Its JSONL records use the same format:

```json
{
  "id": "nemotron:example-001",
  "request": {
    "text": "Contact <EMAIL_1>.",
    "metadata": {
      "mapping": {
        "<EMAIL_1>": {"original": "john@example.com", "type": "EMAIL"}
      }
    }
  }
}
```

The ID joins the case to its source document. Metadata must equal the gold mapping.
Each original marker must remain; repeated occurrences and reordered mentions are
allowed. One case per source document per mode is supported. A prepared set may
cover a subset of documents; its actual size is reported. Review meaning and tag
associations before use. The implementation validates format and marker coverage,
not semantic equivalence.

The default `prepared_cases: null` means that no human-authored set has been
provided. That mode is explicitly `not_configured`, with zero cases and a null
mean. It is never replaced with unchanged seeds. Providing an empty file for a
selected dataset is rejected. Freeze the prepared set before comparing versions;
changing it requires a new prepared-data directory and comparison series.

## Metrics

### Actual masking and character Precision, Recall, F1

The evaluator expands known mapping keys in the anonymized output once, from left
to right. Inserted originals are not expanded recursively. The reconstructed text
must exactly equal the source. This identifies actual masked source intervals,
including repeated values that the target replaced only partially. It does not
call the target's restoration operation to validate anonymization.

A mapping marker that collides with the source, is unused, lacks its original,
or cannot reconstruct the source makes the result `invalid_transform`.

For each document, let `G` be the union of gold entity positions and `M` the union
of actually masked positions. Exclude ignored regions and characters where
`str.isspace()` is true from both sets. Every position belongs to its own document;
equal strings in different positions are counted separately.

```text
TP = |G intersect M|       correctly hidden sensitive positions
FP = |M minus G|           unnecessarily hidden positions
FN = |G minus M|           sensitive positions left visible

Precision = TP / (TP + FP)
Recall    = TP / (TP + FN)
F1        = 2 * TP / (2 * TP + FP + FN)
```

Counts are summed across the selected group before division (micro averaging).
An exact match of predicted category names is not required by these masking
metrics. Failures use an empty `M`: all gold positions become false negatives;
the record is retained. Zero denominators are `null` in JSON and `N/A` in Markdown.

### Complete-Mention Recall

```text
Complete-mention recall = fully hidden gold mentions / all gold mentions
```

A mention is complete only if every evaluated non-whitespace position is masked.
Hiding nine of ten phone digits yields character recall 0.9 but complete-mention
recall 0 for that mention.

### Restoration Judge Mean

The fixed English prompt receives exactly four fields: `source_text`,
`anonymized_text` (the changed input), `restored_text`, and `metadata`.
The original text establishes identities and facts; the changed text determines
the wording and context that restoration must preserve.

| Score | Meaning |
|---|---|
| 3 | All required values are correct, grammatical forms fit, and unrelated text and unknown markers are preserved |
| 2 | All values and facts are correct; only minor new language errors remain |
| 1 | Some values are correctly restored, but restoration is partial or has substantial new language errors; no critical identity or identifier error |
| 0 | No usable restoration, wrong identity, corrupted exact identifier, invented private value, changed facts, or changed unknown marker |

Any critical error requires 0. Names may be grammatically inflected without
changing identity. Phones, emails, IDs, accounts, IPs, and secrets remain exact.
The judge does not penalize errors already present in the source or transformed
input. Its model, settings, and prompt remain fixed across compared versions.
Calibrate the rubric with human-scored cases, including a single wrong digit and
a wrong identity, before interpreting live scores as a reliable quality measure.

```text
Restoration judge mean = sum of scores / number of main restoration cases
```

The mean stays on the 0–3 scale and is calculated separately for each mode.
Cases without any known marker are controls, excluded from the main mean and
reported separately. A target failure contributes 0 without a judge call.
A judge failure contributes no fabricated score: the group's mean is `null`
until all required assessments are available. Counts of scores 0, 1, 2, and 3
explain the distribution.

The judge must return only `0`, `1`, `2`, or `3`, with optional outer whitespace.
Explanations, JSON objects, Markdown, `3.0`, and out-of-range numbers are invalid.

Restored entity locations require unique unchanged literal separators in the
changed input and actual output. Adjacent markers or repeated separators remain
`unresolved`; the evaluator does not invent coordinates. Location uncertainty
does not itself reduce the judge score. Technical diagnostics flag changed
unknown markers and incorrect exact identifiers at located spans. If the judge
awards a positive score despite such a critical error, the group requires review
and its official mean remains null. The raw judge score is retained.

### Processing Error Rate

```text
Processing error rate = failed target operations / planned target operations
```

Count separately for anonymization and each restoration mode. Failures include
timeouts, connection failures, non-success HTTP responses, invalid JSON contracts,
and invalid anonymization transforms. A valid restoration containing a wrong value
is a quality error for the judge, not a transport error. Judge failures, language
annotation failures, and transformation failures are reported separately.

## Artifacts, Continuation, and Comparability

Preparation writes canonical documents, restoration seeds, selected changed
sets, raw transformation replies, language context predictions, and a manifest of
automatically calculated SHA-256 fingerprints. Run directories contain raw target
responses, raw judge replies, configuration and prompt snapshots, language
annotations, entity statistics, and `report.json` / `report.md`.

JSONL stores one object per line. Raw HTTP records contain `id`, `http_status`,
`response_body`, and `error`. Judge records contain `id`, `response`, and `error`.
Responses remain available even if their bodies are invalid. Keys never appear in
configuration snapshots; only the configured environment-variable name is stored.
Artifacts contain private originals and are excluded from Git by default.

Completed preparations are fixed data artifacts. Their recorded evaluator hash
identifies the code that created them; it does not have to equal the code used
for a new evaluation run. The evaluator validates file fingerprints, document
contracts, selected restoration modes, and language-model/processing settings
before using a prepared set. Each run separately records its own evaluator hash.
Use one evaluator version across all implementations in a comparison series.

During `prepare`, each missing or failed transformation receives up to three
requests per invocation, with one- and two-second delays before retries. This
includes invalid JSON and damaged placeholders. A validated successful reply is
never regenerated. Repeating `prepare` retries only unresolved cases and processes
missing cases. Every attempt is appended to `transformation.responses.jsonl`;
repeated IDs there represent attempt history, and the latest attempt is used.
If failures persist, preparation remains incomplete and reports their IDs rather
than silently dropping them. These retries prepare common benchmark inputs;
target-service and judge measurements retain their separate no-retry policy.

An explicit run ID resumes the same run. Completed requests and judgments are not
sent again, including recorded failures: there are no automatic retries or
best-of-several answers. An interrupted final journal write is removed before
continuation; corrupt complete records fail validation. A directory lock prevents
two writers from interleaving journals. Changes to configuration, source data,
model contents, evaluator code, dependency lock, or the prompt reject continuation.
Use a new data directory for regenerated transformation inputs and a new run ID for
a new evaluation. A recorded judge failure remains incomplete; a new evaluation is
required rather than silently replacing its score.

`evaluation.scoring.score_run(run_directory)` recalculates reports from saved
files without HTTP requests or loading model weights. The function validates
recorded fingerprints and requires the corresponding canonical data to remain
available.

For fair comparisons, use identical prepared data, policy, evaluator code,
dependencies, judge settings and prompt, and language detector settings. Only
the target's name, base address, and operation paths should change between target
implementations. Human-reviewed source corrections and new transformed inputs
define a new comparison series.
