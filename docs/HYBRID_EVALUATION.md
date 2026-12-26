# Hybrid Anonymization on the Frozen Test Sets

The hybrid uses the selected RuBERT checkpoint for each dataset. RuBERT scans
the whole document in overlapping token windows. B2 adds disjoint name, date
of birth, and token spans, as well as label-anchored spans from the four rules
for INN, KPP, BIK, and OGRN. RuBERT spans take precedence at any overlap.
The service creates one mapping from the final positions in the original text.

If B2 reaches its deadline, exceeds the model context, fails upstream, or
returns an invalid answer, the service returns the RuBERT mask. The response
includes the reason in the `X-Privacy-Guard-B2-Fallback` header. The evaluator
scores the returned mask and records the fallback separately from service errors.

## Files

Use the team seed-42 test files and the three released RuBERT archives.
The test paths and original SHA-256 fingerprints are in
[config.hybrid.yaml](../config.hybrid.yaml).
Copy the JSONL files byte for byte into these paths.

```text
data/pii-seed42/redmadrobot/test/evaluation.jsonl
data/pii-seed42/russian_pii_66k/test/evaluation.jsonl
data/pii-seed42/hard_data/test/evaluation.jsonl
```

Extract the checkpoints into `models/weights/hybrid`, preserving the
`runs/...` paths inside the archives.

| Archive | Path under `models/weights/hybrid` |
|---|---|
| `redmadrobot-rubert-epoch-13.zip` | `runs/redmadrobot/rubert-v2-16epochs/checkpoints/epoch-13` |
| `russian_pii_66k-rubert-epoch-02.zip` | `runs/russian_pii_66k/rubert-v1/checkpoints/epoch-02` |
| `hard_data-rubert-epoch-04.zip` | `runs/hard_data/rubert-v1/checkpoints/epoch-04` |

Use the tokenizer shipped with each checkpoint. The service loads each set of
weights from disk on its first request and uses the original BIO decoding and
window settings from the NER study. Retain the same B2 LiteLLM model as in the
standalone B2 experiment.

## Run

Run the following commands from the branch checkout.

```bash
uv sync --frozen --extra evaluation
cp -n .env.example .env
```

Set `LITELLM_BASE_URL`, `LITELLM_API_KEY`, and `LITELLM_MODEL` in `.env`.
Start the service on the evaluation machine.

```bash
HYBRID_NER_ROOT=models/weights/hybrid HYBRID_NER_DEVICE=cuda \
  uv run --frozen --extra evaluation python main.py
```

Use `cpu` for CPU inference and `mps` on Apple Silicon. The B2 deadline defaults
to 600 seconds. To set a different deadline, use `HYBRID_LLM_TIMEOUT_SECONDS`.
Set `evaluation.request_timeout_seconds` above that deadline with enough time
for NER inference. The sample config allows up to 660 seconds per HTTP request.

In another terminal, prepare the fixed inputs and run the test evaluation.

```bash
uv run --frozen --extra evaluation python evaluate.py prepare \
  --config config.hybrid.yaml
uv run --frozen --extra evaluation python evaluate.py run \
  --config config.hybrid.yaml --run-id llm-ner-hybrid-test
```

One run covers all three test sets. The evaluator selects each checkpoint by the
dataset key in the anonymization endpoint, with a request body containing only
`text`. Preparation verifies the test fingerprints and computes language
annotations. Put the existing MixLID weights at `models/weights/mixlid` for a
local installation, or let the evaluator download them on first preparation.
This configuration runs anonymization only and uses the archived RuBERT
decisions without fitting or selecting a threshold.

## Results

Read `artifacts/evaluation-hybrid/llm-ner-hybrid-test/report.md` for character
precision, recall, F1, complete mentions, and fallback counts.
`report.json` contains the numeric counts. Use
`anonymization.responses.jsonl` for masked text, mappings, and per-document
`b2_error` values. `entity.statistics.jsonl` records the replacement positions.

Repeat the same command with the same run ID to resume an interrupted run.
Use a new run ID when changing model weights, the LiteLLM model, or its deadline.
