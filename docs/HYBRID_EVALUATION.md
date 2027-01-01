# Hybrid Anonymization on the Frozen Test Sets

Every document goes through the same three RuBERT checkpoints and B2 at
`POST /v1/anonymize`. The hybrid combines their proposals by confirmed coverage
and total coverage. See [Processing workflows](WORKFLOWS.md#anonymization) for
the complete rule.

If B2 reaches its deadline, exceeds the model context, fails upstream, or
returns an invalid answer, the service returns the RuBERT mask. The response
includes the reason in the `X-Privacy-Guard-B2-Fallback` header. The evaluator
scores the returned mask and records the fallback separately from service errors.

## Files

Use the team seed-42 test files and the [three RuBERT archives](../README.md#rubert-checkpoints).
The test paths and original SHA-256 fingerprints are in
[config.hybrid.yaml](../config.hybrid.yaml).
Copy the JSONL files byte for byte into these paths.

```text
data/pii-seed42/redmadrobot/test/evaluation.jsonl
data/pii-seed42/russian_pii_66k/test/evaluation.jsonl
data/pii-seed42/hard_data/test/evaluation.jsonl
```

For comparison against a standalone B2 run, use the same LiteLLM model and the
same fixed input documents.

## Run

Follow [the service setup](../README.md#run-the-service) to configure the
checkpoint directory and the LiteLLM connection. Install the evaluation extra
from the branch checkout.

```bash
uv sync --frozen --extra evaluation
```

Start the service with those settings.

```bash
uv run --frozen --extra evaluation python main.py
```

Use `cpu` for CPU inference and `mps` on Apple Silicon. The hybrid and evaluator
wait for a response without a local timeout by default. To enable a B2 deadline,
set `HYBRID_LLM_TIMEOUT_SECONDS`. To set an HTTP timeout for the evaluator, use
`evaluation.request_timeout_seconds`. When setting both, allow time for NER
inference in the evaluator's timeout.

In another terminal, prepare the fixed inputs and run the test evaluation.

```bash
uv run --frozen --extra evaluation python evaluate.py prepare \
  --config config.hybrid.yaml
uv run --frozen --extra evaluation python evaluate.py run \
  --config config.hybrid.yaml --run-id llm-ner-hybrid-test
```

One run covers all three test sets. Dataset keys select evaluation inputs, and
every request goes to the same anonymization endpoint with a body containing
only `text`. Preparation verifies the test fingerprints and computes language
annotations. Put the existing MixLID weights at `models/weights/mixlid` for a
local installation, or let the evaluator download them on first preparation.
This configuration evaluates anonymization. To evaluate restoration on fixed
transformed text, use the [prepared-input workflow](../contrib/EVALUATION_GUIDE.md#share-fixed-evaluation-inputs).

## Results

Read `artifacts/evaluation-hybrid/llm-ner-hybrid-test/report.md` for character
precision, recall, F1, complete mentions, and fallback counts.
`report.json` contains the numeric counts. Use
`anonymization.responses.jsonl` for masked text, mappings, and per-document
`b2_error` values. `entity.statistics.jsonl` records the replacement positions.

Repeat the same command with the same run ID to resume an interrupted run.
Use a new run ID when changing the selection rule, model weights, the LiteLLM
model, or timeout settings.
