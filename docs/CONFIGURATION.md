# Model Configuration and Gateway Protocol

## Connection Settings

[models/config.py](../models/config.py) loads `.env` from the current working
directory and reads these environment variables once at module import:

| Setting | Meaning |
|---|---|
| `LITELLM_BASE_URL` | Base URL of the LiteLLM gateway, including its API prefix when required |
| `LITELLM_API_KEY` | Key used to authenticate to the gateway |
| `LITELLM_MODEL` | Exact model name exposed by the gateway |

Existing environment values take precedence over `.env`. Empty or missing
connection values prevent construction of the normal runtime client. At startup,
the API passes those settings to the shared client. Existing clients do not
observe subsequent environment changes.

Both operations share the configured model. There is no per-request model
selection and no built-in provider routing beyond the configured gateway.

## Generation Request

[LiteLLM.generate()](../models/llms/litellm_model.py) uses `AsyncOpenAI` with the
configured base URL and sends a Chat Completions request containing:

- `model`: the configured model name;
- `messages[0]`: a system instruction and the expected output JSON Schema;
- `messages[1]`: the complete input document serialized as JSON;
- `response_format`: `{"type": "json_object"}`;
- `temperature`: `0`.

The gateway and model must support this protocol. The privacy guard sends no
explicit generation-length limit and does not override the SDK timeout.
Automatic SDK retries are disabled with `max_retries=0`.

### Shared Client

The privacy guard, evaluator, and transformation service all use `LiteLLM` from
[models/llms/litellm_model.py](../models/llms/litellm_model.py). The client receives
the model name, gateway address, key, temperature, and optional timeout as
constructor arguments. Component startup code resolves these values from its
own configuration; the client does not load environment or YAML settings.

`generate(instructions, document, json_output=False)` sends a system instruction
and a JSON-serialized user payload. The judge uses its default text response.
The privacy guard and transformation service pass `json_output=True` to request
`response_format: {"type": "json_object"}`. JSON parsing and domain validation
belong to the calling component.

Judge requests use `evaluation.request_timeout_seconds`; transformation requests
use 600 seconds. All callers share completion validation, request diagnostics,
disabled SDK retries, and client cleanup.

## Completion Interpretation

The SDK result must be a valid `ChatCompletion` with at least one choice.
Only the first choice is used. Its `finish_reason` must be `stop`, and its
message content must be a string. Results stopped by a length limit or another
finish reason are rejected, even if a partial response could be parsed.

Only final message content is passed to the document parser. Reasoning fields,
tool calls, Markdown fences, and response-repair heuristics are not used to
recover an answer. The model is instructed to return the expected JSON object.

## Document Size

The input is neither split nor shortened. Available context and output capacity
are properties of the configured gateway and model. A provider rejection is
reported as an upstream failure; an unfinished generation is reported as an
invalid model result. The baseline has no document-size negotiation protocol.

## Evaluation and Transformation Configuration

The independent evaluator reads project-root [config.yaml](../config.yaml).
The judge and language detector belong in its `models` section. Target API settings belong to
`system`, including explicit paths for both operations; `transformer.url` is the
full transformation endpoint. Dataset paths and processor module names belong to
`datasets`. Language post-processing thresholds and technical categories belong
to `evaluation.language_processing`.

The transformation server reads only its own
[config.yaml](../transformation_service/config.yaml) for model and listen settings.
The evaluator and transformation service load the project-root `.env`
independently of the shell's current directory. Existing environment variables
win. A model's omitted
`base_url` uses `LITELLM_BASE_URL`; `api_key_env` defaults to `LITELLM_API_KEY`.
The supplied evaluator YAML resolves `${LITELLM_JUDGE_MODEL}` for the judge, while
the transformation YAML resolves `${LITELLM_TRANSFORMATION_MODEL}` for its model.
`LITELLM_MODEL` selects only the privacy guard model. These three names are independent;
they may identify different models on the same gateway. A literal model name in
YAML can replace the corresponding environment reference. Explicit `base_url`
values override the shared gateway default. Actual keys are never configuration
fields or snapshot contents.

All relative paths resolve against their containing YAML file. Unknown settings
are rejected. Judge generation uses plain text for a strict 0–3 score; the
transformation service requests a JSON object. Neither integration silently
changes models or retries requests.

`evaluation.restoration_modes` selects `prepared`, `service`, or both. Prepared-only
mode requires `evaluation.prepared_cases`, with no transformer configuration or
transformation HTTP calls. Service mode requires `transformer.url`. Inactive modes
are omitted from requests and reports. Use a new prepared-data directory when
changing the selection; existing comparison inputs remain fixed.

See [Evaluation protocol](EVALUATION.md) for semantics and
[Evaluation guide](../contrib/EVALUATION_GUIDE.md) for configuration and execution.
