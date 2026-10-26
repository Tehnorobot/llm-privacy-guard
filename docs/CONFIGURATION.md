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
connection values prevent construction of the normal runtime client. The model
name is captured as the client's default when its module is imported. Existing
clients do not observe subsequent environment changes.

Only anonymization uses the configured model. Restoration is local. There is no
per-request model selection or built-in provider routing beyond the gateway.

## Generation Request

[LiteLLM.generate()](../models/llms/litellm_model.py) uses `AsyncOpenAI` with the
configured base URL and sends a Chat Completions request containing:

- `model`: the configured model name;
- `messages[0]`: a system instruction and the expected output JSON Schema;
- `messages[1]`: the complete input document serialized as JSON;
- `response_format`: `{"type": "json_object"}`;
- `temperature`: `0`.

The gateway and model must support this protocol. The application sends no
explicit generation-length limit and does not override the SDK timeout.
Automatic SDK retries are disabled with `max_retries=0`.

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
