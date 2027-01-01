# Diagnostic Logs

The privacy guard service, transformation service, and evaluator write structured JSON Lines
to the project-root `logs/` directory. Each line is one timestamped event. The
same records also go to standard error. Files rotate at 10 MB, with three backup
files per component. Logs are excluded from Git.

| File | Events |
|---|---|
| `privacy_guard.jsonl` | Target HTTP operations, model completions, upstream errors, invalid results |
| `transformation_service.jsonl` | Transform operations, model completions, upstream errors, invalid JSON and placeholder changes |
| `evaluation.jsonl` | Requests to target/transformer, transport failures, judge calls, invalid judge results, CLI failures |

## Correlation and Timing

Each evaluation HTTP attempt generates an `X-Request-ID` header. The server
uses the same ID in its diagnostic context and returns it in the response header.
The evaluator logs that ID together with the document ID. Retry attempts have
different request IDs, while their document ID remains the same. Concurrent
requests use separate context variables.

Server HTTP events include the route, method, status, and elapsed seconds. Model
events include the configured model, elapsed seconds, and completion finish
reason when one is available. A `length` finish reason, for example, distinguishes
an unfinished completion from invalid JSON or placeholder changes detected later.

The `hybrid_anonymization` event includes the counts of NER, B2 and selected spans.
`b2_error` records the fallback reason when the response uses the NER mask.

Error events include exception classes, chained causes, and stack locations
(file, line, and function). Upstream HTTP errors include the upstream status and
provider request ID when supplied by the SDK, plus recognized machine-readable
error codes such as `context_length_exceeded` or `rate_limit_exceeded`.

`INVALID_LLM_RESPONSE` on the transformation server distinguishes invalid JSON,
changed placeholders, incomplete completions, and missing completion text.
Pydantic failures include validation error types, without invalid input values.
`LLM_TIMEOUT` identifies the upstream SDK timeout; evaluator HTTP timeouts are
logged separately as transport failures.

## Content Boundaries

Diagnostic logs do not contain document text, metadata mappings, generated text,
prompts, API keys, HTTP headers, raw provider bodies, or arbitrary exception
messages. Provider messages and exception text can echo private input, so the
logger deliberately retains structured error information and stack locations
instead of serializing the full exception. Frame locals and source-code excerpts
are also omitted. Document IDs, model names, and source file paths are operational
metadata and remain visible.

Provider-side diagnostics belong to the remote LiteLLM deployment and can be
correlated through provider request IDs when available. Raw response journals
are separate benchmark artifacts; they may contain private document data and
are not copied into diagnostic logs.
