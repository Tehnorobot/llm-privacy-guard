# API

The API accepts one JSON object per request. Arrays, file uploads, and a `texts`
field are not supported. All text fields must be strings; an empty string is valid.
Unknown fields are rejected. The request and response models are defined in
[document schemas](../schemas/documents.py). The service exposes interactive
API documentation at `/docs` and its OpenAPI schema at `/openapi.json`.

## Anonymization

`POST /v1/anonymize`

Request:

```json
{
  "text": "John Smith received a letter."
}
```

Example response:

```json
{
  "text": "<PERSON_1> received a letter.",
  "metadata": {
    "mapping": {
      "<PERSON_1>": {
        "original": "John Smith",
        "type": "PERSON"
      }
    }
  }
}
```

The B2 model returns detected values and their types. The service applies spans
and builds the mapping from the original text. Each original value must be an
exact source substring. Newly generated markers must not
conflict with the source and must have corresponding mapping entries.
Every mapping key must occur in the result. If no data is hidden, the expected
result is unchanged text with an empty mapping.

The initial prompt targets names, phone numbers, email and postal addresses,
dates of birth, personal identifiers, bank accounts, card numbers, IP addresses,
and access secrets. Ordinary dates, amounts, and public organization names are
not hidden by themselves. Identical values reuse a marker; different original
word forms receive separate markers.

### Hybrid Anonymization

`POST /v1/hybrid/{dataset}/anonymize` uses the same JSON request and response.
The dataset key selects its local RuBERT checkpoint. A successful response based
only on RuBERT after a B2 failure includes `X-Privacy-Guard-B2-Fallback`.
See [Hybrid test evaluation](HYBRID_EVALUATION.md) for dataset keys and startup.

## Metadata

| Field | Meaning |
|---|---|
| `mapping` | Object mapping markers to their original values and categories. |
| `original` | Nonempty original value, including its original word form. |
| `type` | Uppercase category name, such as `PERSON` or `PHONE`. |

Mapping keys follow `<TYPE_N>`, with uppercase letters, digits, and underscores
in `TYPE`, and digits in `N`. For example, `<PERSON_1>` is valid. Keep metadata
with its document: it contains the original private values.

## Restoration

`POST /v1/deanonymize`

Request:

```json
{
  "text": "This is <PERSON_1> account. Keep <UNKNOWN_7> unchanged.",
  "metadata": {
    "mapping": {
      "<PERSON_1>": {
        "original": "John Smith",
        "type": "PERSON"
      }
    }
  }
}
```

Example response:

```json
{
  "text": "This is John Smith's account. Keep <UNKNOWN_7> unchanged."
}
```

The service normalizes minor casing or spacing alterations of known markers
when they unambiguously match a single mapping key and that exact key does not
already occur in the text (for example, `< person_1 >` → `<PERSON_1>`). Empty
texts, documents without known markers, and documents containing only
exact-identifier markers (`PHONE`, `EMAIL`, `CREDIT_CARD`, `IP_ADDRESS`,
`PERSONAL_ID`, `BANK_ACCOUNT`, `TOKEN`, `DATE_OF_BIRTH`) are restored
deterministically without calling the LLM. When `PERSON`, `ADDRESS`, or custom
category markers are present, the LLM restores them contextually while exact
identifiers and unknown markers are verified verbatim. Unknown markers remain
ordinary text; if the model drops or alters them, leaves a known marker
unresolved, or alters an exact identifier, the response is rejected with HTTP
502 and a specific, PII-free explanation. Unused mapping entries are allowed.
The result contains only `text`.

The prompts require preserving other content, whitespace, line breaks, and the
document's language. These are generation instructions; the baseline does not
prove preservation of every character outside replacements.

## Errors

```json
{
  "error": {
    "code": "INVALID_LLM_RESPONSE",
    "message": "The LLM returned an incomplete or invalid result."
  }
}
```

| HTTP | Code | Meaning |
|---|---|---|
| 422 | `INVALID_REQUEST` | Invalid input fields, types, or metadata, including batch input. |
| 502 | `INVALID_LLM_RESPONSE` | Invalid gateway structure, invalid JSON, truncation, or failed document consistency checks. |
| 502 | `LLM_REQUEST_FAILED` | LiteLLM rejected or failed the request, including upstream authentication, quota, or context errors. |
| 503 | `LLM_UNAVAILABLE` | Connection to LiteLLM failed. |
| 504 | `LLM_TIMEOUT` | The SDK request timed out. |

Error responses omit raw provider bodies and validation details.
The baseline has no built-in client authentication.

## Separate Transformation Service

The transformation application exposes `POST /transform` on its own server.
It accepts `{"text": "Email <EMAIL_1>."}` and returns, for example,
`{"text": "Contact <EMAIL_1>."}`. It rejects arrays, metadata, and extra fields.
Every angle-bracket placeholder must retain its exact spelling and occurrence
count. Invalid generated JSON or changed placeholders produce HTTP 502 with
`INVALID_LLM_RESPONSE`. Request and upstream errors use the same public error
shape and status categories as above.

This service receives only masked text from the evaluator. Mappings remain local
and are supplied to the target restoration endpoint later. Semantic preservation
depends on the transformation prompt; the server's structural validation does
not prove that every fact is preserved. See [Evaluation](EVALUATION.md).
