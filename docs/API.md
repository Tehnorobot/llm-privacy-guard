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
    "schema_version": 1,
    "mapping": {
      "<PERSON_1>": {
        "original": "John Smith",
        "type": "PERSON"
      }
    }
  }
}
```

The model returns a list of exact source values and categories. The service
generates the anonymized text and metadata by literal replacement. Every exact
occurrence is replaced; the longest detected value wins at an overlap. New
markers do not conflict with the source. With no detected values, the text is
unchanged and the mapping is empty.

The initial prompt targets names, phone numbers, email and postal addresses,
dates of birth, personal identifiers, bank accounts, card numbers, IP addresses,
and access secrets. Ordinary dates, amounts, and public organization names are
not hidden by themselves. Identical values reuse a marker; different original
word forms receive separate markers.

## Metadata

| Field | Meaning |
|---|---|
| `schema_version` | Integer `1`; other versions and booleans are rejected. |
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
    "schema_version": 1,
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
  "text": "This is John Smith account. Keep <UNKNOWN_7> unchanged."
}
```

The service restores known markers literally, without a model call or grammatical
adjustment. Unknown markers remain ordinary text. Unused mapping entries are
allowed. The result contains only `text`. All other characters are preserved.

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
