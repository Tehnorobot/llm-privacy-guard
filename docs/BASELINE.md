# LLM Anonymization Baseline

## Purpose

The service hides selected private values in a text while retaining metadata
that can restore them later. The anonymized text can be processed separately;
restoration uses the returned mapping to replace known markers in that text.

The transformation is reversible pseudonymization: the metadata retains the
original values. In this project, "anonymization" names that API operation.
It does not mean irreversible removal of information or encryption.

## Supported Operations

| Operation | Input | Output |
|---|---|---|
| Anonymization | One document's text | Transformed text and restoration metadata |
| Restoration | Text containing markers and its metadata | Restored text |

One configured LLM performs both operations with separate English instructions.
The service sends the complete document in one generation request. It checks
formats and selected consistency conditions around the model's result.

The baseline intentionally leaves entity detection, replacement, and contextual
restoration to the LLM. There is no separate rules-based detector or deterministic
replacement engine. This makes model behavior the starting point for comparing
future implementations under the same [API contract](API.md).

## Text Behavior

The anonymization prompt requests changes only to protected values. Other
content, formatting, whitespace, and the original language should remain intact.
Restoration may adjust a name's grammatical form to the new sentence while
preserving the underlying identity. Exact identifiers such as phone numbers
should retain their original spelling.

Unknown markers are ordinary text. They are not resolved by guessing and are
not rejected merely because they are absent from the mapping.

## Scope

- Each request contains one text document, already extracted into a JSON string.
- Metadata belongs to that document and is retained by the caller.
- Requests do not share document history, entity state, or a mapping store.
- The service does not call a separate task-solving model after anonymization.
- File extraction, batching, chunking, and cross-document identity tracking are
  not implemented.

Inputs and metadata are sent to the configured LiteLLM gateway. The service
itself does not persist document contents or mappings. Gateway storage and
logging behavior are outside the service implementation.

See [Correctness and limitations](QUALITY.md) for the difference between a valid
result and an empirically accurate anonymization.
