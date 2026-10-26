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

One configured LLM detects protected values in the complete document. The service
validates that detection list and performs literal replacement and restoration
in code. Anonymization uses one generation request; restoration uses none.

Entity detection remains model-dependent. There is no separate rules-based detector.
Deterministic replacement and restoration preserve all text outside selected
occurrences under the same [API contract](API.md).

## Text Behavior

The model returns exact protected substrings and types, not edited text. All exact
occurrences are replaced, using the longest candidate where values overlap.
Restoration inserts the stored original spelling literally; it does not inflect
names to fit a new sentence.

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
