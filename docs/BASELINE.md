# Reversible Anonymization Service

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

Anonymization combines the outputs of three RuBERT models with the B2
language-model detector. The service selects compatible spans and builds their
markers and mapping. Restoration handles exact identifiers deterministically
and calls the configured LLM for categories that may need inflection. Both
operations share the [document contract](API.md) with the LLM baseline.

## Text Behavior

Anonymization applies replacements to exact source substrings. Content, formatting,
and whitespace outside the selected spans are preserved.
Restoration may adjust a name's grammatical form to the new sentence while
preserving the underlying identity. Exact identifiers such as phone numbers
should retain their original spelling.

Unknown markers are ordinary text. They are not resolved by guessing and are
not rejected merely because they are absent from the mapping.

## Scope

- Each request contains one text document, already extracted into a JSON string.
- Metadata belongs to that document and is retained by the caller.
- RuBERT processes long documents in overlapping token windows. B2 receives
  the whole document in one generation request.
- The caller supplies masked text to any task-solving model, then sends its
  response and the corresponding metadata for restoration.

Inputs and metadata are sent to the configured LiteLLM gateway. The service
itself does not persist document contents or mappings. Gateway storage and
logging behavior are outside the service implementation.

See [Correctness and limitations](QUALITY.md) for the difference between a valid
result and an empirically accurate anonymization.
