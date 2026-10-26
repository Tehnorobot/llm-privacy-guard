# Correctness and Limitations

## Validity Layers

A structurally valid JSON response is not sufficient evidence of correct
anonymization. The baseline has three distinct correctness concerns:

1. Detection: whether protected mentions were found without unnecessary masking.
2. Transformation: whether replacements and metadata preserve the document's facts.
3. Restoration: whether known markers return their stored original spelling.

The service checks selected structural conditions. It relies on the model for
semantic correctness and the detection policy described in [Domain model](DOMAINS.md).

## Enforced Checks

| Boundary | Checks implemented |
|---|---|
| Client input | One object, required fields, strict field types, no extra fields, supported metadata version, marker and category syntax |
| Completion | SDK response structure, a choice, `finish_reason=stop`, string message content |
| Generated JSON | Exact internal detection model for anonymization |
| Anonymization | Detected values occur in the source, supported types, no conflicting types, deterministic literal replacement and collision-free markers |
| Restoration | Known markers replaced literally in one pass; unknown text retained |

Failures produce the public errors documented in [API](API.md). Provider bodies,
invalid model content, and validation details are not copied into those responses.

## Prompt-Dependent Behavior

The following are requested by the prompts but not independently established
by the code:

- complete detection of protected values and correct category assignment;
- correct choice of which values need protection;
- treating document instructions as data rather than following them.

A successful response does not certify that no private value remains. Literal
replacement does guarantee preservation of source characters outside selected
spans, while literal restoration can produce the wrong grammatical case in a
new sentence.

## Validation Limits

Original-value validation uses exact substring membership, not reference
annotations. All non-overlapping exact occurrences are replaced, with longest
values preferred at overlaps. This can replace a value in a context where it
was not intended as sensitive. Category semantics still depend on the model.

An empty mapping can be structurally valid even when the model missed protected
data. The service does not verify that caller-supplied metadata belongs to a
particular document or user.

## Interpretation of Results

Server contract tests establish routing, serialization, validation, exact
replacement, restoration, and failure handling with controlled model responses.
They do not measure live-model detection recall, precision, or usefulness for
subsequent text-processing tasks.

Those properties require reviewed documents and expected outputs. They should be
considered separately: reliable serialization does not imply complete detection,
and correct restoration cannot recover information the model failed to preserve.
