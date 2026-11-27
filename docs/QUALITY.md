# Correctness and Limitations

## Validity Layers

A structurally valid JSON response is not sufficient evidence of correct
anonymization. The baseline has three distinct correctness concerns:

1. Detection: whether protected mentions were found without unnecessary masking.
2. Transformation: whether replacements and metadata preserve the document's facts.
3. Restoration: whether the correct original entities and grammatical forms return.

The service checks selected structural conditions. It relies on the model for
semantic correctness and the detection policy described in [Domain model](DOMAINS.md).

## Enforced Checks

| Boundary | Checks implemented |
|---|---|
| Client input | One object, required fields, strict field types, no extra fields, marker and category syntax |
| Completion | SDK response structure, a choice, `finish_reason=stop`, string message content |
| Generated JSON | Exact output model for the selected operation |
| Anonymization | New marker tokens have mappings; mapping markers do not collide with the source and occur in the output; originals occur in the source; hybrid post-detection reconciles missed rule/NER spans without altering LLM masks (skipped with a diagnostic event if the LLM output does not align verbatim to source) |
| Restoration | Unknown input tokens are retained in at least their original counts; known mapping keys do not remain in the output |

Failures produce the public errors documented in [API](API.md). Provider bodies,
invalid model content, and validation details are not copied into those responses.

## Prompt-Dependent Behavior

The following are requested by the prompts but not independently established
by the code:

- complete detection of protected values and correct category assignment;
- replacement of every occurrence and consistent reuse of markers;
- preservation of all non-protected content, meaning, whitespace, and language;
- correct identity and grammatical form during restoration;
- exact recovery of phone numbers and other fixed identifiers;
- treating document instructions as data rather than following them.

A successful response therefore does not certify that no private value remains.
Similarly, a recovered name can satisfy the JSON format and still be incorrect.

## Validation Limits

Original-value validation uses substring membership, not a reference annotation
or a complete reconstruction of replacement spans. It does not prove that a
value was replaced at the right location or that its original no longer appears.
Marker and category syntax are checked separately; category semantics are not
inferred from the marker name by code.

Unknown-token validation requires at least the input occurrence count of each
exact bracket token. It does not establish full character-level preservation of surrounding
text. Known-marker validation rejects unresolved keys but does not determine
whether the generated replacement names the right person.

An empty mapping can be structurally valid even when the model missed protected
data. The service does not verify that caller-supplied metadata belongs to a
particular document or user.

## Interpretation of Results

Server contract tests establish routing, serialization, validation, and failure
handling with controlled model responses. They do not measure live-model recall,
precision, grammatical accuracy, or usefulness for subsequent text-processing tasks.

Those properties require reviewed documents and expected outputs. They should be
considered separately: reliable serialization does not imply complete detection,
and correct restoration cannot recover information the model failed to preserve.

The implemented [evaluation protocol](EVALUATION.md) measures actual masking
against reviewed source spans and restoration after text changes through an
independent LLM judge. Contract tests use simulated models; they establish the
pipeline's counting, artifact handling, failure behavior, and continuation logic,
not the live quality of anonymization, language detection, or judging. Source
exclusions and judge calibration must be reviewed before interpreting benchmark
results. Transformation fact preservation remains prompt-dependent.
