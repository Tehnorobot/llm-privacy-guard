# Correctness and Limitations

## Validity Layers

Quality is assessed at three levels.

1. Detection: whether protected mentions were found without unnecessary masking.
2. Transformation: whether replacements and metadata preserve the document's facts.
3. Restoration: whether the correct original entities and grammatical forms return.

The service validates its inputs and applies replacements to source spans.
Detection quality depends on the RuBERT ensemble, the B2 detector, and their
span selection. See [Domain model](DOMAINS.md) for the category scope.

## Enforced Checks

| Boundary | Checks implemented |
|---|---|
| Client input | One object, required fields, strict field types, no extra fields, marker and category syntax |
| Completion | SDK response structure, a choice, `finish_reason=stop`, string message content |
| Generated JSON | Exact output model for the selected operation |
| Anonymization | Selected spans are in bounds and disjoint. Each new marker maps to the exact replaced substring. Existing markers and the text outside selected spans are preserved. |
| Restoration | Unknown input tokens are retained in at least their original counts; known mapping keys (including casing/spacing variants) do not remain in the output; exact-identifier originals occur at least as many times as their input markers |

Failures produce the public errors documented in [API](API.md). Provider bodies,
invalid model content, and validation details are not copied into those responses.

## Detection and Restoration Quality

Coverage comes from spans proposed by the two branches. The mask can miss a
value that neither branch detected, and a wider span can hide extra text.
Likewise, a field label can suggest the wrong category even when the boundaries
are correct. Measure these outcomes on annotated documents.

Unknown-token validation requires at least the input occurrence count of each
exact bracket token. The contextual restoration prompt asks the model to preserve
surrounding text. Semantic accuracy and grammatical form are measured separately.

The caller associates metadata with the document sent for restoration.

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
