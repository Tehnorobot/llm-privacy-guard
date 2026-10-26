# Document Processing Workflows

## Anonymization

1. Validate one input `TextDocument`.
2. Send the complete document to the model with `ANONYMIZATION_PROMPT` and the
   internal `DetectionResult` JSON Schema.
3. Validate the returned `values` list. Each `original` must be a nonempty exact
   source substring; its `type` must be supported. Conflicting types for the same
   value are rejected.
4. Scan the original text for all exact occurrences. At each overlapping position,
   use the longest detected value. Assign a document-local marker on first use,
   skipping markers already present in the source.
5. Assemble the result from unchanged source fragments and markers. Build mapping
   entries only for markers actually used.

Identical source spellings share a marker. Different word forms remain separate.
Empty detection lists return unchanged text and an empty mapping. Even empty input
follows the one-call detection path. Detection quality depends on the model;
replacement does not.

```text
Source:       John Smith received a letter.
Detected:     original "John Smith", type "PERSON"
Anonymized:   <PERSON_1> received a letter.
Mapping:      <PERSON_1> -> original "John Smith", type "PERSON"
```

## Restoration

1. Validate `AnonymizedDocument` and its caller-supplied metadata.
2. Replace known mapping keys in one pass with their exact `original` values.
3. Return a `TextDocument`; no model is called.

Unknown markers and all surrounding text remain unchanged. Unused mapping entries
are allowed. One-pass replacement does not recursively interpret marker-like text
inside an original value. Restoration is literal, so names are not inflected to fit
new sentence contexts.

## Independent Calls

The caller retains metadata and supplies it with text to restore. Restoration
does not require a preceding request to the same service instance. The restored
text can differ from the original anonymized document. No task-solving model,
conversation history, or cross-document mapping store is involved.

The [service implementation](../services/privacy_guard.py) performs both paths.
Public formats and errors are defined in [API](API.md).
