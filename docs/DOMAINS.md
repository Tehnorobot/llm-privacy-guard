# Domain Model

## Document

A document is one string, including its whitespace, line breaks, punctuation,
and Unicode characters. The service does not interpret a file format or preserve
layout beyond what is represented in that string. An empty string is valid.

[TextDocument](../schemas/documents.py) contains only `text`.
`AnonymizedDocument` extends it with `metadata`. The same anonymized-document
format is used for anonymization output and restoration input.

## Protected Value and Mention

A protected value is information selected for replacement, such as a person's
name or phone number. A mention is a particular occurrence of that value.
Repeated mentions with the same spelling and tag use the same marker. Different
source forms have separate markers so their exact originals remain available.
The hybrid uses character offsets internally. The API returns the masked text and
its replacement mapping.

## Protection Categories

The [B2 detection prompt](../prompts/anonymization.py) requests the following categories.

| Category | Intended content |
|---|---|
| `PERSON` | People's names |
| `PHONE` | Phone numbers |
| `EMAIL` | Email addresses |
| `ADDRESS` | Postal addresses |
| `DATE_OF_BIRTH` | Dates identifying a person's birth |
| `PERSONAL_ID` | Personal identifiers |
| `BANK_ACCOUNT` | Bank account numbers |
| `CREDIT_CARD` | Credit card numbers |
| `IP_ADDRESS` | IP addresses |
| `TOKEN` | Access secrets and credentials |

The RuBERT checkpoints contribute tags from their respective training label sets,
including cities, usernames, and order identifiers. B2 also finds labeled tax
and bank requisites through [local rules](../services/requisite_rules.py).
The mapping schema accepts the resulting uppercase category names.

## Marker

A marker is a replacement string such as `<PERSON_1>`. Mapping keys match
`<[A-Z][A-Z0-9_]*_[0-9]+>`, with the entire key matching that expression.
The number is a document-local label, not a global identity. The same marker may
refer to different people in independent documents.

New markers must not already occur in the source text. The service checks this
for every returned mapping entry. Pre-existing marker-like text can remain
ordinary text if no mapping entry assigns it a new meaning.

## Mapping and Metadata

[Metadata](../schemas/documents.py) contains only a `mapping` object.
Each mapping entry contains:

- `original`: a nonempty string with the source value's exact spelling;
- `type`: an uppercase category identifier.

An empty mapping is valid. Restoration may receive entries that are not used in
the current text. Metadata is supplied by the caller; the service does not
retrieve it from a session or database. A syntactically valid mapping does not
prove that it belongs to the supplied text.

## Restored Text

Restored text is the input text after replacing known markers. The service
substitutes exact identifiers directly. Names and proper nouns can be inflected according to sentence context,
including Russian grammatical cases. This is contextual restoration, not a
promise of character-for-character equality for every source/response pair.
The response contains only `text` and does not modify or return the mapping.
