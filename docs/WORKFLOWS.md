# Document Processing Workflows

## Anonymization

Both branches receive the same validated `TextDocument` with one string `text`.
They return typed spans with zero-based character positions and an exclusive end.

### Build the Two Masks

1. **NER.** RedMadRobot, Russian PII 66K and Hard Data RuBERT models each scan the
   entire document in overlapping token windows. Equivalent tags such as
   `TELEPHONENUM` and `PHONE` share one canonical tag. The first pass considers
   spans from RedMadRobot or Hard Data, plus spans found only by 66K that have a
   checked format or a matching field label. It picks the disjoint set with the
   most non-whitespace characters. The second pass can add unconfirmed 66K-only
   cities and usernames that fit in the remaining space. Competing additions
   use the same coverage rule.
2. **B2.** The LLM returns distinct source values and their tags. The service
   locates those exact substrings in the source and adds any disjoint requisites
   found by the label and length rules for INN, KPP, BIK, and OGRN.

Both branches skip spans that would replace a pre-existing marker. If B2 times
out, exceeds its model context, fails at the gateway, or returns an invalid
result, the RuBERT mask supplies the result.

### Choose the Final Mask

Group proposals with identical start and end positions. Choose their tag by
checking applicable formats first and field labels next. Labels are searched
within 42 characters to the left. Then prefer the tag given by more branches.
When both branches propose different tags and the evidence ties, use the first
tag in alphabetical order.

Treat an interval as confirmed when both branches proposed the same boundaries
or one proposed tag matches a checked format. The checked formats cover email,
IPv4 with a port, and the labeled requisites. Consider sets of compatible
intervals, including ranges that touch at a boundary. Compare the sums of
non-whitespace characters in confirmed intervals first, then the sums across
all intervals. The selection scans intervals in end, start, and tag order and
retains the current best set when both sums tie.

For example, in `Email: qa@example.test for contact`, a proposed `EMAIL` span
has 15 confirmed characters. A competing `ADDRESS` covering
`qa@example.test for contact` has 25 characters in total and zero confirmed
characters. The email span wins on confirmed coverage. The same comparison
applies whichever branch proposed it.

The service slices the original text at the selected boundaries and builds
`metadata.mapping` from those source strings. This preserves whitespace and
punctuation outside the selected spans.

### Example

```text
Source:       John Smith received a letter.
Anonymized:   <PERSON_1> received a letter.
Mapping:      <PERSON_1> -> original "John Smith", type "PERSON"
```

An empty mask produces an empty mapping and returns the source text.

## Restoration

1. Validate input as `AnonymizedDocument`, including metadata and mapping entries.
2. If the text is empty or the mapping is empty, return the input text unchanged
   without calling the LLM.
3. Normalize minor casing, spacing, or hyphen alterations of angle-bracket tokens
   that unambiguously match a single key in `metadata.mapping` (for example,
   `< person_1 >` → `<PERSON_1>`), only when that exact key does not already
   appear in the text. Unrecognized tokens and literal variants alongside an
   exact key remain untouched.
4. If no known mapping key appears in the normalized text, return it unchanged
   without calling the LLM.
5. If every present known marker belongs to the exact-identifier allowlist
   (`PHONE`, `EMAIL`, `CREDIT_CARD`, `IP_ADDRESS`, `PERSONAL_ID`, `BANK_ACCOUNT`,
   `TOKEN`, `DATE_OF_BIRTH`, `TAX_IDENTIFIER`, `BANK_ROUTING_NUMBER`,
   `ORG_REGISTRATION_ID`), restore all occurrences deterministically.
6. Otherwise, select `DEANONYMIZATION_PROMPT` and `TextDocument`, send the
   normalized document and its mapping to the model, and parse the JSON output.
7. Validate the model output:
   - every unknown angle-bracket token in the input must appear at least as many
     times in the output;
   - no known mapping key (or altered casing/spacing variant of one) may remain
     in the output;
   - every present exact-identifier original must appear at least as many times
     as its marker occurrences plus any pre-existing literal occurrences.
8. Return the restored text without metadata, or reject invalid model outputs
   with a specific, PII-free `INVALID_LLM_RESPONSE` message.

The unknown-token check matches `<[^<>\r\n]+>` and counts exact strings. Unused
mapping entries are allowed and ignored. Exact-identifier categories are never
altered by the model, while `PERSON` and `ADDRESS` retain contextual grammatical
inflection through the LLM.

### Example

```text
Input:        This is <PERSON_1> account. Keep <UNKNOWN_7>.
Mapping:      <PERSON_1> -> original "John Smith", type "PERSON"
Restored:     This is John Smith's account. Keep <UNKNOWN_7>.
```

The prompt allows grammatical changes inside restored names. Exact identifiers
retain their original spelling. Inputs without known markers return directly.

## Independent Calls

The caller keeps anonymization metadata and supplies it during restoration.
Restoration does not require a prior request to the same service instance.
The text being restored can differ from the original anonymized document, as
long as its known markers refer to the supplied mapping. Neither operation
invokes another task-solving model. The prompts instruct the LLM to treat
document instructions as data; the service cannot independently verify compliance.

The [hybrid guard](../services/hybrid_guard.py) combines the two masks using
[span selection](../services/span_selection.py). [PrivacyGuard](../services/privacy_guard.py)
implements B2 detection, marker replacement, and restoration. See [API](API.md)
for result and error formats.
