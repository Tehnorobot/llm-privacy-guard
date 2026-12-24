# Error Analysis

[Overview](README.md) · [Methodology](METHODOLOGY.md) · [Results](RESULTS.md) · [Reproduction](REPRODUCE.md)

The analysis uses the actual masking positions reconstructed from the
archived NER predictions and the same frozen reference annotations as
the independent evaluator. These are disagreements with reference
annotations, not automatically verified instances of privacy leakage
or unnecessary redaction. Source documents and entity mappings are
intentionally excluded from this report.

## 1. Errors by dataset

| Dataset | Model | FN chars | FP chars | Docs with FN | Docs with FP | Any-error docs | Fully missed mentions | Partial misses |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RedMadRobot | RuBERT | 179 | 188 | 15 | 19 | 31 | 12 | 5 |
| RedMadRobot | XLM-R | 139 | 214 | 12 | 45 | 55 | 9 | 6 |
| Russian PII 66K | RuBERT | 0 | 11 | 0 | 11 | 11 | 0 | 0 |
| Russian PII 66K | XLM-R | 0 | 61 | 0 | 59 | 59 | 0 | 0 |
| Hard Data | RuBERT | 707 | 2,569 | 39 | 106 | 123 | 58 | 56 |
| Hard Data | XLM-R | 439 | 3,169 | 24 | 140 | 146 | 48 | 44 |

These are the six validation-selected checkpoints; each row represents
500 documents. The number of documents with any error is a union,
not the sum of FN and FP document counts. Full results for all eight
runs are in [summary.csv](results/summary.csv).

![Character-level FN and FP counts for all eight runs](figures/09_character_errors.png)

*Figure 1. Absolute character counts on the three fixed test sets.
Panel scales differ by corpus.*

![Fully missed and partially masked mentions](figures/10_missed_mentions.png)

*Figure 2. A fully missed gold mention has no covered evaluated
characters; a partially masked one has both covered and uncovered
evaluated characters.*

XLM-R generally trades additional masking for fewer missed gold
characters. On Hard Data it reduces FN characters by approximately
38% relative to RuBERT (707 → 439), but increases FP characters
by approximately 23% (2,569 → 3,169). Whether this trade-off is
desirable depends on the system's privacy and utility policy.

## 2. Errors by PII category

Counts below attribute FN characters to gold categories and FP
characters to the model's predicted categories. They are counts of
character positions, not numbers of whole entities. Class frequencies
and typical entity lengths affect such counts; a high count does not
necessarily imply the worst per-entity recall.

### RedMadRobot

![RedMadRobot category errors](figures/11_errors_redmadrobot.png)

*Figure 3. Top seven categories per error direction, ranked by the
combined count across the two selected models.*

The largest missed-character category for both encoders is PERSON
(70 for RuBERT and 50 for XLM-R). Both leave 30 gold SHIPMENT_ID
characters uncovered. ADDRESS contributes 19 and 30 FN characters,
respectively. RuBERT also leaves CREDIT_CARD and VEHICLE_IDENTIFIER
characters visible. XLM-R shows more FP in ORDER_ID, PERSONAL_ID and
ORG_REGISTRATION_ID; these cases merit context-aware inspection.

The 16-epoch RuBERT run has fewer FP characters than the 8-epoch run
(188 vs. 238) but more FN characters (179 vs. 143). The 8-epoch XLM-R
run has fewer FN characters (96) than its 16-epoch counterpart (139)
at the cost of more FP (259 vs. 214). Improved strict validation F1
did not monotonically improve privacy-oriented test coverage.

[Typed entity F1 by RedMadRobot class](figures/14_entity_f1_redmadrobot.png)
shows why the micro-averaged score is not sufficient to describe rare
classes. The plotted support counts distinguish common categories from
categories represented by only a few gold mentions.

### Russian PII 66K

![Russian PII 66K category errors](figures/12_errors_russian_pii_66k.png)

*Figure 4. Both models cover every evaluated gold character; the FN
panel is therefore empty. The FP panel displays the boundary errors.*

The RuBERT checkpoint produces 11 extra characters: six attributed to
DRIVERLICENSENUM and five to CREDITCARDNUMBER. XLM-R produces 61 extra
characters, led by TELEPHONENUM (10), ZIPCODE (8) and BUILDINGNUM (7).
All of these extra characters are associated with predicted spans that
also intersect gold; neither checkpoint has a wholly outside-gold FP
span. No gold mention is partially or fully missed.

This explains why the strict entity F1 difference (99.19% vs. 96.19%)
is much larger than the character F1 difference (99.97% vs. 99.84%).
The prior token-boundary audit identified 11 gold spans crossing
WordPiece boundaries and 61 crossing SentencePiece boundaries on this
test set. Exact extraction is constrained by the tokenizer's
representation, even with nearly perfect coverage.

[Typed entity F1 by 66K class](figures/15_entity_f1_russian_pii_66k.png).
The near-zero masking error is a corpus-specific result. More epochs
are unlikely to address a token-boundary representation limitation
without changing the decoding/representation strategy.

### Hard Data

![Hard Data category errors](figures/13_errors_hard_data.png)

*Figure 5. ADDRESS and PERSON contribute the largest absolute numbers
of both missed and extra characters.*

| Category | RuBERT FN chars | XLM-R FN chars | RuBERT FP chars | XLM-R FP chars |
|---|---:|---:|---:|---:|
| ADDRESS | 356 | 246 | 1,664 | 1,834 |
| PERSON | 305 | 165 | 593 | 695 |
| BANK_ACCOUNT | 46 | 17 | 175 | 452 |

ADDRESS and PERSON account for the dominant share of gold character
misses. XLM-R reduces the misses in both, but increases extra coverage.
BANK_ACCOUNT also shows a pronounced recall–precision trade-off.

Hard Data has 4,882 gold mentions across only 500 test documents,
compared with 677 for RedMadRobot and 1,602 for 66K. Its absolute error
counts cannot be compared directly to the other corpora. The
[class-specific F1 graph](figures/16_entity_f1_hard_data.png) pairs each
score with test support; classes with no gold examples are omitted.

## 3. Failure patterns and example interpretation

The following illustrative examples are fictional. They demonstrate
how the reported errors arise without disclosing any actual corpus PII.
They are not quotations from test documents.

| Pattern | Gold span(s) | Predicted span(s) | Consequence |
|---|---|---|---|
| Fully missed | `Alex Example` | none | All gold name characters remain visible |
| Partial miss | `Alex Example` | `Alex` | The surname remains visible |
| Boundary extension | `Example Street` | `12 Example Street` | Gold is hidden; extra house-number characters count as FP if unannotated |
| Outside-reference masking | `EX-123` | `invoice EX-123`, `paid` | Extra descriptor or independent text may be hidden |
| Incorrect entity type | `EX-123` as ORDER_ID | same offsets as SHIPMENT_ID | Masking coverage can be correct while strict typed recognition fails |

An unannotated house number or initial may actually be confidential in
context; FP is therefore operationally a discrepancy with gold. A
manual reference review should distinguish genuine unnecessary masking
from incomplete annotations. No annotation was changed during this
analysis.

### Boundary-related FP vs wholly outside-reference FP

The independent audit also counts predicted spans that contain any
extra evaluated characters and intersect the gold reference
(`fp_boundary`), or are entirely outside it (`fp_outside`). These
are span counts, not character counts:

| Dataset | Model | Boundary FP spans | Outside-reference FP spans |
|---|---|---:|---:|
| RedMadRobot | RuBERT | 11 | 21 |
| RedMadRobot | XLM-R | 32 | 24 |
| Russian PII 66K | RuBERT | 11 | 0 |
| Russian PII 66K | XLM-R | 61 | 0 |
| Hard Data | RuBERT | 111 | 107 |
| Hard Data | XLM-R | 178 | 143 |

This distinction helps separate offset/boundary problems from entirely
unmatched masked values. It cannot alone establish whether a masked
fragment is genuinely sensitive.

## 4. Recommended follow-up priorities

1. Review fully missed PERSON, ADDRESS and structured identifiers
   in the authorized local HTML documents; prioritize exposure risk
   over sheer error counts.
2. Examine tokenizer boundary limitations and rule-based span refinement
   on validation, retaining the original gold offsets and masking
   contract.
3. Experiment with a longer Hard Data RuBERT training schedule; choose
   by validation before inspecting any new test results.
4. Evaluate rare and unseen categories with independent labeled data,
   rather than interpreting high micro-F1 as uniform coverage.

The complete machine-readable class analysis is in
[by_type.csv](results/by_type.csv), and the independent audit reports
are in each [experiment directory](results/experiments/).
The private `runs/<dataset>/<run>/masking_audit/errors.html` files
show the source text, gold reference, actual replacements and
highlighted FP/FN for document-level inspection. Do not distribute
them without authorization.
