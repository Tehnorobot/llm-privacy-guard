import csv
import json

import pytest

from evaluation.alignment import gold_case
from evaluation.datasets.nemotron import DatasetProcessor as Nemotron
from evaluation.datasets.redact import DatasetProcessor as Redact
from evaluation.datasets.redmadrobot import DatasetProcessor as RedMadRobot
from evaluation.metrics import anonymization_counts
from evaluation.policy import resolve_annotation_overlaps
from evaluation.preparation import dataset_processor
from evaluation.schemas import Entity


def test_redmadrobot_aligns_original_punctuation_and_case(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "text": "Email:John@example.com.",
                    "tokens": ["Email", ":", "JOHN@EXAMPLE.COM", "."],
                    "ner_tags": ["O", "O", "B-EMAIL", "O"],
                }
            ]
        ),
        encoding="utf-8",
    )
    result = list(RedMadRobot().load(path))[0]
    assert result.text[result.entities[0].start : result.entities[0].end] == "John@example.com"
    assert result.entities[0].start == 6
    assert result.languages == ["ru"]


def test_redmadrobot_reads_quoted_csv_without_rejoining_tokens(tmp_path):
    path = tmp_path / "test.csv"
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["text", "tokens", "ner_tags"])
        writer.writeheader()
        writer.writerow(
            {
                "text": "Name:Alice.\n",
                "tokens": json.dumps(["Name", ":", "Alice", "."]),
                "ner_tags": json.dumps(["O", "O", "B-FIRST_NAME", "O"]),
            }
        )
    document = list(RedMadRobot().load(path))[0]
    assert document.text == "Name:Alice.\n"
    assert document.entities[0].start == 5


def test_redmadrobot_rejects_skipped_source_characters(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "text": "Email:john@example.com.",
                    "tokens": ["Email", "john@example.com", "."],
                    "ner_tags": ["O", "B-EMAIL", "O"],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = RedMadRobot()
    assert list(processor.load(path)) == []
    assert processor.decisions[0]["reason"] == "token_alignment_failed"


def test_nemotron_parses_python_literal_spans_and_preserves_offsets(tmp_path):
    path = tmp_path / "data.jsonl"
    row = {
        "uid": "one",
        "text": "Name: Alice.",
        "spans": "[{'start': 6, 'end': 11, 'label': 'first_name', 'text': 'Alice'}]",
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    result = list(Nemotron().load(path))[0]
    assert result.id == "nemotron:one"
    assert result.entities[0].type == "PERSON"
    assert (result.entities[0].start, result.entities[0].end) == (6, 11)


def test_redact_does_not_assume_a_single_language_for_code_switching(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "record_id": 42,
                    "text": "Name Alice.",
                    "axes": {"language": "EN", "code_switching": "light"},
                    "entities": [
                        {
                            "start": 5,
                            "end": 10,
                            "entity_type": "Full_Name",
                            "entity_string": "Alice",
                            "disclosed": True,
                            "disclosure_form": "complete",
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    result = list(Redact().load(path))[0]
    assert result.languages == []
    assert result.language_source == "detector"
    assert result.entities[0].type == "PERSON"


def test_uncertain_location_is_explicitly_excluded(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "one",
                    "text": "Weather in Paris.",
                    "spans": [{"start": 11, "end": 16, "label": "city"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = Nemotron()
    result = list(processor.load(path))[0]
    assert not result.entities
    assert result.ignore_regions[0].start == 11
    assert processor.decisions[0]["reason"] == "context_required"


def test_misaligned_annotation_is_never_silently_fixed(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "one",
                    "text": "Alice.",
                    "spans": [{"start": 0, "end": 4, "label": "first_name", "text": "Alice"}],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = Nemotron()
    assert list(processor.load(path)) == []
    assert processor.decisions[0]["reason"] == "annotation_text_mismatch"


def test_processors_are_restricted_to_the_dataset_package():
    with pytest.raises(ValueError, match="Unknown dataset processor"):
        dataset_processor("does_not_exist")


def test_nemotron_parquet_directory(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    parquet.write_table(
        arrow.Table.from_pylist(
            [
                {
                    "uid": "one",
                    "text": "Alice.",
                    "spans": json.dumps(
                        [{"start": 0, "end": 5, "label": "first_name", "text": "Alice"}]
                    ),
                },
                {"uid": "two", "text": "Public text.", "spans": "[]"},
            ]
        ),
        tmp_path / "part-000.parquet",
    )
    result = list(Nemotron().load(tmp_path))
    assert [item.id for item in result] == ["nemotron:one", "nemotron:two"]
    assert result[0].entities[0].end == 5


def test_invalid_document_is_audited_and_next_document_is_preserved(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "bad",
                    "text": "Alice.",
                    "spans": [{"start": 0, "end": 4, "label": "first_name", "text": "Alice"}],
                },
                {
                    "uid": "good",
                    "text": "Brian.",
                    "spans": [{"start": 0, "end": 5, "label": "first_name", "text": "Brian"}],
                },
            ]
        ),
        encoding="utf-8",
    )
    processor = Nemotron()
    assert [item.id for item in processor.load(path)] == ["nemotron:good"]
    assert processor.decisions == [
        {"id": "nemotron:bad", "decision": "exclude_document", "reason": "annotation_text_mismatch"}
    ]


def test_redact_nested_city_does_not_exclude_a_personal_address(tmp_path):
    text = "Home: 12 Pine St, York."
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "record_id": 16,
                    "text": text,
                    "axes": {"language": "EN"},
                    "entities": [
                        {
                            "start": 6,
                            "end": 22,
                            "entity_type": "Address_Personal",
                            "entity_string": text[6:22],
                            "disclosed": True,
                            "disclosure_form": "complete",
                        },
                        {
                            "start": 18,
                            "end": 22,
                            "entity_type": "City",
                            "entity_string": text[18:22],
                            "disclosed": True,
                            "disclosure_form": "complete",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = Redact()
    document = list(processor.load(path))[0]
    assert document.ignore_regions == []
    assert document.entities[0].type == "ADDRESS"
    assert (document.entities[0].start, document.entities[0].end) == (6, 22)
    assert gold_case(document).request.text == "Home: <ADDRESS_1>."
    assert anonymization_counts(document, [], None)["fn_char"] == 13
    assert processor.decisions == []
    assert processor.corrections[0]["reason"] == "explicit_target_takes_precedence"
    assert processor.corrections[0]["remaining_regions"] == []


@pytest.mark.parametrize(
    "target,ambiguous,remaining",
    [
        ((4, 8), (5, 7), []),
        ((4, 8), (0, 6), [(0, 4)]),
        ((4, 8), (6, 12), [(8, 12)]),
        ((4, 8), (0, 12), [(0, 4), (8, 12)]),
        ((4, 8), (8, 12), [(8, 12)]),
    ],
)
def test_only_target_overlap_is_removed_from_ignored_regions(target, ambiguous, remaining):
    entities = [Entity(start=target[0], end=target[1], type="ADDRESS")]
    decisions = [
        {
            "id": "test:1",
            "start": ambiguous[0],
            "end": ambiguous[1],
            "label": "CITY",
            "decision": "ignore",
            "reason": "context_required",
        }
    ]
    ignored, exclusions, corrections = resolve_annotation_overlaps(entities, decisions)
    assert [(span.start, span.end) for span in ignored] == remaining
    assert [(item["start"], item["end"]) for item in exclusions] == remaining
    assert len(corrections) == int(target[0] < ambiguous[1] and ambiguous[0] < target[1])


def test_conflicting_disclosure_is_excluded_instead_of_becoming_a_positive(tmp_path):
    def mention(disclosed):
        return {
            "start": 0,
            "end": 5,
            "entity_type": "Full_Name",
            "entity_string": "Alice",
            "disclosed": disclosed,
            "disclosure_form": "complete",
        }

    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {"record_id": 1, "text": "Alice.", "entities": [mention(True), mention(False)]},
                {"record_id": 2, "text": "Alice.", "entities": [mention(True)]},
            ]
        ),
        encoding="utf-8",
    )
    processor = Redact()
    assert [document.id.split(":")[:2] for document in processor.load(path)] == [["redact", "2"]]
    assert processor.decisions[0]["id"].startswith("redact:1:")
    assert processor.decisions[0]["decision"] == "exclude_document"
    assert processor.decisions[0]["reason"] == "conflicting_disclosure_annotations"


def test_redact_reused_record_numbers_get_stable_unique_ids(tmp_path):
    rows = [
        {"record_id": 3, "text": text, "entities": []}
        for text in ("First public document.", "Second public document.")
    ]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    documents = list(Redact().load(path))
    assert len({document.id for document in documents}) == 2
    assert all(document.id.startswith("redact:3:") for document in documents)
    path.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    reordered = list(Redact().load(path))
    assert {doc.text: doc.id for doc in documents} == {doc.text: doc.id for doc in reordered}


def test_equal_target_spans_with_different_types_are_audited(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "conflicting",
                    "text": "Alice.",
                    "spans": [
                        {"start": 0, "end": 5, "label": "first_name"},
                        {"start": 0, "end": 5, "label": "personal_id"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = Nemotron()
    assert list(processor.load(path)) == []
    assert processor.decisions[0]["reason"] == "conflicting_target_annotations"


def test_nemotron_device_identifier_keeps_other_entities_evaluable(tmp_path):
    text = "Device SN-42; email a@example.com."
    email_start = text.index("a@example.com")
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "device",
                    "text": text,
                    "spans": [
                        {"start": 7, "end": 12, "label": "device_identifier", "text": "SN-42"},
                        {
                            "start": email_start,
                            "end": email_start + 13,
                            "label": "email",
                            "text": "a@example.com",
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    processor = Nemotron()
    document = list(processor.load(path))[0]
    assert document.text == text
    assert [entity.type for entity in document.entities] == ["EMAIL"]
    assert [(span.start, span.end) for span in document.ignore_regions] == [(7, 12)]
    assert processor.decisions[0]["label"] == "DEVICE_IDENTIFIER"
    assert processor.decisions[0]["reason"] == "context_required"
    assert anonymization_counts(document, [], None)["fn_char"] == 13


def test_unreviewed_nemotron_labels_still_require_an_explicit_policy(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(
        json.dumps(
            [
                {
                    "uid": "unknown",
                    "text": "Value.",
                    "spans": [
                        {"start": 0, "end": 5, "label": "unreviewed_attribute"},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unreviewed label UNREVIEWED_ATTRIBUTE"):
        list(Nemotron().load(path))


def test_nemotron_locale_variants_keep_distinct_stable_document_ids(tmp_path):
    rows = [
        {"uid": "shared", "locale": "us", "text": "US document.", "spans": []},
        {"uid": "shared", "locale": "intl", "text": "International document.", "spans": []},
    ]
    path = tmp_path / "data.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    documents = list(Nemotron().load(path))
    assert [document.id for document in documents] == ["nemotron:shared:us", "nemotron:shared:intl"]
    assert all(document.languages == ["en"] for document in documents)
    path.write_text(json.dumps(list(reversed(rows))), encoding="utf-8")
    assert {document.text: document.id for document in Nemotron().load(path)} == {
        document.text: document.id for document in documents
    }
