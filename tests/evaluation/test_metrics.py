import pytest

from evaluation.alignment import actual_replacements, gold_case, restored_spans
from evaluation.metrics import aggregate_anonymization, anonymization_counts
from evaluation.schemas import Entity, EvaluationDocument, RestorationCase
from schemas.documents import AnonymizedDocument


def document(text, entities):
    return EvaluationDocument(
        id="test:1",
        dataset="test",
        text=text,
        entities=[Entity(start=a, end=b, type=kind) for a, b, kind in entities],
    )


def test_partial_phone_has_character_recall_but_no_complete_mention():
    source = document("Phone 1234567890.", [(6, 16, "PHONE")])
    result = AnonymizedDocument.model_validate(
        {
            "text": "Phone <PHONE_1>0.",
            "metadata": {"mapping": {"<PHONE_1>": {"original": "123456789", "type": "PHONE"}}},
        }
    )
    spans = actual_replacements(source.text, result)
    counts = anonymization_counts(source, spans, None)
    report = aggregate_anonymization([counts])
    assert (report["tp_char"], report["fp_char"], report["fn_char"]) == (9, 0, 1)
    assert report["precision_char"] == 1
    assert report["recall_char"] == 0.9
    assert report["f1_char"] == pytest.approx(18 / 19)
    assert report["complete_mention_recall"] == 0


def test_ann_inside_annual_is_a_false_positive():
    source = document("Ann wrote Annual.", [(0, 3, "PERSON")])
    result = AnonymizedDocument.model_validate(
        {
            "text": "<PERSON_1> wrote <PERSON_1>ual.",
            "metadata": {"mapping": {"<PERSON_1>": {"original": "Ann", "type": "PERSON"}}},
        }
    )
    report = aggregate_anonymization(
        [anonymization_counts(source, actual_replacements(source.text, result), None)]
    )
    assert report["tp_char"] == report["fp_char"] == 3
    assert report["precision_char"] == 0.5
    assert report["complete_mention_recall"] == 1


def test_only_actual_occurrence_is_counted_and_expansion_is_not_recursive():
    source = document("Ann and Ann.", [(0, 3, "PERSON"), (8, 11, "PERSON")])
    result = AnonymizedDocument.model_validate(
        {
            "text": "<PERSON_1> and Ann.",
            "metadata": {"mapping": {"<PERSON_1>": {"original": "Ann", "type": "PERSON"}}},
        }
    )
    assert actual_replacements(source.text, result) == [
        {"start": 0, "end": 3, "marker": "<PERSON_1>"}
    ]
    nested = AnonymizedDocument.model_validate(
        {
            "text": "<TOKEN_1>",
            "metadata": {"mapping": {"<TOKEN_1>": {"original": "<UNKNOWN_9>", "type": "TOKEN"}}},
        }
    )
    assert actual_replacements("<UNKNOWN_9>", nested)[0]["end"] == 11


def test_service_errors_remain_false_negatives_and_empty_denominators_are_null():
    source = document("Ann", [(0, 3, "PERSON")])
    failed = anonymization_counts(source, [], "timeout")
    report = aggregate_anonymization([failed])
    assert report["fn_char"] == 3
    assert report["recall_char"] == report["f1_char"] == 0
    assert report["precision_char"] is None
    assert report["processing_error_rate"] == 1
    assert aggregate_anonymization([])["f1_char"] is None


@pytest.mark.parametrize(
    "text,mapping",
    [
        ("changed", {}),
        ("<PERSON_1>", {"<PERSON_1>": {"original": "Wrong", "type": "PERSON"}}),
        ("<PERSON_1>", {}),
    ],
)
def test_irreversible_results_are_rejected(text, mapping):
    with pytest.raises(ValueError, match="invalid_transform"):
        actual_replacements(
            "Ann",
            AnonymizedDocument.model_validate({"text": text, "metadata": {"mapping": mapping}}),
        )


def test_changed_context_coordinates_and_adjacent_marker_ambiguity():
    source = document("Email john@example.com.", [(6, 22, "EMAIL")])
    case = gold_case(source)
    case.request.text = "Contact <EMAIL_1>."
    locations = restored_spans(case, "Contact john@example.com.")
    assert locations[0]["span"] == {"start": 8, "end": 24}
    case = RestorationCase.model_validate(
        {
            "id": "test:1",
            "request": {
                "text": "<PERSON_1><PERSON_2>",
                "metadata": {
                    "mapping": {
                        "<PERSON_1>": {"original": "Ann", "type": "PERSON"},
                        "<PERSON_2>": {"original": "Smith", "type": "PERSON"},
                    }
                },
            },
        }
    )
    assert all(row["location_status"] == "unresolved" for row in restored_spans(case, "AnnSmith"))


def test_gold_markers_do_not_collide_with_literal_markers():
    source = document("Ann <PERSON_1>", [(0, 3, "PERSON")])
    assert gold_case(source).request.text == "<PERSON_2> <PERSON_1>"


def test_offsets_are_unicode_characters_and_whitespace_is_not_scored():
    source = document("🧪 Name Alice Smith.\n", [(7, 18, "PERSON")])
    case = gold_case(source)
    spans = actual_replacements(source.text, case.request)
    assert spans[0]["start"] == 7
    counts = anonymization_counts(source, spans, None)
    assert counts["tp_char"] == 10
    assert counts["complete_mentions"] == 1


def test_nested_targets_are_masked_by_the_outer_span_without_losing_gold_mentions():
    source = document("Contact alice@example.com.", [(8, 13, "PERSON"), (8, 25, "EMAIL")])
    case = gold_case(source)
    assert case.request.text == "Contact <EMAIL_1>."
    assert case.request.metadata.mapping["<EMAIL_1>"].original == "alice@example.com"
    assert len(source.entities) == 2
    counts = anonymization_counts(source, actual_replacements(source.text, case.request), None)
    assert counts["tp_char"] == 17
    assert counts["complete_mentions"] == 2
