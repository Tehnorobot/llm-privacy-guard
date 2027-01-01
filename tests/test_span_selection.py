import pytest

from schemas.documents import TextSpan
from services.requisite_rules import find_requisite_spans
from services.span_selection import merge_spans, select_ner_spans


def spans(text, *values):
    result = []
    for value, tag in values:
        start = text.index(value)
        result.append(TextSpan(start, start + len(value), tag))
    return result


@pytest.mark.parametrize(
    ("text", "ner", "b2", "expected"),
    [
        (
            "Email: qa@example.test for contact",
            [("qa@example.test for contact", "ADDRESS")],
            [("qa@example.test", "EMAIL")],
            [("qa@example.test", "EMAIL")],
        ),
        (
            "Passport: 123456",
            [("123456", "IDCARDNUM")],
            [("123456", "PERSONAL_ID")],
            [("123456", "IDCARDNUM")],
        ),
        (
            "Bank account 123456",
            [("123456", "PERSONAL_ID")],
            [("123456", "BANK_ACCOUNT")],
            [("123456", "BANK_ACCOUNT")],
        ),
        (
            "Address: Main 10 / Unit 12",
            [("Main 10", "ADDRESS"), ("Unit 12", "ADDRESS")],
            [("ain 10 / Unit", "ADDRESS")],
            [("Main 10", "ADDRESS"), ("Unit 12", "ADDRESS")],
        ),
        (
            "Name: John Fitz Smith",
            [("John Fitz Smith", "PERSON")],
            [("John", "PERSON"), ("Fitz", "PERSON"), ("Smith", "PERSON")],
            [("John Fitz Smith", "PERSON")],
        ),
        (
            "Name: John Smith",
            [("Smith", "PERSON")],
            [("John Smith", "PERSON")],
            [("John Smith", "PERSON")],
        ),
    ],
)
def test_fusion_resolves_tags_and_competing_sets(text, ner, b2, expected):
    requisites = set(find_requisite_spans(text))
    result = merge_spans(text, spans(text, *ner), spans(text, *b2), requisites)
    assert result == spans(text, *expected)
    assert merge_spans(text, spans(text, *b2), spans(text, *ner), requisites) == result


def test_ner_adds_66k_hits_only_when_they_fit_the_two_pass_rules():
    text = "Phone 555-0101. John. Omsk. Main Avenue, Bath. demo42"
    predictions = {
        "redmadrobot": spans(text, ("Main Avenue, Bath", "ADDRESS")),
        "hard_data": [],
        "russian_pii_66k": spans(
            text,
            ("555-0101", "TELEPHONENUM"),
            ("John", "GIVENNAME"),
            ("Omsk", "CITY"),
            ("Bath", "CITY"),
            ("demo42", "USERNAME"),
        ),
    }
    assert select_ner_spans(text, predictions, set()) == spans(
        text,
        ("555-0101", "PHONE"),
        ("Omsk", "CITY"),
        ("Main Avenue, Bath", "ADDRESS"),
        ("demo42", "USERNAME"),
    )
