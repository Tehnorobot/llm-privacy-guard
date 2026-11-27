import asyncio
import json

import pytest

from schemas.documents import AnonymizedDocument, MappingEntry, Metadata, TextDocument
from services.detectors import DetectedSpan, find_rule_spans, resolve_spans
from services.ner import BertNERDetector, get_default_ner_detector, is_bert_ner_available
from services.privacy_guard import PrivacyGuard


def reconstruct(doc: AnonymizedDocument) -> str:
    text = doc.text
    for marker, entry in doc.metadata.mapping.items():
        text = text.replace(marker, entry.original)
    return text


class StubLLM:
    def __init__(self, response: AnonymizedDocument):
        self._payload = response.model_dump_json()

    async def generate(self, instructions: str, document: dict, *, json_output: bool = False):
        return self._payload


class StubNER:
    def __init__(self, spans: list[DetectedSpan]):
        self._spans = spans

    def find_spans(self, text: str) -> list[DetectedSpan]:
        return list(self._spans)


@pytest.mark.parametrize(
    ("text", "expected_type", "expected_value"),
    [
        ("Email rus . arzoev @ mail . ru today.", "EMAIL", "rus . arzoev @ mail . ru"),
        ("Contact ooo - absolutservice @ mail . ru.", "EMAIL", "ooo - absolutservice @ mail . ru"),
        ("Call 999-123-45-67 immediately.", "PHONE", "999-123-45-67"),
        ("Call (999) 123-45-67 immediately.", "PHONE", "(999) 123-45-67"),
        ("Call +7.999.123.45.67 immediately.", "PHONE", "+7.999.123.45.67"),
        ("International +44 20 7946 0958 line.", "PHONE", "+44 20 7946 0958"),
        ("Russian + 7 (999) 123 45 67 mobile.", "PHONE", "+ 7 (999) 123 45 67"),
        ("MIR card 2202 2006 1234 5678.", "CREDIT_CARD", "2202 2006 1234 5678"),
    ],
)
def test_rule_spans_catch_nonstandard_formats(text, expected_type, expected_value):
    spans = find_rule_spans(text)
    assert [(s.type, text[s.start : s.end]) for s in spans] == [(expected_type, expected_value)]


@pytest.mark.parametrize(
    "text",
    [
        "Years 2005 2010 2015 2016 and 2017 2018 2019 2020.",
        "Table row: 103 101 55 95 and 116 111 95 99.",
        "Balance delta + 30608000 and + 40866000.",
        "Open https://41.24.63.115:3000 version 1.2.3.4 and v1.2.3.4 and 1.2.3.4.5.",
    ],
)
def test_rule_spans_reject_years_versions_table_numbers_and_arithmetic(text):
    assert find_rule_spans(text) == []


@pytest.mark.skipif(
    not is_bert_ner_available(),
    reason="Local BERT NER weights or transformers/torch are not installed",
)
def test_bert_ner_detects_russian_names_and_skips_public_orgs():
    ner = get_default_ner_detector()
    assert isinstance(ner, BertNERDetector)
    text = (
        "Добрый день! Иван Петрович Сидоров и Марина Соколова "
        "работают в ПАО Сбербанк и ООО «Яндекс»."
    )
    spans = ner.find_spans(text)
    values = [text[s.start : s.end] for s in spans]
    assert any("Иван Петрович Сидоров" in v for v in values)
    assert any("Марина Соколова" in v for v in values)
    assert all("Сбербанк" not in v and "Яндекс" not in v for v in values)


@pytest.mark.skipif(
    not is_bert_ner_available(),
    reason="Local BERT NER weights or transformers/torch are not installed",
)
def test_bert_ner_distinguishes_surname_homonyms_in_context():
    ner = get_default_ner_detector()
    assert isinstance(ner, BertNERDetector)
    ordinary = "В лесу выл серый волк, наступила суровая зима и ударил сильный мороз."
    assert ner.find_spans(ordinary) == []

    person_context = "Договор подписал Андрей Мороз и его коллега Иван Волк."
    spans = ner.find_spans(person_context)
    values = [person_context[s.start : s.end] for s in spans]
    assert any("Андрей Мороз" in v for v in values)
    assert any("Иван Волк" in v for v in values)


def test_resolve_spans_enforces_priority_and_merges_overlaps():
    candidates = [
        DetectedSpan(start=0, end=10, type="PERSON", source="llm", marker="<PERSON_1>"),
        DetectedSpan(start=0, end=10, type="PERSON", source="ner"),
        DetectedSpan(start=5, end=12, type="PHONE", source="rule"),
        DetectedSpan(start=20, end=42, type="EMAIL", source="rule"),
        DetectedSpan(start=20, end=31, type="PERSON", source="ner"),
        DetectedSpan(start=50, end=60, type="PERSON", source="ner"),
        DetectedSpan(start=55, end=68, type="PERSON", source="ner"),
    ]
    resolved = resolve_spans(candidates)
    assert resolved == [
        DetectedSpan(start=0, end=10, type="PERSON", source="llm", marker="<PERSON_1>"),
        DetectedSpan(start=20, end=42, type="EMAIL", source="rule"),
        DetectedSpan(start=50, end=68, type="PERSON", source="ner"),
    ]


def test_privacy_guard_reconciles_llm_rules_and_ner_without_corrupting_text():
    source = "Контакт: Иван Петрович, почта ivan.petrov@example.com, тел. 999-123-45-67."
    llm_result = AnonymizedDocument(
        text="Контакт: <PERSON_1> Петрович, почта ivan.petrov@example.com, тел. 999-123-45-67.",
        metadata=Metadata(mapping={"<PERSON_1>": MappingEntry(original="Иван", type="PERSON")}),
    )
    stub_ner = StubNER(
        [
            DetectedSpan(start=9, end=22, type="PERSON", source="ner"),
            DetectedSpan(start=30, end=41, type="PERSON", source="ner"),
        ]
    )
    guard = PrivacyGuard(StubLLM(llm_result), ner_detector=stub_ner)
    merged = asyncio.run(guard.anonymize(TextDocument(text=source)))

    assert "<PERSON_1> Петрович" in merged.text
    assert "<EMAIL_1>" in merged.text
    assert "<PHONE_1>" in merged.text
    assert reconstruct(merged) == source


@pytest.mark.skipif(
    not is_bert_ner_available(),
    reason="Local BERT NER weights or transformers/torch are not installed",
)
def test_privacy_guard_hybrid_hides_missed_person_phone_and_email():
    source = (
        "Подписал Андрей Мороз, почта rus . arzoev @ mail . ru, тел. + 79623210702. "
        "На улице сильный мороз."
    )
    llm_result = AnonymizedDocument(text=source, metadata=Metadata(mapping={}))
    guard = PrivacyGuard(StubLLM(llm_result))

    merged = asyncio.run(guard.anonymize(TextDocument(text=source)))
    assert "<PERSON_1>" in merged.text
    assert "<EMAIL_1>" in merged.text
    assert "<PHONE_1>" in merged.text
    assert "На улице сильный мороз." in merged.text
    assert reconstruct(merged) == source
    assert json.loads(merged.model_dump_json())["text"] == merged.text
