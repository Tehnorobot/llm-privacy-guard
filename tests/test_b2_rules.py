import asyncio
import json

from schemas.documents import TextDocument
from services.privacy_guard import PrivacyGuard
from services.requisite_rules import find_requisite_spans


class StubLLM:
    def __init__(self, responses: list[str]):
        self._responses = iter(responses)
        self.calls = 0

    async def generate(
        self, instructions: str, document: dict, *, json_output: bool = False
    ) -> str:
        self.calls += 1
        return next(self._responses)


def test_requisite_rules_cover_inn_kpp_bik_ogrn_and_keep_labels():
    text = (
        "Реквизиты:\n"
        "ИНН: 7707083893\n"
        "КПП № 773601001\n"
        "БИК\n044525225\n"
        "ОГРН 1027700132195\n"
        "ОГРНИП: 315774600123456\n"
        "ИНН/КПП 5001007322/500101001\n"
        "инн: 771234567890"
    )
    spans = find_requisite_spans(text)
    extracted = [(text[s.start : s.end], s.entity_type) for s in spans]
    assert extracted == [
        ("7707083893", "TAX_IDENTIFIER"),
        ("773601001", "TAX_IDENTIFIER"),
        ("044525225", "BANK_ROUTING_NUMBER"),
        ("1027700132195", "ORG_REGISTRATION_ID"),
        ("315774600123456", "ORG_REGISTRATION_ID"),
        ("5001007322", "TAX_IDENTIFIER"),
        ("500101001", "TAX_IDENTIFIER"),
        ("771234567890", "TAX_IDENTIFIER"),
    ]


def test_requisite_rules_ignore_wrong_lengths_and_unlabeled_numbers():
    text = "Счет 40702810938000012345, ИНН 123456789, БИК 1234567890, просто число 7707083893."
    assert find_requisite_spans(text) == []


def test_b2_plus_requisite_rules_and_deterministic_restoration():
    text = "ИНН 7707083893, КПП 773601001, БИК 044525225, ОГРН 1027700132195."
    llm = StubLLM([json.dumps({"values": []})])
    guard = PrivacyGuard(llm)

    anonymized = asyncio.run(guard.anonymize(TextDocument(text=text)))
    assert anonymized.text == (
        "ИНН <TAX_IDENTIFIER_1>, КПП <TAX_IDENTIFIER_2>, "
        "БИК <BANK_ROUTING_NUMBER_1>, ОГРН <ORG_REGISTRATION_ID_1>."
    )
    assert llm.calls == 1

    # Restoration of exact requisite types must be deterministic (0 extra LLM calls).
    restored = asyncio.run(guard.deanonymize(anonymized))
    assert restored.text == text
    assert llm.calls == 1


def test_requisite_rules_do_not_override_llm_detected_span():
    text = "ИНН 7707083893 и БИК 044525225."
    llm = StubLLM([json.dumps({"values": [{"original": "7707083893", "type": "PERSONAL_ID"}]})])
    guard = PrivacyGuard(llm)

    anonymized = asyncio.run(guard.anonymize(TextDocument(text=text)))
    assert anonymized.text == "ИНН <PERSONAL_ID_1> и БИК <BANK_ROUTING_NUMBER_1>."
    assert anonymized.metadata.mapping["<PERSONAL_ID_1>"].original == "7707083893"
    assert anonymized.metadata.mapping["<BANK_ROUTING_NUMBER_1>"].original == "044525225"
