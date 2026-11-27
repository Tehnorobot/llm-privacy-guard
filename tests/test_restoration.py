import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from api.app import create_app
from models.llms.litellm_model import LiteLLM


@pytest.fixture
def api():
    @contextmanager
    def open_api(results):
        calls = []
        responses = iter(results)

        def handle(request):
            calls.append(request)
            result = next(responses)
            return httpx.Response(
                200,
                json={
                    "id": "test-completion",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test-model",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": result},
                        }
                    ],
                },
            )

        sdk = AsyncOpenAI(
            api_key="test-key",
            base_url="https://litellm.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        )
        with TestClient(create_app(LiteLLM(model_name="test-model", client=sdk))) as client:
            yield client, calls

    return open_api


@pytest.mark.parametrize(
    ("text", "mapping"),
    [
        ("", {}),
        ("   \n\t  ", {}),
        ("Plain text without sensitive data.", {}),
        ("Keep <UNKNOWN_7> untouched.", {}),
        (
            "No known markers here, only <UNKNOWN_9>.",
            {"<PERSON_1>": {"original": "Ivan Petrov", "type": "PERSON"}},
        ),
    ],
)
def test_empty_and_markerless_documents_restore_without_llm(api, text, mapping):
    with api([]) as (client, calls):
        response = client.post(
            "/v1/deanonymize",
            json={"text": text, "metadata": {"mapping": mapping}},
        )
    assert response.status_code == 200
    assert response.json() == {"text": text}
    assert calls == []


def test_exact_identifiers_restore_deterministically_with_repeats_and_unused_entries(api):
    payload = {
        "text": "Call <PHONE_1> or <PHONE_1>, mail <EMAIL_1>, keep <UNKNOWN_3>.",
        "metadata": {
            "mapping": {
                "<PHONE_1>": {"original": "+7 (999) 123-45-67", "type": "PHONE"},
                "<EMAIL_1>": {"original": "ivan@example.com", "type": "EMAIL"},
                "<PERSON_9>": {"original": "Unused Person", "type": "PERSON"},
            }
        },
    }
    with api([]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == {
        "text": (
            "Call +7 (999) 123-45-67 or +7 (999) 123-45-67, "
            "mail ivan@example.com, keep <UNKNOWN_3>."
        )
    }
    assert calls == []


@pytest.mark.parametrize(
    "altered_text",
    [
        "Call <phone_1> and keep <PERSON_99>.",
        "Call < PHONE_1 > and keep <PERSON_99>.",
        "Call <phone-1> and keep <PERSON_99>.",
    ],
)
def test_altered_known_markers_are_normalized_while_unknowns_stay_verbatim(api, altered_text):
    payload = {
        "text": altered_text,
        "metadata": {
            "mapping": {
                "<PHONE_1>": {"original": "+7 999 000-11-22", "type": "PHONE"},
            }
        },
    }
    with api([]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == {"text": "Call +7 999 000-11-22 and keep <PERSON_99>."}
    assert calls == []


def test_altered_variant_is_preserved_when_exact_key_also_exists_in_text(api):
    payload = {
        "text": "Template <phone_1> in docs, call <PHONE_1>.",
        "metadata": {
            "mapping": {
                "<PHONE_1>": {"original": "+7 999 000-11-22", "type": "PHONE"},
            }
        },
    }
    with api([]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == {"text": "Template <phone_1> in docs, call +7 999 000-11-22."}
    assert calls == []


def test_altered_person_variant_alongside_exact_key_is_not_rejected(api):
    payload = {
        "text": "Шаблон <person_1> и клиент <PERSON_1>.",
        "metadata": {
            "mapping": {
                "<PERSON_1>": {"original": "Иван Петров", "type": "PERSON"},
            }
        },
    }
    restored = {"text": "Шаблон <person_1> и клиент Ивана Петрова."}
    with api([json.dumps(restored)]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == restored
    assert len(calls) == 1


def test_custom_category_uses_llm_for_contextual_restoration(api):
    payload = {
        "text": "Договор с <ORGANIZATION_1>.",
        "metadata": {
            "mapping": {
                "<ORGANIZATION_1>": {"original": "Северный завод", "type": "ORGANIZATION"},
            }
        },
    }
    restored = {"text": "Договор с Северным заводом."}
    with api([json.dumps(restored)]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == restored
    assert len(calls) == 1


def test_altered_person_marker_is_normalized_before_llm_restoration(api):
    payload = {
        "text": "Письмо для < person_1 > от <UNKNOWN_4>.",
        "metadata": {
            "mapping": {
                "<PERSON_1>": {"original": "Иван Петров", "type": "PERSON"},
            }
        },
    }
    restored = {"text": "Письмо для Ивана Петрова от <UNKNOWN_4>."}
    with api([json.dumps(restored)]) as (client, calls):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 200
    assert response.json() == restored
    assert len(calls) == 1
    sent = json.loads(json.loads(calls[0].content)["messages"][1]["content"])
    assert sent["text"] == "Письмо для <PERSON_1> от <UNKNOWN_4>."


@pytest.mark.parametrize(
    ("llm_text", "expected_fragment"),
    [
        (
            "Для <PERSON_1>, тел. +7-999-111-22-33 и +7-999-111-22-33. <UNKNOWN_5>",
            "known markers remained unresolved",
        ),
        (
            "Для <person_1>, тел. +7-999-111-22-33 и +7-999-111-22-33. <UNKNOWN_5>",
            "known markers remained unresolved",
        ),
        (
            "Для Ивана, тел. +7-999-111-22-33 и +7-999-111-22-33.",
            "unknown markers",
        ),
        (
            "Для Ивана, тел. +7-999-111-22-34 и +7-999-111-22-33. <UNKNOWN_5>",
            "exact identifiers were altered",
        ),
        (
            "Для Ивана, тел. +7-999-111-22-33. <UNKNOWN_5>",
            "exact identifiers were altered",
        ),
    ],
)
def test_restoration_rejects_bad_llm_outputs_with_clear_safe_reason(
    api, llm_text, expected_fragment
):
    payload = {
        "text": "Для <PERSON_1>, тел. <PHONE_1> и <PHONE_1>. <UNKNOWN_5>",
        "metadata": {
            "mapping": {
                "<PERSON_1>": {"original": "Иван", "type": "PERSON"},
                "<PHONE_1>": {"original": "+7-999-111-22-33", "type": "PHONE"},
            }
        },
    }
    with api([json.dumps({"text": llm_text})]) as (client, _):
        response = client.post("/v1/deanonymize", json=payload)
    assert response.status_code == 502
    body = response.json()
    assert body["error"]["code"] == "INVALID_LLM_RESPONSE"
    assert expected_fragment in body["error"]["message"]
    assert "Иван" not in body["error"]["message"]
    assert "+7-999-111-22-33" not in body["error"]["message"]


@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"<PERSON_1>": {"original": "", "type": "PERSON"}},
        {"<person_1>": {"original": "Ivan", "type": "PERSON"}},
        {"PERSON_1": {"original": "Ivan", "type": "PERSON"}},
        {"<PERSON_1>": {"original": "Ivan", "type": "person"}},
        {"<PERSON_1>": {"original": "Ivan", "type": "PERSON", "extra": 1}},
        {"<PERSON_1>": "Ivan"},
    ],
)
def test_invalid_mappings_are_rejected_before_llm(api, bad_mapping):
    with api([]) as (client, calls):
        response = client.post(
            "/v1/deanonymize",
            json={"text": "<PERSON_1>", "metadata": {"mapping": bad_mapping}},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"
    assert calls == []
