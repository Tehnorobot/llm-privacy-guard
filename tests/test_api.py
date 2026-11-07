import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from api.app import create_app
from models.llms.litellm_model import LiteLLM


def metadata(original="John Smith"):
    return {
        "mapping": {"<PERSON_1>": {"original": original, "type": "PERSON"}},
    }


@pytest.fixture
def api():
    @contextmanager
    def open_api(results):
        calls = []
        responses = iter(results)

        def handle(request):
            calls.append(request)
            result = next(responses)
            if isinstance(result, Exception):
                raise result
            if isinstance(result, httpx.Response):
                return result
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


def test_round_trip_uses_two_llm_calls_and_preserves_document(api):
    original = " \nJohn Smith: contact me.\n\t"
    anonymized = {"text": " \n<PERSON_1>: contact me.\n\t", "metadata": metadata()}
    restored = {"text": original}
    with api([json.dumps(anonymized), json.dumps(restored)]) as (client, calls):
        result = client.post("/v1/anonymize", json={"text": original})
        assert result.status_code == 200
        assert result.json() == anonymized
        result = client.post("/v1/deanonymize", json=result.json())
        assert result.status_code == 200
        assert result.json() == restored

    assert len(calls) == 2
    for request in calls:
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["response_format"] == {"type": "json_object"}
        assert "max_tokens" not in body
        assert "max_completion_tokens" not in body
        assert [message["role"] for message in body["messages"]] == ["system", "user"]
        assert body["messages"][0]["content"].isascii()
    assert json.loads(json.loads(calls[0].content)["messages"][1]["content"]) == {"text": original}


def test_contextual_restoration_and_unknown_markers(api):
    document = {
        "text": 'This is <PERSON_1> account. Keep <UNKNOWN_9> and <PII id="7" />.',
        "metadata": metadata(),
    }
    restored = {"text": 'This is John Smith\'s account. Keep <UNKNOWN_9> and <PII id="7" />.'}
    with api([json.dumps(restored)]) as (client, calls):
        response = client.post("/v1/deanonymize", json=document)
        assert response.status_code == 200
        assert response.json() == restored
        assert len(calls) == 1
        assert json.loads(json.loads(calls[0].content)["messages"][1]["content"]) == document


@pytest.mark.parametrize("text", ["", " \n\t", "Plain text </think> and <UNKNOWN_2>. 🦉"])
def test_no_entities_preserves_content(api, text):
    anonymized = {"text": text, "metadata": {"mapping": {}}}
    with api([json.dumps(anonymized), json.dumps({"text": text})]) as (client, calls):
        response = client.post("/v1/anonymize", json={"text": text})
        assert response.status_code == 200
        assert response.json() == anonymized
        restored = client.post("/v1/deanonymize", json=anonymized)
        assert restored.status_code == 200
        assert restored.json() == {"text": text}
        assert len(calls) == 2


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/v1/anonymize", [{"text": "document"}]),
        ("/v1/anonymize", {"texts": ["document"]}),
        ("/v1/anonymize", {"text": 42}),
        ("/v1/anonymize", {"text": None}),
        ("/v1/anonymize", {}),
        ("/v1/deanonymize", {"text": "<PERSON_1>"}),
        ("/v1/deanonymize", {"text": "x", "metadata": {}}),
        ("/v1/deanonymize", {"text": "x", "metadata": {"mapping": []}}),
        (
            "/v1/deanonymize",
            {"text": "x", "metadata": {"mapping": {"": {}}}},
        ),
    ],
)
def test_invalid_requests_do_not_call_model(api, path, payload):
    with api([]) as (client, calls):
        response = client.post(path, json=payload)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INVALID_REQUEST"
        assert calls == []


@pytest.mark.parametrize(
    "output",
    [
        "not JSON: secret-provider-output",
        '```json\n{"text": "secret-provider-output"}\n```',
        json.dumps({"text": "<PERSON_1>"}),
        json.dumps({"text": 5, "metadata": metadata()}),
        json.dumps({"text": "<PERSON_1>", "metadata": metadata("Invented Name")}),
        json.dumps({"text": "John Smith", "metadata": metadata()}),
        json.dumps({"text": "<PERSON_1>", "metadata": {"mapping": {}}}),
    ],
)
def test_invalid_anonymization_results_are_not_returned(api, output):
    with api([output]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "John Smith"})
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_LLM_RESPONSE"
        assert "secret-provider-output" not in response.text
        assert "Invented Name" not in response.text


def test_existing_marker_cannot_be_reused_for_anonymization(api):
    output = {"text": "<PERSON_1> and <PERSON_1>", "metadata": metadata()}
    with api([json.dumps(output)]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "<PERSON_1> and John Smith"})
        assert response.status_code == 502


@pytest.mark.parametrize("result", ["Contact John. ", "Contact John. <UNKNOWN_8>"])
def test_llm_cannot_drop_or_change_unknown_markers(api, result):
    with api([json.dumps({"text": result})]) as (client, _):
        response = client.post(
            "/v1/deanonymize",
            json={"text": "Contact <PERSON_1>. <UNKNOWN_9>", "metadata": metadata()},
        )
        assert response.status_code == 502


@pytest.mark.parametrize("status", [400, 401, 429, 500])
def test_upstream_failures_do_not_expose_provider_response(api, status):
    failure = httpx.Response(status, json={"error": {"message": "secret-provider-output"}})
    with api([failure]) as (client, calls):
        response = client.post("/v1/anonymize", json={"text": "document"})
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "LLM_REQUEST_FAILED"
        assert "secret-provider-output" not in response.text
        assert len(calls) == 1


@pytest.mark.parametrize(
    ("failure", "status", "code"),
    [
        (httpx.ConnectError("private endpoint"), 503, "LLM_UNAVAILABLE"),
        (httpx.ReadTimeout("private endpoint"), 504, "LLM_TIMEOUT"),
    ],
)
def test_connection_errors(api, failure, status, code):
    with api([failure]) as (client, calls):
        response = client.post("/v1/anonymize", json={"text": "document"})
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert "private endpoint" not in response.text
        assert len(calls) == 1


@pytest.mark.parametrize(
    "choice",
    [
        {"finish_reason": "length", "message": {"role": "assistant", "content": "{}"}},
        {
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": None, "reasoning_content": "{}"},
        },
    ],
)
def test_truncated_or_reasoning_only_response_is_rejected(api, choice):
    reply = httpx.Response(200, json={"choices": [{"index": 0, **choice}]})
    with api([reply]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "document"})
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_LLM_RESPONSE"


def test_large_document_is_sent_whole_once(api):
    text = "Plain text.\n" * 10_000
    output = {"text": text, "metadata": {"mapping": {}}}
    with api([json.dumps(output)]) as (client, calls):
        response = client.post("/v1/anonymize", json={"text": text})
        assert response.status_code == 200
        assert response.json() == output
        assert len(calls) == 1
        assert json.loads(json.loads(calls[0].content)["messages"][1]["content"])["text"] == text


@pytest.mark.parametrize(
    "envelope",
    [
        "unexpected plain response",
        {"choices": "unexpected string"},
        {"choices": [{"finish_reason": "stop", "message": None}]},
    ],
)
def test_malformed_success_response_from_gateway(api, envelope):
    with api([httpx.Response(200, json=envelope)]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "document"})
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_LLM_RESPONSE"


def unchanged_by_llm(text):
    return json.dumps({"text": text, "metadata": {"mapping": {}}})


def restore(body):
    text = body["text"]
    for marker, entry in body["metadata"]["mapping"].items():
        text = text.replace(marker, entry["original"])
    return text


def test_rules_hide_values_the_llm_left_visible(api):
    source = "Write to ivan@example.com or call +7 (999) 123-45-67."
    with api([unchanged_by_llm(source)]) as (client, calls):
        result = client.post("/v1/anonymize", json={"text": source})
    assert result.status_code == 200
    body = result.json()
    assert body["text"] == "Write to <EMAIL_1> or call <PHONE_1>."
    assert body["metadata"]["mapping"]["<EMAIL_1>"] == {
        "original": "ivan@example.com",
        "type": "EMAIL",
    }
    assert restore(body) == source
    assert len(calls) == 1


def test_rules_do_not_touch_what_the_llm_already_hid(api):
    source = "Mail ivan@example.com now."
    anonymized = {
        "text": "Mail <EMAIL_1> now.",
        "metadata": {"mapping": {"<EMAIL_1>": {"original": "ivan@example.com", "type": "EMAIL"}}},
    }
    with api([json.dumps(anonymized)]) as (client, _):
        result = client.post("/v1/anonymize", json={"text": source})
    assert result.json() == anonymized


def test_rules_use_one_marker_for_a_repeated_value(api):
    source = "Call 8 912 345 67 89 or again 8 912 345 67 89."
    with api([unchanged_by_llm(source)]) as (client, _):
        result = client.post("/v1/anonymize", json={"text": source})
    body = result.json()
    assert body["text"] == "Call <PHONE_1> or again <PHONE_1>."
    assert list(body["metadata"]["mapping"]) == ["<PHONE_1>"]


def test_rules_never_reuse_a_marker_from_the_source(api):
    source = "<PHONE_1> is a template, call +7 (999) 123-45-67."
    with api([unchanged_by_llm(source)]) as (client, _):
        result = client.post("/v1/anonymize", json={"text": source})
    body = result.json()
    assert body["text"] == "<PHONE_1> is a template, call <PHONE_2>."
    assert list(body["metadata"]["mapping"]) == ["<PHONE_2>"]


@pytest.mark.parametrize(
    ("source", "marker"),
    [
        ("Mail avto @ mail . ru please", "<EMAIL_1>"),
        ("Card 5100 - 1111 - 2222 - 3333 is lost", "<CREDIT_CARD_1>"),
        ("Server 199.238.24.239.", "<IP_ADDRESS_1>"),
        ("Phone + 79623210702 now", "<PHONE_1>"),
    ],
)
def test_rules_handle_tokenized_and_punctuated_values(api, source, marker):
    with api([unchanged_by_llm(source)]) as (client, _):
        result = client.post("/v1/anonymize", json={"text": source})
    body = result.json()
    assert marker in body["text"]
    assert restore(body) == source


@pytest.mark.parametrize(
    "source",
    [
        "Open https://41.24.63.115:3000 and wait.",
        "Order 1234567890 on 2026-10-30, version 1.2.3.4.5.",
    ],
)
def test_rules_leave_urls_dates_and_plain_numbers_alone(api, source):
    with api([unchanged_by_llm(source)]) as (client, _):
        result = client.post("/v1/anonymize", json={"text": source})
    assert result.json() == {"text": source, "metadata": {"mapping": {}}}
