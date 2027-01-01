import json
from contextlib import contextmanager

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from api.app import create_app
from models.llms.litellm_model import LiteLLM
from schemas.documents import B2_FALLBACK_HEADER
from services import hybrid_guard


def metadata(original="John Smith"):
    return {
        "mapping": {"<PERSON_1>": {"original": original, "type": "PERSON"}},
    }


@pytest.fixture
def api(monkeypatch, ner_checkpoints):
    class EmptyDetector:
        def __init__(self, path, max_length, stride, device):
            pass

        def detect(self, text):
            return []

    monkeypatch.setattr(hybrid_guard, "RuBERTDetector", EmptyDetector)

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


def detected(*values):
    return {"values": [{"original": original, "type": kind} for original, kind in values]}


def test_round_trip_uses_two_llm_calls_and_preserves_document(api):
    original = " \nJohn Smith: contact me.\n\t"
    anonymized = {"text": " \n<PERSON_1>: contact me.\n\t", "metadata": metadata()}
    restored = {"text": original}
    with api([json.dumps(detected(("John Smith", "PERSON"))), json.dumps(restored)]) as (
        client,
        calls,
    ):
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
    with api([json.dumps(detected())]) as (client, calls):
        response = client.post("/v1/anonymize", json={"text": text})
        assert response.status_code == 200
        assert response.json() == anonymized
        restored = client.post("/v1/deanonymize", json=anonymized)
        assert restored.status_code == 200
        assert restored.json() == {"text": text}
        assert len(calls) == 1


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
        '```json\n{"values": []}\n```',
        json.dumps({"text": "<PERSON_1>"}),
        json.dumps({"values": [{"original": 5, "type": "PERSON"}]}),
        json.dumps(detected(("Invented Name", "PERSON"))),
        json.dumps({"values": [{"original": "John Smith", "type": "UNKNOWN"}]}),
        json.dumps(detected(("John Smith", "PERSON"), ("John Smith", "EMAIL"))),
    ],
)
def test_invalid_anonymization_results_are_not_returned(api, output):
    with api([output]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "John Smith"})
        assert response.status_code == 200
        assert response.headers[B2_FALLBACK_HEADER] == "invalid_response"
        assert response.json() == {"text": "John Smith", "metadata": {"mapping": {}}}


def test_existing_marker_is_skipped_and_new_marker_number_is_used(api):
    with api([json.dumps(detected(("John Smith", "PERSON")))]) as (client, _):
        response = client.post("/v1/anonymize", json={"text": "<PERSON_1> and John Smith"})
        assert response.status_code == 200
        assert response.json() == {
            "text": "<PERSON_1> and <PERSON_2>",
            "metadata": {"mapping": {"<PERSON_2>": {"original": "John Smith", "type": "PERSON"}}},
        }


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
        response = client.post(
            "/v1/deanonymize", json={"text": "<PERSON_1>", "metadata": metadata()}
        )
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
        response = client.post(
            "/v1/deanonymize", json={"text": "<PERSON_1>", "metadata": metadata()}
        )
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
        assert response.status_code == 200
        assert response.headers[B2_FALLBACK_HEADER] == "invalid_response"


def test_large_document_is_sent_whole_once(api):
    text = "Plain text.\n" * 10_000
    output = {"text": text, "metadata": {"mapping": {}}}
    with api([json.dumps(detected())]) as (client, calls):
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
        response = client.post(
            "/v1/deanonymize", json={"text": "<PERSON_1>", "metadata": metadata()}
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "INVALID_LLM_RESPONSE"
