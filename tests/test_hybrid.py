import asyncio
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from api.app import create_app
from models import config
from models.llms.litellm_model import LiteLLM
from models.rubert import RUBERT_CHECKPOINTS
from schemas.documents import B2_FALLBACK_HEADER, TextSpan
from services import hybrid_guard

TEXT = "John Smith saw Alice Brown. Order 0082. Phone 555-0101. <PERSON_1>"


@pytest.fixture
def hybrid_api(monkeypatch, ner_checkpoints):
    loaded = []
    detections = {
        "redmadrobot": [("John Smith", "PERSON")],
        "hard_data": [("0082", "ORDER_ID"), ("PERSON", "PERSON")],
        "russian_pii_66k": [("Omsk", "CITY"), ("Alice", "GIVENNAME")],
    }

    class StubDetector:
        def __init__(self, path, max_length, stride, device):
            relative = path.relative_to(ner_checkpoints)
            self.source = relative.parts[1]
            loaded.append((relative.as_posix(), max_length, stride))

        def detect(self, text):
            result = []
            for value, label in detections[self.source]:
                if value in text:
                    start = text.index(value)
                    result.append(TextSpan(start, start + len(value), label))
            return result

    monkeypatch.setattr(hybrid_guard, "RuBERTDetector", StubDetector)

    def make_client(handler):
        sdk = AsyncOpenAI(
            api_key="fixture-key",
            base_url="https://litellm.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        return TestClient(create_app(LiteLLM(model_name="test-model", client=sdk)))

    return make_client, loaded


def completion(content):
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
                    "message": {"role": "assistant", "content": content},
                }
            ],
        },
    )


def test_anonymize_uses_both_branches_and_reuses_the_three_checkpoints(hybrid_api):
    make_client, loaded = hybrid_api
    content = json.dumps(
        {
            "values": [
                {"original": "John", "type": "PERSON"},
                {"original": "Alice Brown", "type": "PERSON"},
                {"original": "555-0101", "type": "PHONE"},
            ]
        }
    )
    with make_client(lambda _: completion(content)) as client:
        assert client.app.state.hybrid_guard.llm_timeout is None
        assert set(client.get("/openapi.json").json()["paths"]) == {
            "/v1/anonymize",
            "/v1/deanonymize",
        }
        for _ in range(2):
            response = client.post("/v1/anonymize", json={"text": TEXT + " Omsk. ИНН 1234567890."})
            assert response.status_code == 200
            assert response.json()["text"] == (
                "<PERSON_2> saw <PERSON_3>. Order <ORDER_ID_1>. "
                "Phone <PHONE_1>. <PERSON_1> <CITY_1>. ИНН <TAX_IDENTIFIER_1>."
            )
            assert B2_FALLBACK_HEADER not in response.headers
    assert loaded == list(RUBERT_CHECKPOINTS.values())


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("bad_json", "invalid_response"),
        ("context", "context_length"),
        ("gateway", "upstream_error"),
        ("timeout", "timeout"),
    ],
)
def test_valid_ner_mask_is_returned_on_b2_failure(hybrid_api, monkeypatch, failure, reason):
    make_client, _ = hybrid_api
    if failure == "timeout":
        monkeypatch.setattr(config, "HYBRID_LLM_TIMEOUT_SECONDS", "0.01")

    async def handle(request):
        if failure == "timeout":
            await asyncio.sleep(10)
        if failure == "bad_json":
            return completion("not-json")
        if failure == "context":
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        return httpx.Response(502, json={"error": {"message": "unavailable"}})

    with make_client(handle) as client:
        response = client.post("/v1/anonymize", json={"text": TEXT})
        assert response.status_code == 200
        assert response.headers[B2_FALLBACK_HEADER] == reason
        assert response.json()["text"] == (
            "<PERSON_2> saw Alice Brown. Order <ORDER_ID_1>. Phone 555-0101. <PERSON_1>"
        )


def test_restoration_remains_available_without_ner_configuration(hybrid_api, monkeypatch):
    make_client, loaded = hybrid_api
    monkeypatch.setattr(config, "HYBRID_NER_ROOT", None)

    def unexpected_request(_):
        pytest.fail("The gateway must not be called for either request.")

    with make_client(unexpected_request) as client:
        response = client.post("/v1/anonymize", json={"text": TEXT})
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "NER_UNCONFIGURED"
        response = client.post(
            "/v1/deanonymize",
            json={
                "text": "Call <PHONE_1>. <UNKNOWN_8>",
                "metadata": {"mapping": {"<PHONE_1>": {"original": "555-0101", "type": "PHONE"}}},
            },
        )
        assert response.status_code == 200
        assert response.json() == {"text": "Call 555-0101. <UNKNOWN_8>"}
    assert loaded == []
