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
def hybrid_api(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HYBRID_NER_ROOT", str(tmp_path))
    for path, _, _ in RUBERT_CHECKPOINTS.values():
        checkpoint = tmp_path / path
        checkpoint.mkdir(parents=True)
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            (checkpoint / name).touch()
    loaded = []

    class StubDetector:
        def __init__(self, path, max_length, stride, device):
            loaded.append((path.relative_to(tmp_path).as_posix(), max_length, stride))

        def detect(self, text):
            result = []
            for value, label in (
                ("John Smith", "PERSON"),
                ("0082", "ORDER_ID"),
                ("PERSON", "PERSON"),
            ):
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


def test_hybrid_combines_disjoint_spans_and_reuses_the_selected_checkpoint(hybrid_api):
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
    path = "/v1/hybrid/hard_data/anonymize"
    with make_client(lambda _: completion(content)) as client:
        for _ in range(2):
            response = client.post(path, json={"text": TEXT + " ИНН 1234567890."})
            assert response.status_code == 200
            assert response.json()["text"] == (
                "<PERSON_2> saw <PERSON_3>. Order <ORDER_ID_1>. "
                "Phone 555-0101. <PERSON_1> ИНН <TAX_IDENTIFIER_1>."
            )
            assert B2_FALLBACK_HEADER not in response.headers
        assert client.post("/v1/hybrid/unknown/anonymize", json={"text": TEXT}).status_code == 404
    assert loaded == [RUBERT_CHECKPOINTS["hard_data"]]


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
    timeout = "0.01" if failure == "timeout" else "2"
    monkeypatch.setattr(config, "HYBRID_LLM_TIMEOUT_SECONDS", timeout)

    async def handle(request):
        if failure == "timeout":
            await asyncio.sleep(10)
        if failure == "bad_json":
            return completion("not-json")
        if failure == "context":
            return httpx.Response(400, json={"error": {"code": "context_length_exceeded"}})
        return httpx.Response(502, json={"error": {"message": "unavailable"}})

    with make_client(handle) as client:
        response = client.post("/v1/hybrid/redmadrobot/anonymize", json={"text": TEXT})
        assert response.status_code == 200
        assert response.headers[B2_FALLBACK_HEADER] == reason
        assert response.json()["text"] == (
            "<PERSON_2> saw Alice Brown. Order <ORDER_ID_1>. Phone 555-0101. <PERSON_1>"
        )
