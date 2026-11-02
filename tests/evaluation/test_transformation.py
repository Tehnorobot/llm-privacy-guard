import asyncio
import json

import httpx

from evaluation.alignment import gold_case
from evaluation.client import EvaluationClient
from evaluation.schemas import Entity, EvaluationDocument
from evaluation.storage import append_jsonl, read_jsonl
from evaluation.transformation import transform_cases


def seed():
    return gold_case(
        EvaluationDocument(
            id="test:one",
            dataset="test",
            text="Email a@example.com.",
            entities=[Entity(start=6, end=19, type="EMAIL")],
        )
    )


def test_transient_failure_is_retried_and_success_is_not_regenerated(tmp_path, monkeypatch):
    calls = []

    async def no_delay(seconds):
        pass

    monkeypatch.setattr("evaluation.transformation.asyncio.sleep", no_delay)

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"text": "Contact <EMAIL_1>."})

    async def scenario():
        client = EvaluationClient(10, transport=httpx.MockTransport(handle))
        cases, errors = await transform_cases(
            client, "http://transform.test/transform", [seed()], tmp_path
        )
        assert errors == []
        assert cases[0].request.text == "Contact <EMAIL_1>."
        await transform_cases(client, "http://transform.test/transform", [seed()], tmp_path)
        await client.close()

    asyncio.run(scenario())
    assert len(calls) == 2
    history = list(read_jsonl(tmp_path / "transformation.responses.jsonl"))
    assert [row["http_status"] for row in history] == [503, 200]


def test_resume_retries_existing_invalid_output_and_preserves_history(tmp_path):
    append_jsonl(
        tmp_path / "transformation.responses.jsonl",
        {
            "id": seed().id,
            "http_status": 200,
            "response_body": json.dumps({"text": "The marker was lost."}),
            "error": None,
        },
    )
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(200, json={"text": "Contact <EMAIL_1>."})

    async def scenario():
        client = EvaluationClient(10, transport=httpx.MockTransport(handle))
        _, errors = await transform_cases(
            client, "http://transform.test/transform", [seed()], tmp_path
        )
        assert errors == []
        await client.close()

    asyncio.run(scenario())
    assert len(calls) == 1
    assert len(list(read_jsonl(tmp_path / "transformation.responses.jsonl"))) == 2


def test_persistent_failure_is_bounded_and_retryable_on_next_prepare(tmp_path, monkeypatch):
    calls, delays = [], []

    async def no_delay(seconds):
        delays.append(seconds)

    monkeypatch.setattr("evaluation.transformation.asyncio.sleep", no_delay)

    def handle(request):
        calls.append(request)
        return httpx.Response(503)

    async def scenario():
        client = EvaluationClient(10, transport=httpx.MockTransport(handle))
        for _ in range(2):
            cases, errors = await transform_cases(
                client, "http://transform.test/transform", [seed()], tmp_path
            )
            assert cases == []
            assert errors == [{"id": seed().id, "reason": "http_error"}]
        await client.close()

    asyncio.run(scenario())
    assert len(calls) == 6
    assert delays == [1, 2, 1, 2]
