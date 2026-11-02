import asyncio
import io
import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from diagnostics import LOGGER, JSONFormatter, configure_logging, error_details
from evaluation.client import EvaluationClient
from models.llms.litellm_model import LiteLLM
from transformation_service.main import create_app


@pytest.fixture
def diagnostic_output(monkeypatch):
    output = io.StringIO()
    for component in ("transformation_service", "evaluation"):
        logger = LOGGER.getChild(component)
        handler = logging.StreamHandler(output)
        handler.setFormatter(JSONFormatter())
        monkeypatch.setattr(logger, "handlers", [handler])
        monkeypatch.setattr(logger, "level", logging.INFO)
        monkeypatch.setattr(logger, "propagate", False)
    return output


@pytest.mark.parametrize(
    "failure,status", [("timeout", 504), ("upstream", 502), ("placeholders", 502), ("json", 502)]
)
def test_transform_diagnostics_correlate_errors_without_private_payloads(
    failure,
    status,
    diagnostic_output,
):
    private_text = "private-document-content@example.com"
    secret = "private-gateway-key"

    def gateway(request):
        if failure == "timeout":
            raise httpx.ReadTimeout(private_text, request=request)
        if failure == "upstream":
            return httpx.Response(
                502,
                headers={"x-request-id": "upstream-123"},
                json={
                    "error": {"message": f"Failed: {private_text} {secret}", "code": "server_error"}
                },
            )
        content = json.dumps({"text": "Changed markers."})
        if failure == "json":
            content = private_text
        return httpx.Response(
            200,
            json={
                "id": "completion-test",
                "object": "chat.completion",
                "created": 1,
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

    sdk = AsyncOpenAI(
        base_url="http://gateway.test/v1",
        api_key=secret,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(gateway)),
    )
    model = LiteLLM(model_name="test-model", client=sdk)
    with TestClient(create_app(model)) as client:
        result = client.post(
            "/transform",
            json={"text": private_text + " <EMAIL_1>"},
            headers={"X-Request-ID": "evaluation-123"},
        )
    assert result.status_code == status
    assert result.headers["x-request-id"] == "evaluation-123"
    raw = diagnostic_output.getvalue()
    assert private_text not in raw
    assert secret not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert all(event["request_id"] == "evaluation-123" for event in events)
    assert events[-1]["http_status"] == status
    assert events[-1]["elapsed_seconds"] >= 0
    if failure == "upstream":
        upstream = next(event for event in events if event["event"] == "upstream_error")
        assert upstream["exception_chain"][0]["upstream_request_id"] == "upstream-123"
        assert upstream["exception_chain"][0]["upstream_status"] == 502
    if failure == "placeholders":
        assert any(
            event.get("reason") == "Transformation changed placeholders." for event in events
        )
    if failure == "json":
        assert "json_invalid" in raw


def test_evaluation_passes_request_id_and_logs_document_id(diagnostic_output):
    observed = []

    def target(request):
        observed.append(request.headers["x-request-id"])
        return httpx.Response(
            200,
            json={"text": "Private response."},
            headers={"X-Request-ID": request.headers["x-request-id"]},
        )

    async def scenario():
        client = EvaluationClient(10, transport=httpx.MockTransport(target))
        await client.post(
            "redmadrobot:000469", "http://target.test/transform", {"text": "Private input."}
        )
        await client.close()

    asyncio.run(scenario())
    event = json.loads(diagnostic_output.getvalue())
    assert event["document_id"] == "redmadrobot:000469"
    assert event["request_id"] == event["server_request_id"] == observed[0]
    assert "Private" not in diagnostic_output.getvalue()


def test_error_stack_omits_exception_message_and_source_text():
    try:
        raise ValueError("Private exception message.")
    except ValueError as error:
        details = error_details(error)
    raw = json.dumps(details)
    assert "Private exception message" not in raw
    assert details["exception_chain"][0]["type"] == "ValueError"
    assert details["exception_chain"][0]["frames"][0]["function"] == (
        "test_error_stack_omits_exception_message_and_source_text"
    )


def test_logs_are_persisted_as_rotating_jsonl_files(tmp_path):
    logger = LOGGER.getChild("logging-test")
    try:
        configure_logging("logging-test", tmp_path)
        from diagnostics import log_event

        log_event("logging-test", "test_event", request_id="request-1")
        record = json.loads((tmp_path / "logging-test.jsonl").read_text())
        assert record["event"] == "test_event"
        assert record["request_id"] == "request-1"
    finally:
        for handler in logger.handlers:
            handler.close()
        logger.handlers.clear()
