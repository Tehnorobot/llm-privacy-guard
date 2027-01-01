import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

from evaluation.client import EvaluationClient, parse_response
from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from schemas.documents import TextDocument


def test_default_clients_have_no_local_timeout():
    async def scenario():
        model = LiteLLM(
            model_name="test-model", base_url="http://gateway.test/v1", api_key="fixture-key"
        )
        evaluator = EvaluationClient()
        try:
            assert model.client.timeout is None
            assert evaluator.client.timeout == httpx.Timeout(None)
        finally:
            await model.close()
            await evaluator.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_judge_uses_plain_text_and_transformer_uses_json_output(temperature):
    requests = []

    def gateway(request):
        payload = json.loads(request.content)
        requests.append(payload)
        answer = '{"text":"Changed text."}' if "response_format" in payload else "3"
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
                        "message": {"role": "assistant", "content": answer},
                    }
                ],
            },
        )

    async def scenario():
        sdk = AsyncOpenAI(
            base_url="http://gateway.test/v1",
            api_key="test-key",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(gateway)),
        )
        model = LiteLLM(model_name="test-model", temperature=temperature, client=sdk)
        assert await model.generate("Return one score.", {"text": "Example."}) == "3"
        await model.generate("Return transformed JSON.", {"text": "Example."}, json_output=True)
        await model.close()

    asyncio.run(scenario())
    assert "response_format" not in requests[0]
    assert requests[1]["response_format"] == {"type": "json_object"}
    assert all(row["temperature"] == temperature for row in requests)
    assert all(row["model"] == "test-model" for row in requests)


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize(
    "choices",
    [
        [],
        [{"index": 0, "finish_reason": "length", "message": {"role": "assistant", "content": "3"}}],
        [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": None}}],
    ],
)
def test_shared_client_rejects_incomplete_text_and_json_completions(json_output, choices):
    def gateway(request):
        return httpx.Response(
            200,
            json={
                "id": "completion-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": choices,
            },
        )

    async def scenario():
        sdk = AsyncOpenAI(
            base_url="http://gateway.test/v1",
            api_key="test-key",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(gateway)),
        )
        model = LiteLLM(model_name="test-model", client=sdk)
        try:
            with pytest.raises(InvalidLLMResponse):
                await model.generate(
                    "Return a result.", {"text": "Example."}, json_output=json_output
                )
        finally:
            await model.close()

    asyncio.run(scenario())


def test_http_timeout_and_invalid_body_remain_distinct_raw_results():
    def handle(request):
        if request.url.path == "/timeout":
            raise httpx.ReadTimeout("Simulated timeout", request=request)
        return httpx.Response(200, text="not JSON")

    async def scenario():
        client = EvaluationClient(10, transport=httpx.MockTransport(handle))
        timeout = await client.post("one", "http://target.test/timeout", {"text": "Example."})
        invalid = await client.post("two", "http://target.test/invalid", {"text": "Example."})
        await client.close()
        return timeout, invalid

    timeout, invalid = asyncio.run(scenario())
    assert timeout.http_status is None
    assert timeout.error == "timeout"
    assert invalid.response_body == "not JSON"
    assert parse_response(invalid, TextDocument) == (None, "invalid_response")
