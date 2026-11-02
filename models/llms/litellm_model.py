import json

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from diagnostics import model_request


class InvalidLLMResponse(Exception):
    """The model did not produce a complete result in the agreed format."""


class LiteLLM:
    def __init__(
        self,
        model_name: str | None,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0,
        timeout: float | None = None,
        client: AsyncOpenAI | None = None,
    ):
        if model_name is None or not model_name.strip():
            raise RuntimeError("The LLM model name is not set.")
        if client is None:
            for name, value in (("base_url", base_url), ("api_key", api_key)):
                if value is None or not value.strip():
                    raise RuntimeError(f"{name} is not set.")
            options = {}
            if timeout is not None:
                options["timeout"] = timeout
            client = AsyncOpenAI(
                base_url=base_url,
                api_key=api_key,
                max_retries=0,
                **options,
            )
        self.client = client
        self.model_name = model_name
        self.temperature = temperature

    async def generate(self, instructions: str, document: dict, *, json_output=False) -> str:
        async with model_request(self.model_name) as details:
            options = {}
            if json_output:
                options["response_format"] = {"type": "json_object"}
            completion = await self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": json.dumps(document, ensure_ascii=False)},
                ],
                temperature=self.temperature,
                **options,
            )
            if not isinstance(completion, ChatCompletion):
                raise InvalidLLMResponse("Invalid completion.")
            try:
                completion = ChatCompletion.model_validate(completion.model_dump(warnings=False))
            except ValidationError:
                raise InvalidLLMResponse("Invalid completion.")
            if not completion.choices:
                raise InvalidLLMResponse("Incomplete completion.")
            choice = completion.choices[0]
            details["finish_reason"] = choice.finish_reason
            if choice.finish_reason != "stop":
                raise InvalidLLMResponse("Incomplete completion.")
            content = choice.message.content
            if not isinstance(content, str):
                raise InvalidLLMResponse("Missing completion text.")
            return content

    async def close(self):
        await self.client.close()
