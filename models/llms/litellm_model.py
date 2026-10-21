import json

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from models import config


class InvalidLLMResponse(Exception):
    """The model did not produce a complete result in the agreed format."""


class LiteLLM:
    def __init__(
        self,
        model_name: str | None = config.LITELLM_MODEL,
        *,
        client: AsyncOpenAI | None = None,
    ):
        if model_name is None or not model_name.strip():
            raise RuntimeError("LITELLM_MODEL is not set.")
        if client is None:
            for name, value in (
                ("LITELLM_BASE_URL", config.LITELLM_BASE_URL),
                ("LITELLM_API_KEY", config.LITELLM_API_KEY),
            ):
                if value is None or not value.strip():
                    raise RuntimeError(f"{name} is not set.")
            client = AsyncOpenAI(
                base_url=config.LITELLM_BASE_URL,
                api_key=config.LITELLM_API_KEY,
                max_retries=0,
            )
        self.client = client
        self.model_name = model_name

    async def generate(self, instructions: str, document: dict) -> str:
        completion = await self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": json.dumps(document, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0,
        )
        if not isinstance(completion, ChatCompletion):
            raise InvalidLLMResponse
        try:
            completion = ChatCompletion.model_validate(completion.model_dump(warnings=False))
        except ValidationError:
            raise InvalidLLMResponse
        if not completion.choices:
            raise InvalidLLMResponse
        choice = completion.choices[0]
        if choice.finish_reason != "stop":
            raise InvalidLLMResponse
        content = choice.message.content
        if not isinstance(content, str):
            raise InvalidLLMResponse
        return content

    async def close(self):
        await self.client.close()
