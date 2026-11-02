import re
from collections import Counter

from pydantic import ValidationError

from models.llms.litellm_model import InvalidLLMResponse
from schemas.documents import TextDocument
from transformation_service.prompts import TRANSFORMATION_PROMPT


def placeholders(text: str) -> Counter:
    return Counter(re.findall(r"<[^<>\r\n]+>", text))


class TransformationService:
    def __init__(self, model):
        self.model = model

    async def transform(self, document: TextDocument) -> TextDocument:
        response = await self.model.generate(
            TRANSFORMATION_PROMPT, document.model_dump(), json_output=True
        )
        try:
            result = TextDocument.model_validate_json(response)
        except ValidationError as error:
            raise InvalidLLMResponse("Invalid transformed document.") from error
        if placeholders(result.text) != placeholders(document.text):
            raise InvalidLLMResponse("Transformation changed placeholders.")
        return result
