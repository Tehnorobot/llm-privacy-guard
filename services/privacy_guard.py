import json
import re
from collections import Counter
from typing import TypeVar

from pydantic import ValidationError

from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from prompts.anonymization import ANONYMIZATION_PROMPT
from prompts.deanonymization import DEANONYMIZATION_PROMPT
from schemas.documents import MARKER_PATTERN, AnonymizedDocument, TextDocument

ResultDocument = TypeVar("ResultDocument", bound=TextDocument)


class PrivacyGuard:
    def __init__(self, llm: LiteLLM):
        self.llm = llm

    async def _generate(
        self,
        document: TextDocument,
        instructions: str,
        result_type: type[ResultDocument],
    ) -> ResultDocument:
        schema = json.dumps(result_type.model_json_schema(), ensure_ascii=False)
        content = await self.llm.generate(
            instructions + "\nOutput JSON Schema:\n" + schema,
            document.model_dump(),
            json_output=True,
        )
        try:
            return result_type.model_validate_json(content)
        except ValidationError:
            raise InvalidLLMResponse

    async def anonymize(self, document: TextDocument) -> AnonymizedDocument:
        result = await self._generate(document, ANONYMIZATION_PROMPT, AnonymizedDocument)
        for marker in re.findall(MARKER_PATTERN, result.text):
            if marker not in result.metadata.mapping and marker not in document.text:
                raise InvalidLLMResponse
        for marker, entry in result.metadata.mapping.items():
            if marker in document.text:
                raise InvalidLLMResponse
            if marker not in result.text:
                raise InvalidLLMResponse
            if entry.original not in document.text:
                raise InvalidLLMResponse
        return result

    async def deanonymize(self, document: AnonymizedDocument) -> TextDocument:
        result = await self._generate(document, DEANONYMIZATION_PROMPT, TextDocument)
        mapping = document.metadata.mapping
        unknown = Counter(
            marker for marker in re.findall(r"<[^<>\r\n]+>", document.text) if marker not in mapping
        )
        for marker, count in unknown.items():
            if result.text.count(marker) < count:
                raise InvalidLLMResponse
        for marker in mapping:
            if marker in result.text:
                raise InvalidLLMResponse
        return result
