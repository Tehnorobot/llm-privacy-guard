import json
import re
from collections import Counter
from typing import TypeVar

from pydantic import ValidationError

from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from prompts.anonymization import ANONYMIZATION_PROMPT
from prompts.deanonymization import DEANONYMIZATION_PROMPT
from schemas.documents import (
    MARKER_PATTERN,
    AnonymizedDocument,
    MappingEntry,
    Metadata,
    TextDocument,
)
from services.detectors import find_values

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
        return self._hide_missed_values(document, result)

    def _hide_missed_values(
        self, document: TextDocument, result: AnonymizedDocument
    ) -> AnonymizedDocument:
        """Hide values that strict rules find but the LLM left visible in its text."""
        text = result.text
        mapping = dict(result.metadata.mapping)
        markers = {entry.original: marker for marker, entry in mapping.items()}
        taken = set(mapping) | set(re.findall(MARKER_PATTERN, document.text))
        for value, value_type in sorted(
            find_values(document.text).items(), key=lambda item: -len(item[0])
        ):
            if value not in text:
                continue
            if value not in markers:
                number = 1
                while f"<{value_type}_{number}>" in taken:
                    number += 1
                marker = f"<{value_type}_{number}>"
                taken.add(marker)
                markers[value] = marker
                mapping[marker] = MappingEntry(original=value, type=value_type)
            text = text.replace(value, markers[value])
        return AnonymizedDocument(text=text, metadata=Metadata(mapping=mapping))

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
