import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from prompts.anonymization import ANONYMIZATION_PROMPT
from schemas.documents import (
    MARKER_PATTERN,
    AnonymizedDocument,
    DetectionResult,
    MappingEntry,
    Metadata,
    TextDocument,
)

ResultDocument = TypeVar("ResultDocument", bound=BaseModel)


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
            instructions + "\nOutput JSON Schema:\n" + schema, document.model_dump()
        )
        try:
            return result_type.model_validate_json(content)
        except ValidationError:
            raise InvalidLLMResponse

    async def anonymize(self, document: TextDocument) -> AnonymizedDocument:
        detected = await self._generate(document, ANONYMIZATION_PROMPT, DetectionResult)
        types: dict[str, str] = {}
        for value in detected.values:
            if value.original not in document.text:
                raise InvalidLLMResponse
            previous = types.setdefault(value.original, value.type)
            if previous != value.type:
                raise InvalidLLMResponse

        if not types:
            return AnonymizedDocument(
                text=document.text, metadata=Metadata(schema_version=1, mapping={})
            )

        # Alternation chooses the longest candidate at the leftmost position.
        pattern = re.compile(
            "|".join(re.escape(value) for value in sorted(types, key=len, reverse=True))
        )
        mapping: dict[str, MappingEntry] = {}
        markers: dict[str, str] = {}
        next_number: dict[str, int] = {}
        reserved = [match.span() for match in re.finditer(MARKER_PATTERN, document.text)]

        def replace(match: re.Match[str]) -> str:
            original = match.group()
            if any(match.start() < end and match.end() > start for start, end in reserved):
                return original
            if original not in markers:
                kind = types[original]
                number = next_number.get(kind, 1)
                marker = f"<{kind}_{number}>"
                while marker in document.text:
                    number += 1
                    marker = f"<{kind}_{number}>"
                next_number[kind] = number + 1
                markers[original] = marker
                mapping[marker] = MappingEntry(original=original, type=kind)
            return markers[original]

        text = pattern.sub(replace, document.text)
        return AnonymizedDocument(text=text, metadata=Metadata(schema_version=1, mapping=mapping))

    async def deanonymize(self, document: AnonymizedDocument) -> TextDocument:
        mapping = document.metadata.mapping
        if not mapping:
            return TextDocument(text=document.text)
        pattern = re.compile("|".join(re.escape(marker) for marker in mapping))
        return TextDocument(
            text=pattern.sub(lambda match: mapping[match.group()].original, document.text)
        )
