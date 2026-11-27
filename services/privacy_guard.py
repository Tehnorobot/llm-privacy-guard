import asyncio
import json
import re
from collections import Counter
from typing import TypeVar

from pydantic import ValidationError

from diagnostics import log_event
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
from services.detectors import DetectedSpan, find_rule_spans, resolve_spans
from services.ner import SpanDetector, get_default_ner_detector

ResultDocument = TypeVar("ResultDocument", bound=TextDocument)


def _extract_llm_spans(source: str, result: AnonymizedDocument) -> list[DetectedSpan] | None:
    """Align markers in the LLM output back to exact character spans in source.

    Returns None if the LLM output does not reconstruct source verbatim.
    """
    mapping = result.metadata.mapping
    if not mapping:
        return [] if result.text == source else None
    pattern = re.compile("|".join(re.escape(key) for key in sorted(mapping, key=len, reverse=True)))
    parts: list[str] = []
    spans: list[DetectedSpan] = []
    cursor = 0
    position = 0
    for match in pattern.finditer(result.text):
        prefix = result.text[cursor : match.start()]
        marker = match.group()
        entry = mapping[marker]
        parts.extend((prefix, entry.original))
        position += len(prefix)
        spans.append(
            DetectedSpan(
                start=position,
                end=position + len(entry.original),
                type=entry.type,
                source="llm",
                marker=marker,
            )
        )
        position += len(entry.original)
        cursor = match.end()
    parts.append(result.text[cursor:])
    if "".join(parts) != source:
        return None
    return spans


class PrivacyGuard:
    def __init__(
        self,
        llm: LiteLLM,
        *,
        ner_detector: SpanDetector | None = None,
        use_ner: bool = True,
    ):
        self.llm = llm
        if ner_detector is not None:
            self.ner_detector: SpanDetector | None = ner_detector
        elif use_ner:
            self.ner_detector = get_default_ner_detector()
        else:
            self.ner_detector = None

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
        return await self._hide_missed_values(document, result)

    async def _hide_missed_values(
        self, document: TextDocument, result: AnonymizedDocument
    ) -> AnonymizedDocument:
        """Merge LLM spans with rule-based and NER detections to hide missed values."""
        llm_spans = _extract_llm_spans(document.text, result)
        if llm_spans is None:
            log_event(
                "privacy_guard",
                "hybrid_post_detection_skipped",
                reason="llm_alignment_mismatch",
            )
            return result

        rule_spans = find_rule_spans(document.text)
        ner_spans: list[DetectedSpan] = []
        if self.ner_detector is not None:
            ner_spans = await asyncio.to_thread(self.ner_detector.find_spans, document.text)
        resolved = resolve_spans([*llm_spans, *rule_spans, *ner_spans])
        if len(resolved) == len(llm_spans):
            return result

        mapping = dict(result.metadata.mapping)
        markers = {entry.original: marker for marker, entry in mapping.items()}
        taken = set(mapping) | set(re.findall(MARKER_PATTERN, document.text))
        parts: list[str] = []
        cursor = 0
        for span in resolved:
            parts.append(document.text[cursor : span.start])
            if span.source == "llm" and span.marker is not None:
                parts.append(span.marker)
            else:
                value = document.text[span.start : span.end]
                if value not in markers:
                    number = 1
                    while f"<{span.type}_{number}>" in taken:
                        number += 1
                    marker = f"<{span.type}_{number}>"
                    taken.add(marker)
                    markers[value] = marker
                    mapping[marker] = MappingEntry(original=value, type=span.type)
                parts.append(markers[value])
            cursor = span.end
        parts.append(document.text[cursor:])
        return AnonymizedDocument(text="".join(parts), metadata=Metadata(mapping=mapping))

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
