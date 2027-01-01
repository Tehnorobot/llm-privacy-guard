import json
import re
from collections import Counter
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from prompts.anonymization import ANONYMIZATION_PROMPT
from prompts.deanonymization import DEANONYMIZATION_PROMPT
from schemas.documents import (
    MARKER_PATTERN,
    AnonymizedDocument,
    DetectionResult,
    MappingEntry,
    Metadata,
    TextDocument,
    TextSpan,
)
from services.requisite_rules import find_requisite_spans

ResultDocument = TypeVar("ResultDocument", bound=BaseModel)

ANGLE_TOKEN_PATTERN = re.compile(r"<[^<>\r\n]+>")
EXACT_IDENTIFIER_TYPES = frozenset(
    {
        "PHONE",
        "EMAIL",
        "CREDIT_CARD",
        "IP_ADDRESS",
        "PERSONAL_ID",
        "BANK_ACCOUNT",
        "TOKEN",
        "DATE_OF_BIRTH",
        "TAX_IDENTIFIER",
        "ORG_REGISTRATION_ID",
        "BANK_ROUTING_NUMBER",
    }
)

UNRESOLVED_MARKER_ERROR = (
    "Restoration failed: one or more known markers remained unresolved in the model output."
)
UNKNOWN_MARKER_ERROR = (
    "Restoration failed: unknown markers from the input were removed or modified by the model."
)
ALTERED_IDENTIFIER_ERROR = (
    "Restoration failed: one or more exact identifiers were altered or dropped by the model."
)


class RestorationError(InvalidLLMResponse):
    """Safe, caller-facing restoration failure reason without private document content."""


def _canonical_marker_key(token: str) -> str:
    inner = token[1:-1].strip()
    return re.sub(r"[\s-]+", "_", inner).upper()


def _normalize_known_markers(
    text: str, mapping: dict[str, MappingEntry], *, skip_present_keys: bool = True
) -> str:
    """Normalize minor casing or spacing alterations of known markers in text.

    Only tokens that unambiguously match a single key in mapping are normalized.
    When skip_present_keys is True, keys that already occur verbatim in text are
    not normalized from altered variants so literal template text stays intact.
    """
    if not mapping or "<" not in text:
        return text
    canonical_to_keys: dict[str, list[str]] = {}
    for key in mapping:
        canonical = _canonical_marker_key(key)
        canonical_to_keys.setdefault(canonical, []).append(key)
    unique_lookup = {
        canonical: keys[0] for canonical, keys in canonical_to_keys.items() if len(keys) == 1
    }

    def replace(match: re.Match[str]) -> str:
        token = match.group()
        if token in mapping:
            return token
        canonical = _canonical_marker_key(token)
        if canonical not in unique_lookup:
            return token
        target_key = unique_lookup[canonical]
        if skip_present_keys and target_key in text:
            return token
        return target_key

    return ANGLE_TOKEN_PATTERN.sub(replace, text)


def _marker_regex(keys: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(key) for key in sorted(keys, key=len, reverse=True)))


def mask_spans(text: str, spans: list[TextSpan]) -> AnonymizedDocument:
    mapping: dict[str, MappingEntry] = {}
    markers: dict[tuple[str, str], str] = {}
    next_number: Counter[str] = Counter()
    existing_markers = set(re.findall(MARKER_PATTERN, text))
    parts: list[str] = []
    cursor = 0

    for span in sorted(spans, key=lambda span: (span.start, span.end)):
        if not cursor <= span.start < span.end <= len(text):
            raise ValueError("Anonymization spans must be in bounds and non-overlapping.")
        parts.append(text[cursor : span.start])
        original = text[span.start : span.end]
        kind = span.entity_type
        key = (original, kind)
        if key not in markers:
            while True:
                next_number[kind] += 1
                marker = f"<{kind}_{next_number[kind]}>"
                if marker not in existing_markers:
                    break
            markers[key] = marker
            mapping[marker] = MappingEntry(original=original, type=kind)
        parts.append(markers[key])
        cursor = span.end

    parts.append(text[cursor:])
    return AnonymizedDocument(text="".join(parts), metadata=Metadata(mapping=mapping))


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
        return mask_spans(document.text, await self.detect_spans(document))

    async def detect_spans(self, document: TextDocument) -> list[TextSpan]:
        detected = await self._generate(document, ANONYMIZATION_PROMPT, DetectionResult)
        types: dict[str, str] = {}
        for value in detected.values:
            if value.original not in document.text:
                raise InvalidLLMResponse
            previous = types.setdefault(value.original, value.type)
            if previous != value.type:
                raise InvalidLLMResponse

        reserved = [match.span() for match in re.finditer(MARKER_PATTERN, document.text)]
        spans: list[TextSpan] = []

        if types:
            pattern = re.compile(
                "|".join(re.escape(value) for value in sorted(types, key=len, reverse=True))
            )
            for match in pattern.finditer(document.text):
                start, end = match.span()
                if any(start < r_end and end > r_start for r_start, r_end in reserved):
                    continue
                spans.append(TextSpan(start=start, end=end, entity_type=types[match.group()]))

        for req_span in find_requisite_spans(document.text):
            if any(
                req_span.start < r_end and req_span.end > r_start for r_start, r_end in reserved
            ):
                continue
            if any(req_span.start < s.end and req_span.end > s.start for s in spans):
                continue
            spans.append(req_span)

        return spans

    async def deanonymize(self, document: AnonymizedDocument) -> TextDocument:
        mapping = document.metadata.mapping
        if not document.text or not mapping:
            return TextDocument(text=document.text)

        normalized_text = _normalize_known_markers(document.text, mapping, skip_present_keys=True)
        known_pattern = _marker_regex(list(mapping))
        present_matches = list(known_pattern.finditer(normalized_text))
        if not present_matches:
            return TextDocument(text=normalized_text)

        present_keys = {match.group() for match in present_matches}
        needs_llm = any(mapping[key].type not in EXACT_IDENTIFIER_TYPES for key in present_keys)
        if not needs_llm:
            restored = known_pattern.sub(lambda m: mapping[m.group()].original, normalized_text)
            return TextDocument(text=restored)

        normalized_doc = AnonymizedDocument(text=normalized_text, metadata=document.metadata)
        result = await self._generate(normalized_doc, DEANONYMIZATION_PROMPT, TextDocument)

        unknown = Counter(
            token for token in ANGLE_TOKEN_PATTERN.findall(normalized_text) if token not in mapping
        )
        for token, count in unknown.items():
            if result.text.count(token) < count:
                raise RestorationError(UNKNOWN_MARKER_ERROR)

        normalized_output = _normalize_known_markers(result.text, mapping, skip_present_keys=False)
        text_without_markers = known_pattern.sub("", normalized_text)
        literal_altered_input = _normalize_known_markers(
            text_without_markers, mapping, skip_present_keys=False
        )
        for marker in mapping:
            if marker in result.text:
                raise RestorationError(UNRESOLVED_MARKER_ERROR)
            if normalized_output.count(marker) > literal_altered_input.count(marker):
                raise RestorationError(UNRESOLVED_MARKER_ERROR)

        exact_counts: Counter[str] = Counter()
        for match in present_matches:
            entry = mapping[match.group()]
            if entry.type in EXACT_IDENTIFIER_TYPES:
                exact_counts[entry.original] += 1
        for original, needed in exact_counts.items():
            expected_min = text_without_markers.count(original) + needed
            if result.text.count(original) < expected_min:
                raise RestorationError(ALTERED_IDENTIFIER_ERROR)

        return result
