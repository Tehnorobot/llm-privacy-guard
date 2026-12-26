import asyncio
import math
import re
from bisect import bisect_right
from pathlib import Path

from openai import APIError, APITimeoutError

from diagnostics import log_event
from models.llms.litellm_model import InvalidLLMResponse
from models.rubert import RUBERT_CHECKPOINTS, RuBERTDetector
from schemas.documents import MARKER_PATTERN, AnonymizedDocument, B2Fallback, TextDocument, TextSpan
from services.privacy_guard import PrivacyGuard, mask_spans
from services.requisite_rules import REQUISITE_TYPES

B2_SUPPLEMENT_TYPES = frozenset({"PERSON", "DATE_OF_BIRTH", "TOKEN"}) | REQUISITE_TYPES


def merge_spans(ner: list[TextSpan], b2: list[TextSpan]) -> list[TextSpan]:
    """Keep the NER mask and add disjoint spans of the selected B2 types."""
    ends = [span.end for span in ner]
    additions = []
    for span in b2:
        if span.entity_type in B2_SUPPLEMENT_TYPES:
            index = bisect_right(ends, span.start)
            if index == len(ner) or span.end <= ner[index].start:
                additions.append(span)
    return ner + additions


class HybridGuard:
    def __init__(self, b2: PrivacyGuard, root: Path, device: str, llm_timeout: float):
        if not math.isfinite(llm_timeout) or llm_timeout <= 0:
            raise ValueError("HYBRID_LLM_TIMEOUT_SECONDS must be positive and finite.")
        self.b2 = b2
        self.root = root
        self.device = device
        self.llm_timeout = llm_timeout
        self.detectors: dict[str, RuBERTDetector] = {}
        self.load_lock = asyncio.Lock()
        files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
        for path, _, _ in RUBERT_CHECKPOINTS.values():
            for name in files:
                if not (root / path / name).is_file():
                    raise FileNotFoundError(f"Missing checkpoint file: {root / path / name}")

    async def detector(self, dataset: str) -> RuBERTDetector:
        async with self.load_lock:
            if dataset not in self.detectors:
                path, max_length, stride = RUBERT_CHECKPOINTS[dataset]
                self.detectors[dataset] = await asyncio.to_thread(
                    RuBERTDetector, self.root / path, max_length, stride, self.device
                )
            return self.detectors[dataset]

    async def anonymize(
        self, dataset: str, document: TextDocument
    ) -> tuple[AnonymizedDocument, B2Fallback | None]:
        detector = await self.detector(dataset)
        spans = await asyncio.to_thread(detector.detect, document.text)
        reserved = [match.span() for match in re.finditer(MARKER_PATTERN, document.text)]
        ner = [
            span
            for span in spans
            if not any(start < span.end and span.start < end for start, end in reserved)
        ]
        b2: list[TextSpan] = []
        fallback: B2Fallback | None = None
        try:
            b2 = await asyncio.wait_for(self.b2.detect_spans(document), timeout=self.llm_timeout)
        except (TimeoutError, APITimeoutError):
            fallback = "timeout"
        except InvalidLLMResponse:
            fallback = "invalid_response"
        except APIError as error:
            fallback = (
                "context_length" if error.code == "context_length_exceeded" else "upstream_error"
            )
        combined = merge_spans(ner, b2)
        log_event(
            "privacy_guard",
            "hybrid_anonymization",
            dataset=dataset,
            ner_spans=len(ner),
            b2_added_spans=len(combined) - len(ner),
            b2_error=fallback,
        )
        return mask_spans(document.text, combined), fallback
