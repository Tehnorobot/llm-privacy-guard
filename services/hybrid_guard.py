import asyncio
import math
from pathlib import Path
from threading import Lock

from openai import APIError, APITimeoutError

from diagnostics import log_event
from models.llms.litellm_model import InvalidLLMResponse
from models.rubert import RUBERT_CHECKPOINTS, RuBERTDetector
from schemas.documents import AnonymizedDocument, B2Fallback, TextDocument, TextSpan
from services.privacy_guard import PrivacyGuard, mask_spans
from services.requisite_rules import find_requisite_spans
from services.span_selection import merge_spans, select_ner_spans


class HybridGuard:
    def __init__(self, b2: PrivacyGuard, root: Path, device: str, llm_timeout: float | None = None):
        if llm_timeout is not None and (not math.isfinite(llm_timeout) or llm_timeout <= 0):
            raise ValueError("HYBRID_LLM_TIMEOUT_SECONDS must be positive and finite.")
        self.b2 = b2
        self.root = root
        self.device = device
        self.llm_timeout = llm_timeout
        self.detectors: dict[str, RuBERTDetector] = {}
        self.ner_lock = Lock()
        files = ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
        for path, _, _ in RUBERT_CHECKPOINTS.values():
            for name in files:
                if not (root / path / name).is_file():
                    raise FileNotFoundError(f"Missing checkpoint file: {root / path / name}")

    def detect_ner(self, text: str, requisites: set[TextSpan]) -> list[TextSpan]:
        predictions = {}
        with self.ner_lock:
            for source, (path, max_length, stride) in RUBERT_CHECKPOINTS.items():
                if source not in self.detectors:
                    self.detectors[source] = RuBERTDetector(
                        self.root / path, max_length, stride, self.device
                    )
                predictions[source] = self.detectors[source].detect(text)
        return select_ner_spans(text, predictions, requisites)

    async def detect_b2(self, document: TextDocument) -> tuple[list[TextSpan], B2Fallback | None]:
        try:
            spans = await asyncio.wait_for(self.b2.detect_spans(document), timeout=self.llm_timeout)
            return spans, None
        except (TimeoutError, APITimeoutError):
            return [], "timeout"
        except InvalidLLMResponse:
            return [], "invalid_response"
        except APIError as error:
            if error.code == "context_length_exceeded":
                return [], "context_length"
            return [], "upstream_error"

    async def anonymize(
        self, document: TextDocument
    ) -> tuple[AnonymizedDocument, B2Fallback | None]:
        requisites = set(find_requisite_spans(document.text))
        async with asyncio.TaskGroup() as tasks:
            ner_task = tasks.create_task(
                asyncio.to_thread(self.detect_ner, document.text, requisites)
            )
            b2_task = tasks.create_task(self.detect_b2(document))
        ner = ner_task.result()
        b2, fallback = b2_task.result()
        combined = merge_spans(document.text, ner, b2, requisites) if fallback is None else ner
        log_event(
            "privacy_guard",
            "hybrid_anonymization",
            ner_spans=len(ner),
            b2_spans=len(b2),
            selected_spans=len(combined),
            b2_error=fallback,
        )
        return mask_spans(document.text, combined), fallback
