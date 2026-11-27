import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from diagnostics import log_event
from services.detectors import DetectedSpan

EDGE_PUNCTUATION = " \t\r\n.,;:!?()[]{}«»\"'`-—"
DEFAULT_BERT_NER_PATH = Path("models/weights/bert-base-ner-russian")
PERSON_LABELS = frozenset({"FIRST_NAME", "MIDDLE_NAME", "LAST_NAME", "PER", "PERSON"})


class SpanDetector(Protocol):
    def find_spans(self, text: str) -> list[DetectedSpan]: ...


@dataclass(frozen=True)
class _TokenWindow:
    window_index: int
    text_index: int
    input_ids: list[int]
    attention_mask: list[int]
    offsets: list[tuple[int, int]]


@dataclass(frozen=True)
class _TokenPrediction:
    window_index: int
    start: int
    end: int
    label: str
    score: float


def _trim_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start] in EDGE_PUNCTUATION:
        start += 1
    while end > start and text[end - 1] in EDGE_PUNCTUATION:
        end -= 1
    return start, end


def _deduplicate_predictions(preds: list[_TokenPrediction]) -> list[_TokenPrediction]:
    ordered = sorted(preds, key=lambda p: (p.window_index, p.start, p.end))
    seen: set[tuple[int, int]] = set()
    unique: list[_TokenPrediction] = []
    for pred in ordered:
        key = (pred.start, pred.end)
        if key not in seen:
            seen.add(key)
            unique.append(pred)
    return sorted(unique, key=lambda p: (p.start, p.end))


def _merge_person_spans(
    text: str, preds: list[_TokenPrediction]
) -> list[tuple[int, int, float]]:
    groups: list[tuple[int, int, list[float]]] = []
    for pred in preds:
        if pred.label == "O":
            continue
        base = pred.label.split("-", 1)[-1]
        if base not in PERSON_LABELS:
            continue
        if groups and text[groups[-1][1] : pred.start].strip() == "":
            prev_start, prev_end, prev_scores = groups[-1]
            groups[-1] = (prev_start, max(prev_end, pred.end), [*prev_scores, pred.score])
        else:
            groups.append((pred.start, pred.end, [pred.score]))

    spans: list[tuple[int, int, float]] = []
    for start, end, scores in groups:
        start, end = _trim_span(text, start, end)
        if start >= end:
            continue
        if sum(ch.isalpha() for ch in text[start:end]) < 2:
            continue
        spans.append((start, end, sum(scores) / len(scores)))
    return spans


class BertNERDetector:
    """Local HuggingFace BERT token-classification NER detector for PERSON spans.

    Public organizations and generic locations are excluded because the project
    protection policy treats them as out-of-policy negative examples.
    """

    def __init__(
        self,
        model_path: Path | str = DEFAULT_BERT_NER_PATH,
        *,
        min_score: float = 0.95,
        max_length: int = 512,
        stride: int = 64,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_score = min_score
        self.max_length = max_length
        self.stride = stride
        self._tokenizer = None
        self._model = None
        self._id2label: dict[int, str] = {}

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(self.model_path), local_files_only=True, use_fast=True
        )
        self._model = AutoModelForTokenClassification.from_pretrained(
            str(self.model_path), local_files_only=True
        )
        self._model.eval()
        self._id2label = {int(k): v for k, v in self._model.config.id2label.items()}

    def _build_windows(self, texts: list[str]) -> list[_TokenWindow]:
        windows: list[_TokenWindow] = []
        for text_index, text in enumerate(texts):
            if not text.strip():
                continue
            enc = self._tokenizer(
                text,
                return_offsets_mapping=True,
                return_overflowing_tokens=True,
                truncation=True,
                max_length=self.max_length,
                stride=self.stride,
            )
            for ids, mask, offsets in zip(
                enc["input_ids"], enc["attention_mask"], enc["offset_mapping"]
            ):
                windows.append(
                    _TokenWindow(
                        window_index=len(windows),
                        text_index=text_index,
                        input_ids=ids,
                        attention_mask=mask,
                        offsets=offsets,
                    )
                )
        return sorted(windows, key=lambda w: len(w.input_ids))

    def find_scored_spans(
        self, texts: list[str], *, batch_size: int = 32
    ) -> list[list[tuple[int, int, float]]]:
        """Run batched inference and return raw (start, end, score) PERSON spans per text."""
        import torch

        self._ensure_loaded()
        windows = self._build_windows(texts)
        raw_preds: list[list[_TokenPrediction]] = [[] for _ in texts]
        pad_id = self._tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0

        with torch.no_grad():
            for batch_start in range(0, len(windows), batch_size):
                batch = windows[batch_start : batch_start + batch_size]
                max_len = max(len(w.input_ids) for w in batch)
                input_ids = torch.tensor(
                    [w.input_ids + [pad_id] * (max_len - len(w.input_ids)) for w in batch],
                    dtype=torch.long,
                )
                attention_mask = torch.tensor(
                    [w.attention_mask + [0] * (max_len - len(w.attention_mask)) for w in batch],
                    dtype=torch.long,
                )
                logits = self._model(input_ids=input_ids, attention_mask=attention_mask).logits
                scores, pred_ids = torch.softmax(logits, dim=-1).max(dim=-1)

                for row_idx, window in enumerate(batch):
                    row_scores = scores[row_idx].tolist()
                    row_preds = pred_ids[row_idx].tolist()
                    for tok_idx, (char_start, char_end) in enumerate(window.offsets):
                        if char_start >= char_end:
                            continue
                        raw_preds[window.text_index].append(
                            _TokenPrediction(
                                window_index=window.window_index,
                                start=char_start,
                                end=char_end,
                                label=self._id2label[row_preds[tok_idx]],
                                score=row_scores[tok_idx],
                            )
                        )

        return [
            _merge_person_spans(text, _deduplicate_predictions(preds))
            for text, preds in zip(texts, raw_preds)
        ]

    def find_spans(self, text: str) -> list[DetectedSpan]:
        scored = self.find_scored_spans([text], batch_size=1)[0]
        return [
            DetectedSpan(start=start, end=end, type="PERSON", source="ner")
            for start, end, score in scored
            if score >= self.min_score
        ]


_DEFAULT_NER_DETECTOR: BertNERDetector | None = None
_NER_DISABLED_LOGGED = False


def is_bert_ner_available(model_path: Path = DEFAULT_BERT_NER_PATH) -> bool:
    return (
        model_path.is_dir()
        and importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


def get_default_ner_detector() -> SpanDetector | None:
    """Return the local BERT NER detector when weights and optional deps are present."""
    global _DEFAULT_NER_DETECTOR, _NER_DISABLED_LOGGED
    if not is_bert_ner_available():
        if not _NER_DISABLED_LOGGED:
            _NER_DISABLED_LOGGED = True
            log_event(
                "privacy_guard",
                "ner_disabled",
                reason="missing_weights_or_dependencies",
                model_path=str(DEFAULT_BERT_NER_PATH),
            )
        return None
    if _DEFAULT_NER_DETECTOR is None:
        _DEFAULT_NER_DETECTOR = BertNERDetector()
    return _DEFAULT_NER_DETECTOR
