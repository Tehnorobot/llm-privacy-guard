"""Inference for the RuBERT checkpoints selected in research/ner-bert."""

import re
from pathlib import Path

from schemas.documents import TextSpan

# These are the archive paths and inference windows for the selected checkpoints.
RUBERT_CHECKPOINTS = {
    "redmadrobot": ("runs/redmadrobot/rubert-v2-16epochs/checkpoints/epoch-13", 256, 64),
    "russian_pii_66k": ("runs/russian_pii_66k/rubert-v1/checkpoints/epoch-02", 96, 16),
    "hard_data": ("runs/hard_data/rubert-v1/checkpoints/epoch-04", 256, 64),
}


def decode_bio(text: str, offsets: list[tuple[int, int]], tags: list[str]) -> list[TextSpan]:
    spans = []
    current: TextSpan | None = None
    for (start, end), tag in zip(offsets, tags, strict=True):
        if tag == "O":
            if current is not None:
                spans.append(current)
                current = None
            continue
        prefix, kind = tag.split("-", 1)
        if (
            prefix == "I"
            and current is not None
            and current.entity_type == kind
            and not text[current.end : start].strip()
        ):
            current = TextSpan(current.start, end, kind)
        else:
            if current is not None:
                spans.append(current)
            current = TextSpan(start, end, kind)
    if current is not None:
        spans.append(current)
    return spans


class RuBERTDetector:
    def __init__(self, checkpoint: Path, max_length: int, stride: int, device: str):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            checkpoint,
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
        ).to(device)
        self.model.eval()
        self.device = device
        self.capacity = max_length - 2
        if (
            not self.tokenizer.is_fast
            or self.tokenizer.num_special_tokens_to_add(pair=False) != 2
            or not 0 <= stride < self.capacity
        ):
            raise ValueError("Expected the archived fast BERT tokenizer and window settings.")
        self.stride = stride
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        if self.labels[0] != "O" or any(
            not re.fullmatch(r"[BI]-[A-Z][A-Z0-9_]*", label) for label in self.labels[1:]
        ):
            raise ValueError("The RuBERT checkpoint must use the archived BIO label map.")

    def detect(self, text: str) -> list[TextSpan]:
        import torch

        encoded = self.tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        if not ids:
            return []
        if any(not 0 <= start < end <= len(text) for start, end in offsets):
            raise ValueError("RuBERT returned invalid character offsets.")

        windows = []
        start = 0
        while start < len(ids):
            end = min(start + self.capacity, len(ids))
            windows.append((start, end))
            if end == len(ids):
                break
            start = end - self.stride
        windows.sort(key=lambda window: window[1] - window[0])

        tags = ["O"] * len(ids)
        context = [(-1, 0)] * len(ids)
        with torch.inference_mode():
            for index in range(0, len(windows), 8):
                batch = windows[index : index + 8]
                tokens = [
                    [self.tokenizer.cls_token_id, *ids[start:end], self.tokenizer.sep_token_id]
                    for start, end in batch
                ]
                padded = self.tokenizer.pad(
                    [{"input_ids": items} for items in tokens],
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                )
                inputs = {key: tensor.to(self.device) for key, tensor in padded.items()}
                predictions = self.model(**inputs).logits.argmax(-1).cpu().tolist()
                for (start, end), labels in zip(batch, predictions, strict=True):
                    for position in range(start, end):
                        # The earlier window owns a token when its context is tied.
                        score = (min(position - start, end - 1 - position), -start)
                        if score > context[position]:
                            context[position] = score
                            tags[position] = self.labels[labels[position - start + 1]]
        return decode_bio(text, offsets, tags)
