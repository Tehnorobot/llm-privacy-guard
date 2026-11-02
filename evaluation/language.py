"""Local token-level language identification with persistent context predictions."""

from collections import Counter
from pathlib import Path

import langcodes

from config import LanguageModelSettings, LanguageProcessing
from evaluation.storage import append_jsonl, content_hash, journal, tree_hash


def normalize_languages(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    result = set()
    for name in value:
        if not isinstance(name, str) or name.lower() in {"mixed", "unknown", "und", ""}:
            return []
        try:
            language = langcodes.Language.get(name.replace("_", "-")).language
        except langcodes.LanguageTagError:
            return []
        if language is None or not langcodes.tag_is_valid(language):
            return []
        result.add(language)
    return sorted(result)


class MixLIDBackend:
    def __init__(self, settings: LanguageModelSettings):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        if not (settings.path / "config.json").is_file():
            snapshot_download(settings.name, local_dir=settings.path)
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings.path, use_fast=True, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            settings.path, local_files_only=True, trust_remote_code=False
        ).eval()
        if not self.tokenizer.is_fast:
            raise ValueError("Language detection requires a tokenizer with character offsets.")
        if settings.max_length > self.model.config.max_position_embeddings:
            raise ValueError("Configured language window exceeds the model context.")
        self.torch = torch
        self.fingerprint = tree_hash(
            settings.path, (".json", ".safetensors", ".bin", ".model", ".txt")
        )

    def predict(self, text: str) -> list[dict]:
        if not text:
            return []
        encoded = self.tokenizer(
            text,
            truncation=True,
            max_length=self.settings.max_length,
            stride=self.settings.stride,
            return_overflowing_tokens=True,
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
        )
        offsets = encoded.pop("offset_mapping")
        special = encoded.pop("special_tokens_mask")
        encoded.pop("overflow_to_sample_mapping")
        seen, result = set(), []
        with self.torch.inference_mode():
            for window, spans in enumerate(offsets):
                inputs = {
                    key: self.torch.tensor([values[window]]) for key, values in encoded.items()
                }
                logits = self.model(**inputs).logits[0].float().softmax(dim=-1)
                scores, labels = logits.max(dim=-1)
                for index, (start, end) in enumerate(spans):
                    if special[window][index] or end <= start or (start, end) in seen:
                        continue
                    seen.add((start, end))
                    if text[start:end].isspace():
                        continue
                    result.append(
                        {
                            "start": start,
                            "end": end,
                            "label": self.model.config.id2label[int(labels[index])],
                            "score": float(scores[index]),
                        }
                    )
        return sorted(result, key=lambda item: (item["start"], item["end"]))


def context_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Use the containing paragraph, with stable coordinates independent of language."""
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", end)
    if right == -1:
        right = len(text)
    return left, right


class LanguageAnnotator:
    def __init__(self, backend, processing: LanguageProcessing, cache_path: Path):
        self.backend = backend
        self.processing = processing
        self.cache_path = cache_path
        self.signature = content_hash(
            {"model": backend.fingerprint, "rules": processing.model_dump()}
        )
        self.cache = journal(cache_path)

    def predict(self, text: str) -> list[dict]:
        key = content_hash({"signature": self.signature, "text": text})
        if key not in self.cache:
            tokens = self.backend.predict(text)
            for token in tokens:
                if not 0 <= token["start"] < token["end"] <= len(text):
                    raise ValueError("Language detector returned invalid token offsets.")
            row = {"id": key, "text": text, "tokens": tokens}
            append_jsonl(self.cache_path, row)
            self.cache[key] = row
        return self.cache[key]["tokens"]

    def languages(self, text: str, tokens: list[dict], start=0, end=None, excluded=()) -> list[str]:
        if end is None:
            end = len(text)
        letters = {
            i
            for i in range(start, end)
            if text[i].isalpha() and not any(left <= i < right for left, right in excluded)
        }
        if not letters:
            return ["zxx"]
        counts, known = Counter(), set()
        for token in tokens:
            covered = letters.intersection(range(token["start"], token["end"]))
            if not covered or token["score"] < self.processing.min_token_score:
                continue
            raw = token["label"]
            if raw in {"NUM", "PUNCT", "SYM", "SPACE", "OTHER"}:
                continue
            normalized = normalize_languages(raw)
            if not normalized:
                continue
            label = normalized[0]
            counts[label] += len(covered - known)
            known.update(covered)
        accepted = {
            name for name, count in counts.items() if count >= self.processing.min_language_letters
        }
        accepted_letters = sum(counts[name] for name in accepted)
        if accepted_letters < len(letters):
            accepted.add("und")
        return sorted(accepted)

    def entity(self, text: str, start: int, end: int, entity_type: str, technical_spans=()) -> dict:
        left, right = context_bounds(text, start, end)
        context = text[left:right]
        tokens = self.predict(context)
        languages = self.languages(context, tokens, start - left, end - left)
        if entity_type in self.processing.technical_entities:
            languages = ["zxx"]
        excluded = [(start - left, end - left)]
        excluded.extend(
            (max(0, a - left), min(right - left, b - left))
            for a, b in technical_spans
            if a < right and left < b
        )
        surrounding = self.languages(context, tokens, excluded=excluded)
        if surrounding == ["zxx"]:
            surrounding = []
        return {"languages": languages, "context_languages": surrounding}

    def document(self, document):
        if not document.languages:
            document.languages = self.languages(document.text, self.predict(document.text))
            document.language_source = "detector"
        technical = [
            (e.start, e.end)
            for e in document.entities
            if e.type in self.processing.technical_entities
        ]
        for entity in document.entities:
            annotation = self.entity(
                document.text, entity.start, entity.end, entity.type, technical
            )
            entity.languages = annotation["languages"]
            entity.context_languages = annotation["context_languages"]
        return document
