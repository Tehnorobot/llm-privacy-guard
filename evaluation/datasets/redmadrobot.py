import re
from pathlib import Path

from evaluation.datasets.base import BaseDatasetProcessor, InvalidSourceAnnotation, structured
from evaluation.policy import annotation, resolve_annotation_overlaps
from evaluation.schemas import EvaluationDocument


class DatasetProcessor(BaseDatasetProcessor):
    def load(self, path: Path):
        yield from self.convert_records(path, "redmadrobot", self.convert)

    def convert(self, row, identifier):
        text = row["text"]
        tokens, tags = structured(row["tokens"]), structured(row["ner_tags"])
        if len(tokens) != len(tags):
            raise InvalidSourceAnnotation("token_tag_length_mismatch")
        positions, cursor = [], 0
        for token in tokens:
            match = re.compile(re.escape(token), re.IGNORECASE).search(text, cursor)
            if match is None or text[cursor : match.start()].strip():
                raise InvalidSourceAnnotation("token_alignment_failed")
            positions.append((match.start(), match.end()))
            cursor = match.end()
        if text[cursor:].strip():
            raise InvalidSourceAnnotation("unaligned_source_suffix")
        spans, current = [], None
        for (start, end), tag in zip(positions, tags):
            if tag == "O":
                if current is not None:
                    spans.append(current)
                    current = None
                continue
            prefix, label = tag.split("-", 1)
            if prefix not in {"B", "I"}:
                raise InvalidSourceAnnotation("invalid_bio_tag")
            if prefix == "I":
                if current is None or current[2] != label:
                    raise InvalidSourceAnnotation("orphan_bio_continuation")
                current = (current[0], end, label)
            else:
                if current is not None:
                    spans.append(current)
                current = (start, end, label)
        if current is not None:
            spans.append(current)
        entities, decisions = [], []
        for start, end, label in spans:
            entity, _ = annotation(text, start, end, label, None, decisions, identifier)
            if entity is not None:
                entities.append(entity)
        ignored, exclusions, corrections = resolve_annotation_overlaps(entities, decisions)
        self.decisions.extend(exclusions)
        self.corrections.extend(corrections)
        return EvaluationDocument(
            id=identifier,
            dataset="redmadrobot",
            text=text,
            languages=["ru"],
            language_source="dataset",
            entities=entities,
            ignore_regions=ignored,
        )
