from pathlib import Path

from evaluation.datasets.base import BaseDatasetProcessor, structured
from evaluation.policy import annotation, resolve_annotation_overlaps
from evaluation.schemas import EvaluationDocument


def source_id(row):
    """A released UID identifies a pair of US and international document variants."""
    locale = row.get("locale")
    if locale is None:
        return row["uid"]
    return f"{row['uid']}:{locale}"


class DatasetProcessor(BaseDatasetProcessor):
    def load(self, path: Path):
        yield from self.convert_records(path, "nemotron", self.convert, id_factory=source_id)

    def convert(self, row, identifier):
        text = row["text"]
        entities, decisions = [], []
        for item in structured(row["spans"]):
            entity, _ = annotation(
                text,
                item["start"],
                item["end"],
                item["label"],
                item.get("text"),
                decisions,
                identifier,
            )
            if entity is not None:
                entities.append(entity)
        ignored, exclusions, corrections = resolve_annotation_overlaps(entities, decisions)
        self.decisions.extend(exclusions)
        self.corrections.extend(corrections)
        return EvaluationDocument(
            id=identifier,
            dataset="nemotron",
            text=text,
            languages=["en"],
            language_source="dataset",
            entities=entities,
            ignore_regions=ignored,
        )
