from pathlib import Path

from evaluation.datasets.base import BaseDatasetProcessor
from evaluation.language import normalize_languages
from evaluation.policy import annotation, resolve_annotation_overlaps
from evaluation.schemas import EvaluationDocument
from evaluation.storage import content_hash


def source_id(row):
    """Released record numbers repeat across different generated documents."""
    return f"{row['record_id']}:{content_hash(row)[:16]}"


class DatasetProcessor(BaseDatasetProcessor):
    def load(self, path: Path):
        yield from self.convert_records(path, "redact", self.convert, id_factory=source_id)

    def convert(self, row, identifier):
        text = row["text"]
        entities, decisions = [], []
        for item in row["entities"]:
            uncertain = (
                item.get("disclosed") is not True or item.get("disclosure_form") != "complete"
            )
            entity, _ = annotation(
                text,
                item["start"],
                item["end"],
                item["entity_type"],
                item["entity_string"],
                decisions,
                identifier,
                uncertain=uncertain,
            )
            if entity is not None:
                entities.append(entity)
        ignored, exclusions, corrections = resolve_annotation_overlaps(entities, decisions)
        self.decisions.extend(exclusions)
        self.corrections.extend(corrections)
        axes = row.get("axes", {})
        languages = normalize_languages(axes.get("language"))
        if str(axes.get("code_switching", "none")).lower() not in {"none", "no", "off"}:
            languages = []
        source = "dataset" if languages else "detector"
        return EvaluationDocument(
            id=identifier,
            dataset="redact",
            text=text,
            languages=languages,
            language_source=source,
            entities=entities,
            ignore_regions=ignored,
        )
