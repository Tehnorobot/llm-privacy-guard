from collections.abc import Iterator
from pathlib import Path

from evaluation.datasets.base import BaseDatasetProcessor, records
from evaluation.schemas import EvaluationDocument


class DatasetProcessor(BaseDatasetProcessor):
    """Load a frozen reference set with explicit targets and ignored regions."""

    def load(self, path: Path) -> Iterator[EvaluationDocument]:
        for row in records(path):
            document = EvaluationDocument.model_validate(row)
            self.decisions.extend(
                {
                    "id": document.id,
                    "start": region.start,
                    "end": region.end,
                    "decision": "ignore",
                    "reason": "reviewed_exclusion",
                }
                for region in document.ignore_regions
            )
            yield document
