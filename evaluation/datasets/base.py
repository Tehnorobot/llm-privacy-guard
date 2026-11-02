import ast
import csv
import json
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

from evaluation.schemas import EvaluationDocument

DATA_SUFFIXES = {".csv", ".json", ".jsonl", ".parquet"}


class InvalidSourceAnnotation(ValueError):
    """A source record cannot provide trustworthy character annotations."""


class BaseDatasetProcessor(ABC):
    def __init__(self):
        self.decisions: list[dict] = []
        self.corrections: list[dict] = []

    @abstractmethod
    def load(self, path: Path) -> Iterator[EvaluationDocument]:
        """Yield exact source text and character-based annotations."""

    def convert_records(self, path, dataset, converter, id_factory=None):
        seen = set()
        for index, row in enumerate(records(path)):
            suffix = f"{index:06d}" if id_factory is None else str(id_factory(row))
            identifier = f"{dataset}:{suffix}"
            if identifier in seen:
                raise ValueError(f"Duplicate source ID: {identifier}.")
            seen.add(identifier)
            before = len(self.decisions)
            corrections_before = len(self.corrections)
            try:
                yield converter(row, identifier)
            except InvalidSourceAnnotation as error:
                del self.decisions[before:]
                del self.corrections[corrections_before:]
                self.decisions.append(
                    {"id": identifier, "decision": "exclude_document", "reason": str(error)}
                )


def source_files(path: Path) -> list[Path]:
    if path.is_file():
        if path.suffix not in DATA_SUFFIXES:
            raise ValueError(f"Unsupported dataset file: {path}.")
        return [path]
    if not path.is_dir():
        raise ValueError(f"Dataset does not exist: {path}.")
    files = sorted(p for p in path.rglob("*") if p.is_file() and p.suffix in DATA_SUFFIXES)
    if not files:
        raise ValueError(f"No dataset files in {path}.")
    return files


def structured(value):
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def records(path: Path):
    for file in source_files(path):
        if file.suffix == ".csv":
            with file.open(encoding="utf-8", newline="") as source:
                yield from csv.DictReader(source)
        elif file.suffix == ".jsonl":
            with file.open(encoding="utf-8") as source:
                for line in source:
                    yield json.loads(line)
        elif file.suffix == ".json":
            with file.open(encoding="utf-8") as source:
                data = json.load(source)
            if not isinstance(data, list):
                raise ValueError(f"Expected a JSON array of records in {file}.")
            yield from data
        else:
            import pyarrow.parquet as parquet

            for batch in parquet.ParquetFile(file).iter_batches(batch_size=256):
                yield from batch.to_pylist()
