import importlib
import json
import re
from pathlib import Path

from config import EvaluationConfig
from evaluation.alignment import gold_case, validate_changed_case
from evaluation.datasets.base import BaseDatasetProcessor, source_files
from evaluation.schemas import EvaluationDocument, RestorationCase
from evaluation.storage import (
    content_hash,
    exclusive_directory,
    file_hash,
    read_jsonl,
    tree_hash,
    verify_files,
    write_json,
    write_jsonl,
)
from evaluation.transformation import transform_cases


def evaluator_hash() -> str:
    root = Path(__file__).resolve().parent.parent
    return content_hash(
        {
            "evaluation": tree_hash(root / "evaluation", (".py",)),
            "config": file_hash(root / "config.py"),
            "cli": file_hash(root / "evaluate.py"),
            "schemas": file_hash(root / "schemas/documents.py"),
            "client": file_hash(root / "models/llms/litellm_model.py"),
            "diagnostics": file_hash(root / "diagnostics.py"),
            "dependencies": file_hash(root / "uv.lock"),
        }
    )


def dataset_processor(name: str) -> BaseDatasetProcessor:
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError(f"Unknown dataset processor: {name}.")
    path = Path(__file__).resolve().parent / "datasets" / f"{name}.py"
    if not path.is_file() or name in {"base", "__init__"}:
        raise ValueError(f"Unknown dataset processor: {name}.")
    module = importlib.import_module(f"evaluation.datasets.{name}")
    processor = module.DatasetProcessor()
    if not isinstance(processor, BaseDatasetProcessor):
        raise ValueError(f"Processor {name} must implement BaseDatasetProcessor.")
    return processor


def preparation_inputs(config: EvaluationConfig, datasets: list[str], annotator) -> dict:
    sources = {}
    for name in datasets:
        settings = config.datasets[name]
        sources[name] = [
            {"path": str(path), "sha256": file_hash(path)} for path in source_files(settings.path)
        ]
        if settings.sha256 is not None and (
            len(sources[name]) != 1 or sources[name][0]["sha256"] != settings.sha256
        ):
            raise ValueError(f"{name}: source SHA-256 differs from the configured test set.")
    modes = config.evaluation.restoration_modes
    prepared = config.evaluation.prepared_cases if "prepared" in modes else None
    fixture_hash = None
    if prepared is not None:
        if not prepared.is_file():
            raise ValueError(f"Prepared restoration file does not exist: {prepared}.")
        fixture_hash = file_hash(prepared)
    service = Path(__file__).resolve().parent.parent / "transformation_service"
    inputs = {
        "sources": sources,
        "datasets": {name: config.datasets[name].model_dump(mode="json") for name in datasets},
        "language": annotator.signature,
        "language_model": config.models.language_detector.model_dump(mode="json"),
        "restoration_modes": modes,
        "prepared_cases_sha256": fixture_hash,
        "evaluator_sha256": evaluator_hash(),
    }
    if "service" in modes:
        inputs["transformer_url"] = str(config.transformer.url)
        inputs["transformation_module"] = tree_hash(service, (".py", ".yaml"))
    return inputs


def load_prepared_cases(path: Path | None, seeds: list[RestorationCase]) -> list[RestorationCase]:
    if path is None:
        return []
    by_id = {case.id: case for case in seeds}
    result, seen = [], set()
    for row in read_jsonl(path):
        case = RestorationCase.model_validate(row)
        if case.id in seen:
            raise ValueError(f"Duplicate prepared case: {case.id}.")
        seen.add(case.id)
        # One fixture file may cover more datasets than selected for this preparation.
        if case.id not in by_id:
            prefix = case.id.split(":", 1)[0]
            if prefix in {seed.id.split(":", 1)[0] for seed in seeds}:
                raise ValueError(f"Prepared case references unknown source: {case.id}.")
            continue
        validate_changed_case(case, by_id[case.id])
        result.append(case)
    if not result:
        raise ValueError("Prepared cases contain no selected source documents.")
    return result


async def prepare(config: EvaluationConfig, datasets: list[str], client, annotator) -> dict:
    root = config.evaluation.prepared_data_dir
    with exclusive_directory(root):
        inputs = preparation_inputs(config, datasets, annotator)
        state_path = root / "preparation.json"
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["inputs"] != inputs:
                raise ValueError("Preparation inputs changed. Use a new prepared_data_dir.")
            if state["status"] == "completed":
                manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
                verify_files(root, manifest["files"])
                return manifest
        else:
            write_json(state_path, {"status": "running", "inputs": inputs})
        decisions, corrections, documents, seen = [], [], [], set()
        for name in datasets:
            processor = dataset_processor(config.datasets[name].processor)
            count = 0
            for document in processor.load(config.datasets[name].path):
                if document.dataset != name:
                    raise ValueError("Dataset key must match the processor's dataset name.")
                if document.id in seen:
                    raise ValueError(f"Duplicate document ID: {document.id}.")
                seen.add(document.id)
                documents.append(annotator.document(document))
                count += 1
            if not count:
                raise ValueError(f"Dataset {name} is empty.")
            decisions.extend(processor.decisions)
            corrections.extend(processor.corrections)
            excluded = sum(item["decision"] == "exclude_document" for item in processor.decisions)
            print(
                f"Prepared {name}: {count} documents, {excluded} invalid documents excluded",
                flush=True,
            )
        modes = config.evaluation.restoration_modes
        write_jsonl(root / "anonymization.jsonl", (item.model_dump() for item in documents))
        names = ["anonymization.jsonl", "language.annotations.jsonl"]
        seeds = []
        if modes:
            seeds = [gold_case(document) for document in documents]
            write_jsonl(root / "restoration.jsonl", (item.model_dump() for item in seeds))
            names.append("restoration.jsonl")
        if "prepared" in modes:
            prepared = load_prepared_cases(config.evaluation.prepared_cases, seeds)
            write_jsonl(
                root / "restoration.prepared.jsonl", (item.model_dump() for item in prepared)
            )
            names.append("restoration.prepared.jsonl")
        errors = []
        if "service" in modes:
            _, errors = await transform_cases(client, str(config.transformer.url), seeds, root)
            names.extend(["restoration.service.jsonl", "transformation.responses.jsonl"])
        manifest = {
            "sources": inputs["sources"],
            "inputs": inputs,
            "files": {name: file_hash(root / name) for name in names if (root / name).exists()},
            "excluded": decisions,
            "corrections": corrections,
            "prepared_configured": "prepared" in modes
            and config.evaluation.prepared_cases is not None,
            "transformation_errors": errors,
        }
        write_json(root / "manifest.json", manifest)
        status = "completed" if not errors else "incomplete"
        write_json(state_path, {"status": status, "inputs": inputs})
        if errors:
            raise ValueError(
                f"Transformation failed for {len(errors)} documents; see manifest.json. "
                "Run prepare again to retry failed transformations; successful replies are reused."
            )
        return manifest


def load_prepared(root: Path):
    state = json.loads((root / "preparation.json").read_text(encoding="utf-8"))
    if state["status"] != "completed":
        raise ValueError("Preparation is incomplete; evaluation cannot discard missing cases.")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if "restoration_modes" not in manifest["inputs"]:
        raise ValueError("Prepared inputs predate mode selection. Run prepare in a new directory.")
    if manifest["inputs"] != state["inputs"]:
        raise ValueError("Prepared manifest does not match its preparation inputs.")
    verify_files(root, manifest["files"])
    documents = [
        EvaluationDocument.model_validate(row) for row in read_jsonl(root / "anonymization.jsonl")
    ]
    cases = {
        mode: [
            RestorationCase.model_validate(row)
            for row in read_jsonl(root / f"restoration.{mode}.jsonl")
        ]
        for mode in manifest["inputs"]["restoration_modes"]
    }
    return manifest, documents, cases
