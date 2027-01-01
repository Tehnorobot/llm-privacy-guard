"""Recalculate a saved run without HTTP requests or loading language/LLM models."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from evaluation.alignment import actual_replacements
from evaluation.client import parse_response
from evaluation.judge import parse_score
from evaluation.metrics import anonymization_counts, positions
from evaluation.preparation import evaluator_hash, load_prepared
from evaluation.report import build_report, write_report
from evaluation.schemas import HTTPResult, JudgeResult
from evaluation.storage import content_hash, read_jsonl, verify_files
from schemas.documents import AnonymizedDocument, TextDocument


def indexed_rows(path: Path, expected: set[str]) -> dict[str, dict]:
    result = {}
    if path.exists():
        for row in read_jsonl(path):
            if row["id"] in result:
                raise ValueError(f"Duplicate saved ID in {path}.")
            result[row["id"]] = row
    if set(result) != expected:
        raise ValueError(f"Incomplete or unexpected records in {path}.")
    return result


def score_run(root: Path) -> dict:
    state = json.loads((root / "run.json").read_text(encoding="utf-8"))
    inputs = state["inputs"]
    if inputs["evaluator_sha256"] != evaluator_hash():
        raise ValueError("Use the evaluator recorded for this run.")
    if "files" in state:
        verify_files(root, state["files"])
    config = yaml.safe_load((root / "config.snapshot.yaml").read_text(encoding="utf-8"))
    if content_hash(config) != inputs["config_sha256"]:
        raise ValueError("The saved configuration changed.")
    prompt = (root / "judge.prompt.txt").read_text(encoding="utf-8")
    if content_hash(prompt) != inputs["judge_prompt_sha256"]:
        raise ValueError("The saved judge prompt changed.")
    manifest, documents, cases = load_prepared(Path(config["evaluation"]["prepared_data_dir"]))
    if content_hash(manifest) != inputs["manifest_sha256"]:
        raise ValueError("The prepared manifest changed.")
    selected = set(inputs["datasets"])
    documents = [document for document in documents if document.dataset in selected]
    identifiers = {document.id for document in documents}
    responses = indexed_rows(root / "anonymization.responses.jsonl", identifiers)
    stats = indexed_rows(root / "entity.statistics.jsonl", identifiers)
    anonymization, entity_groups, annotation_errors = {}, defaultdict(Counter), []
    for document in documents:
        row = HTTPResult.model_validate(responses[document.id])
        response, error = parse_response(row, AnonymizedDocument)
        replacements = []
        if error is None:
            try:
                replacements = actual_replacements(document.text, response)
            except ValueError:
                error = "invalid_transform"
        anonymization[document.id] = anonymization_counts(document, replacements, error)
        anonymization[document.id]["b2_error"] = row.b2_error if error is None else None
        masked = {i for item in replacements for i in range(item["start"], item["end"])}
        groups = defaultdict(list)
        for entity in document.entities:
            key = (
                document.dataset,
                entity.type,
                tuple(entity.languages),
                tuple(entity.context_languages),
            )
            groups[key].append(entity)
        for key, entities in groups.items():
            gold = positions(document.text, entities, document.ignore_regions)
            mentions = [
                positions(document.text, [entity], document.ignore_regions) for entity in entities
            ]
            entity_groups[key].update(
                gold_chars=len(gold),
                masked_chars=len(gold & masked),
                complete_mentions=sum(bool(mention) and mention <= masked for mention in mentions),
                total_mentions=len(entities),
            )
        for replacement in stats[document.id]["replacements"]:
            if "language_error" in replacement:
                annotation_errors.append(
                    {
                        "id": document.id,
                        "phase": "anonymization",
                        "error": replacement["language_error"],
                    }
                )
    restoration = {mode: {} for mode in cases}
    restored_groups = {}
    for mode, all_cases in cases.items():
        language_counts = Counter()
        items = [case for case in all_cases if case.id in identifiers]
        ids = {case.id for case in items}
        directory = root / "restoration" / mode
        responses = indexed_rows(directory / "responses.jsonl", ids)
        judgments = indexed_rows(directory / "judge.responses.jsonl", ids)
        statistics = indexed_rows(directory / "entity.statistics.jsonl", ids)
        annotations = indexed_rows(directory / "language.annotations.jsonl", ids)
        for case in items:
            _, error = parse_response(HTTPResult.model_validate(responses[case.id]), TextDocument)
            judgment = JudgeResult.model_validate(judgments[case.id])
            score, judge_error = None, False
            if error is not None:
                score = 0
            elif judgment.error is None:
                if judgment.response is None:
                    raise ValueError("A successful judge response has no text.")
                score = parse_score(judgment.response)
            else:
                judge_error = True
            restoration[mode][case.id] = {
                "score": score,
                "judge_error": judge_error,
                "processing_error": error,
                "control": not any(
                    key in case.request.text for key in case.request.metadata.mapping
                ),
                "judge_conflict": statistics[case.id]["judge_conflict"],
            }
            if annotations[case.id]["error"] is not None:
                annotation_errors.append(
                    {"id": case.id, "phase": mode, "error": annotations[case.id]["error"]}
                )
            for location in statistics[case.id]["restoration"]:
                entry = case.request.metadata.mapping[location["marker"]]
                key = (
                    case.id.split(":", 1)[0],
                    entry.type,
                    tuple(location["languages"]),
                    tuple(location["context_languages"]),
                    location["location_status"],
                )
                language_counts[key] += 1
        restored_groups[mode] = [
            {
                "dataset": key[0],
                "type": key[1],
                "languages": list(key[2]),
                "context_languages": list(key[3]),
                "location_status": key[4],
                "occurrences": count,
            }
            for key, count in sorted(language_counts.items())
        ]
    report = build_report(
        root.name,
        documents,
        anonymization,
        restoration,
        manifest["prepared_configured"],
        entity_groups,
        annotation_errors,
    )
    report["ignored_regions"] = sum(len(document.ignore_regions) for document in documents)
    report["ignored_chars"] = sum(
        len(positions(document.text, document.ignore_regions)) for document in documents
    )
    report["transformation_errors"] = manifest["transformation_errors"]
    report["restoration_entity_groups"] = restored_groups
    report["excluded_documents"] = [
        item
        for item in manifest["excluded"]
        if item["decision"] == "exclude_document" and item["id"].split(":", 1)[0] in selected
    ]
    write_report(root, report)
    return report
