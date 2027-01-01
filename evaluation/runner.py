import json
import re
from collections import Counter
from urllib.parse import quote

import yaml

from config import EvaluationConfig
from evaluation.alignment import actual_replacements, restored_spans
from evaluation.client import operation_url, parse_response
from evaluation.judge import evaluate_restoration, parse_score
from evaluation.metrics import positions
from evaluation.preparation import evaluator_hash, load_prepared
from evaluation.prompts import LLM_JUDGE_RESTORATION_PROMPT
from evaluation.schemas import HTTPResult, JudgeResult
from evaluation.scoring import score_run
from evaluation.storage import (
    append_jsonl,
    content_hash,
    exclusive_directory,
    file_hash,
    journal,
    verify_files,
    write_json,
    write_jsonl,
)
from schemas.documents import AnonymizedDocument, TextDocument


async def request_saved(client, path, saved, identifier, url, payload):
    if identifier not in saved:
        result = await client.post(identifier, url, payload)
        record = result.model_dump()
        if result.b2_error is None:
            record.pop("b2_error")
        append_jsonl(path, record)
        saved[identifier] = record
    return HTTPResult.model_validate(saved[identifier])


def restoration_diagnostics(case, response, locations, technical_entities):
    unknown = Counter(re.findall(r"<[^<>\r\n]+>", case.request.text))
    for marker in case.request.metadata.mapping:
        unknown.pop(marker, None)
    issues = []
    output_unknown = Counter(re.findall(r"<[^<>\r\n]+>", response))
    if any(output_unknown[key] < count for key, count in unknown.items()):
        issues.append("changed_unknown_placeholder")
    for row in locations:
        entry = case.request.metadata.mapping[row["marker"]]
        if row["location_status"] == "located" and entry.type in technical_entities:
            span = row["span"]
            if response[span["start"] : span["end"]] != entry.original:
                issues.append("corrupted_identifier")
    return sorted(set(issues))


def run_signature(config, datasets, manifest, annotator):
    return {
        "config_sha256": content_hash(config.model_dump(mode="json")),
        "datasets": datasets,
        "manifest_sha256": content_hash(manifest),
        "evaluator_sha256": evaluator_hash(),
        "language_detector_sha256": annotator.backend.fingerprint,
        "judge_prompt_sha256": content_hash(LLM_JUDGE_RESTORATION_PROMPT),
    }


async def run(config: EvaluationConfig, datasets, run_id, client, judge, annotator):
    manifest, documents, cases = load_prepared(config.evaluation.prepared_data_dir)
    if manifest["inputs"]["restoration_modes"] != config.evaluation.restoration_modes:
        raise ValueError("Restoration modes differ from prepared inputs. Run prepare first.")
    documents = [doc for doc in documents if doc.dataset in datasets]
    present = {doc.dataset for doc in documents}
    if present != set(datasets):
        raise ValueError("Requested datasets are absent from prepared data.")
    for name in datasets:
        expected = config.datasets[name].sha256
        if expected is not None:
            prepared = [source["sha256"] for source in manifest["sources"][name]]
            if prepared != [expected]:
                raise ValueError(f"{name}: prepared data does not use the configured test set.")
    if manifest["inputs"]["language"] != annotator.signature:
        raise ValueError("Language model or processing rules differ from prepared data.")
    by_id = {doc.id: doc for doc in documents}
    cases = {mode: [case for case in items if case.id in by_id] for mode, items in cases.items()}
    root = config.evaluation.artifacts_dir / run_id
    if annotator.cache_path.resolve() != (root / "language.annotations.jsonl").resolve():
        raise ValueError("Run language cache must belong to the run directory.")
    with exclusive_directory(root):
        signature = run_signature(config, datasets, manifest, annotator)
        state_path = root / "run.json"
        state = {"status": "running", "inputs": signature}
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["inputs"] != signature:
                raise ValueError("Run inputs changed. Choose another run ID.")
            if state["status"] == "completed":
                verify_files(root, state["files"])
                return json.loads((root / "report.json").read_text(encoding="utf-8"))
        else:
            write_json(root / "manifest.json", manifest)
            (root / "config.snapshot.yaml").write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
            )
            (root / "judge.prompt.txt").write_text(LLM_JUDGE_RESTORATION_PROMPT, encoding="utf-8")
        write_json(state_path, {"status": "running", "inputs": signature})
        try:
            await evaluate_all(config, documents, cases, root, client, judge, annotator)
            report = score_run(root)
        except BaseException:
            write_json(state_path, {"status": "interrupted", "inputs": signature})
            raise
        files = {
            str(path.relative_to(root)): file_hash(path)
            for path in sorted(root.rglob("*"))
            if path.is_file()
            and path.name not in {"run.json", ".lock"}
            and not path.name.endswith(".tmp")
        }
        write_json(state_path, {"status": report["status"], "inputs": signature, "files": files})
        return report


async def evaluate_all(config, documents, cases, root, client, judge, annotator):
    statistics = []
    anon_path = root / "anonymization.responses.jsonl"
    saved = journal(anon_path)
    if saved.keys() - {doc.id for doc in documents}:
        raise ValueError("Unexpected anonymization response IDs.")
    for index, document in enumerate(documents, 1):
        endpoint = config.system.endpoints.anonymize.replace(
            "{dataset}", quote(document.dataset, safe="")
        )
        row = await request_saved(
            client,
            anon_path,
            saved,
            document.id,
            operation_url(config.system.base_url, endpoint),
            {"text": document.text},
        )
        response, error = parse_response(row, AnonymizedDocument)
        replacements = []
        if error is None:
            try:
                replacements = actual_replacements(document.text, response)
            except ValueError:
                error = "invalid_transform"
        masked = set()
        if error is None:
            technical = [
                (item["start"], item["end"])
                for item in replacements
                if response.metadata.mapping[item["marker"]].type
                in config.evaluation.language_processing.technical_entities
            ]
            for replacement in replacements:
                masked.update(range(replacement["start"], replacement["end"]))
                entry = response.metadata.mapping[replacement["marker"]]
                try:
                    replacement.update(
                        annotator.entity(
                            document.text,
                            replacement["start"],
                            replacement["end"],
                            entry.type,
                            technical,
                        )
                    )
                except (RuntimeError, ValueError) as exception:
                    replacement["language_error"] = type(exception).__name__
                    replacement.update(languages=[], context_languages=[])
        mentions = []
        for entity_index, entity in enumerate(document.entities):
            gold = positions(document.text, [entity], document.ignore_regions)
            covered = len(gold & masked)
            mentions.append({"entity_index": entity_index, "masked_chars": covered})
        statistics.append(
            {"id": document.id, "anonymization": mentions, "replacements": replacements}
        )
        if index % 100 == 0:
            print(f"Anonymization: {index}/{len(documents)}", flush=True)
    write_jsonl(root / "entity.statistics.jsonl", statistics)
    by_id = {doc.id: doc for doc in documents}
    for mode, items in cases.items():
        directory = root / "restoration" / mode
        response_path, judge_path = (
            directory / "responses.jsonl",
            directory / "judge.responses.jsonl",
        )
        responses, judgments = journal(response_path), journal(judge_path)
        ids = {case.id for case in items}
        if responses.keys() - ids or judgments.keys() - ids:
            raise ValueError(f"Unexpected response IDs in restoration/{mode}.")
        mode_statistics, annotations = [], []
        for index, case in enumerate(items, 1):
            document = by_id[case.id]
            row = await request_saved(
                client,
                response_path,
                responses,
                case.id,
                operation_url(config.system.base_url, config.system.endpoints.deanonymize),
                case.request.model_dump(),
            )
            response, error = parse_response(row, TextDocument)
            if case.id not in judgments:
                if error is None:
                    judgment = await evaluate_restoration(judge, document, case, response.text)
                else:
                    judgment = JudgeResult(id=case.id, response=None, error="service_error")
                append_jsonl(judge_path, judgment.model_dump())
                judgments[case.id] = judgment.model_dump()
            judgment = JudgeResult.model_validate(judgments[case.id])
            score = None
            if error is not None:
                score = 0
            elif judgment.error is None:
                score = parse_score(judgment.response)
            text = response.text if response is not None else None
            locations = restored_spans(case, text)
            document_languages, language_error = [], None
            if text is not None:
                try:
                    if text == document.text:
                        document_languages = document.languages
                    else:
                        document_languages = annotator.languages(text, annotator.predict(text))
                    technical = [
                        (item["span"]["start"], item["span"]["end"])
                        for item in locations
                        if item["span"] is not None
                        and case.request.metadata.mapping[item["marker"]].type
                        in config.evaluation.language_processing.technical_entities
                    ]
                    for location in locations:
                        if location["span"] is not None:
                            span = location["span"]
                            kind = case.request.metadata.mapping[location["marker"]].type
                            location.update(
                                annotator.entity(text, span["start"], span["end"], kind, technical)
                            )
                except (RuntimeError, ValueError) as exception:
                    language_error = type(exception).__name__

            issues = []
            if text is not None:
                issues = restoration_diagnostics(
                    case, text, locations, config.evaluation.language_processing.technical_entities
                )
            conflict = score is not None and score > 0 and bool(issues)
            mode_statistics.append(
                {
                    "id": case.id,
                    "restoration": locations,
                    "diagnostics": issues,
                    "judge_conflict": conflict,
                }
            )
            annotations.append(
                {
                    "id": case.id,
                    "languages": document_languages,
                    "error": language_error,
                    "status": "service_error" if error is not None else "processed",
                }
            )
            if index % 100 == 0:
                print(f"Restoration {mode}: {index}/{len(items)}", flush=True)
        write_jsonl(directory / "entity.statistics.jsonl", mode_statistics)
        write_jsonl(directory / "language.annotations.jsonl", annotations)
