"""Two-stage evaluation CLI: prepare fixed inputs, then run a complete evaluation."""

import argparse
import asyncio
import re
from datetime import datetime, timezone
from pathlib import Path

from config import PROJECT_ROOT, load_config
from diagnostics import configure_logging, error_details, log_event
from evaluation.client import EvaluationClient
from evaluation.datasets.base import source_files
from evaluation.language import LanguageAnnotator, MixLIDBackend
from evaluation.preparation import dataset_processor, load_prepared, prepare
from evaluation.runner import run
from models.llms.litellm_model import LiteLLM


async def execute(args):
    if args.command == "prepare" and args.run_id is not None:
        raise ValueError("--run-id applies only to run.")
    config = load_config(args.config)
    datasets = args.dataset
    if datasets is None:
        datasets = list(config.datasets)
    if len(set(datasets)) != len(datasets) or set(datasets) - config.datasets.keys():
        raise ValueError("Select unique dataset names from config.yaml.")
    run_id = args.run_id
    if run_id is None:
        name = re.sub(r"[^A-Za-z0-9]+", "-", config.system.name).strip("-")
        if not name:
            name = "evaluation"
        run_id = name + "-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError(
            "Run ID must contain only letters, numbers, periods, underscores, or hyphens."
        )
    if args.command == "prepare":
        directory = config.evaluation.prepared_data_dir
        for name in datasets:
            source_files(config.datasets[name].path)
            dataset_processor(config.datasets[name].processor)
        fixtures = config.evaluation.prepared_cases
        if "prepared" in config.evaluation.restoration_modes and (
            fixtures is not None and not fixtures.is_file()
        ):
            raise ValueError(f"Prepared restoration file does not exist: {fixtures}.")
    else:
        directory = config.evaluation.artifacts_dir / run_id
        load_prepared(config.evaluation.prepared_data_dir)
    backend = MixLIDBackend(config.models.language_detector)
    annotator = LanguageAnnotator(
        backend, config.evaluation.language_processing, directory / "language.annotations.jsonl"
    )
    client = EvaluationClient(config.evaluation.request_timeout_seconds)
    judge = None
    try:
        if args.command == "prepare":
            await prepare(config, datasets, client, annotator)
            print(f"Prepared data: {directory}")
        else:
            settings = config.models.judge
            if config.evaluation.restoration_modes and settings is not None:
                address, key = settings.connection()
                judge = LiteLLM(
                    model_name=settings.name,
                    base_url=address,
                    api_key=key,
                    temperature=settings.temperature,
                    timeout=config.evaluation.request_timeout_seconds,
                )
            report = await run(config, datasets, run_id, client, judge, annotator)
            print(f"Evaluation {report['status']}: {directory / 'report.md'}")
            if report["status"] != "completed":
                return 1
    finally:
        await client.close()
        if judge is not None:
            await judge.close()
    return 0


def main():
    configure_logging("evaluation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "run"))
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--dataset", nargs="+", help="Dataset names from the configuration.")
    parser.add_argument("--run-id", help="Reuse this ID to resume an interrupted evaluation.")
    args = parser.parse_args()
    try:
        return asyncio.run(execute(args))
    except (ValueError, FileNotFoundError, ImportError) as error:
        log_event("evaluation", "evaluation_failed", **error_details(error))
        parser.exit(2, f"Evaluation failed: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Evaluation interrupted. Saved requests can be resumed.\n")


if __name__ == "__main__":
    raise SystemExit(main())
