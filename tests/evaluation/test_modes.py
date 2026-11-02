import asyncio

import pytest
from pydantic import ValidationError

from config import EvaluationConfig
from evaluation.preparation import load_prepared, prepare
from evaluation.runner import run
from evaluation.scoring import score_run
from tests.evaluation.conftest import StubJudge


@pytest.mark.parametrize("modes", [[], ["unknown"], ["prepared", "prepared"]])
def test_invalid_mode_lists_are_rejected(evaluation_config, modes):
    raw = evaluation_config.model_dump(mode="json")
    raw["evaluation"]["restoration_modes"] = modes
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate(raw)


def test_prepared_only_requires_a_case_file(evaluation_config):
    raw = evaluation_config.model_dump(mode="json")
    raw["evaluation"].update(restoration_modes=["prepared"], prepared_cases=None)
    with pytest.raises(ValidationError, match="requires prepared_cases"):
        EvaluationConfig.model_validate(raw)


def test_service_requires_a_transformer(evaluation_config):
    raw = evaluation_config.model_dump(mode="json")
    raw.pop("transformer")
    with pytest.raises(ValidationError, match="requires transformer.url"):
        EvaluationConfig.model_validate(raw)


def test_prepared_only_preparation_has_no_http_and_run_uses_no_transformer(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    raw = evaluation_config.model_dump(mode="json")
    raw["evaluation"]["restoration_modes"] = ["prepared"]
    raw.pop("transformer")
    config = EvaluationConfig.model_validate(raw)
    client, calls = simulated_services
    directory = config.evaluation.prepared_data_dir
    run_directory = config.evaluation.artifacts_dir / "prepared-only"

    async def scenario():
        manifest = await prepare(config, ["nemotron"], client, make_annotator(directory))
        assert calls == []
        assert "transformation_module" not in manifest["inputs"]
        assert "transformer_url" not in manifest["inputs"]
        assert not (directory / "transformation.responses.jsonl").exists()
        assert not (directory / "restoration.service.jsonl").exists()
        _, _, cases = load_prepared(directory)
        assert set(cases) == {"prepared"}
        report = await run(
            config,
            ["nemotron"],
            "prepared-only",
            client,
            StubJudge(),
            make_annotator(run_directory),
        )
        assert report["status"] == "completed"
        assert set(report["results"][0]["restoration"]) == {"prepared"}
        assert report["results"][0]["restoration"]["prepared"]["restoration_judge_mean"] == 3
        assert not any(host == "transformer.test" for host, _, _ in calls)
        assert score_run(run_directory) == report
        assert "Service judge" not in (run_directory / "report.md").read_text()
        await client.close()

    asyncio.run(scenario())


def test_service_only_ignores_unused_prepared_path(
    evaluation_config,
    make_annotator,
    simulated_services,
    tmp_path,
):
    raw = evaluation_config.model_dump(mode="json")
    raw["evaluation"].update(
        restoration_modes=["service"], prepared_cases=str(tmp_path / "not-present.jsonl")
    )
    config = EvaluationConfig.model_validate(raw)
    client, _ = simulated_services
    directory = config.evaluation.prepared_data_dir

    async def scenario():
        manifest = await prepare(config, ["nemotron"], client, make_annotator(directory))
        assert manifest["inputs"]["prepared_cases_sha256"] is None
        assert manifest["prepared_configured"] is False
        assert not (directory / "restoration.prepared.jsonl").exists()
        run_directory = config.evaluation.artifacts_dir / "service-only"
        report = await run(
            config, ["nemotron"], "service-only", client, StubJudge(), make_annotator(run_directory)
        )
        assert set(report["results"][0]["restoration"]) == {"service"}
        assert report["results"][0]["restoration"]["service"]["restoration_judge_mean"] == 3
        assert "Prepared judge" not in (run_directory / "report.md").read_text()
        assert score_run(run_directory) == report
        await client.close()

    asyncio.run(scenario())
