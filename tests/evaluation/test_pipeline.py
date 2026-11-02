import asyncio
import json

import httpx
import pytest

from evaluation.client import EvaluationClient
from evaluation.preparation import prepare
from evaluation.runner import run
from evaluation.scoring import score_run
from evaluation.storage import journal
from tests.evaluation.conftest import StubJudge


def test_complete_pipeline_both_modes_and_resume(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    client, calls = simulated_services
    judge = StubJudge()
    root = evaluation_config.evaluation.artifacts_dir / "baseline-test"

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        report = await run(
            evaluation_config, ["nemotron"], "baseline-test", client, judge, make_annotator(root)
        )
        before = len(calls), len(judge.calls)
        repeated = await run(
            evaluation_config, ["nemotron"], "baseline-test", client, judge, make_annotator(root)
        )
        assert repeated == report
        assert (len(calls), len(judge.calls)) == before
        await client.close()
        return report

    report = asyncio.run(scenario())
    assert report["status"] == "completed"
    total = report["results"][0]
    assert total["anonymization"]["f1_char"] == 1
    assert total["anonymization"]["complete_mention_recall"] == 1
    assert total["restoration"]["prepared"]["restoration_judge_mean"] == 3
    assert total["restoration"]["service"]["restoration_judge_mean"] == 3
    assert total["restoration"]["service"]["controls"]["attempted"] == 1
    stats = journal(root / "restoration/prepared/entity.statistics.jsonl")
    assert stats["nemotron:one"]["restoration"][0]["span"] == {"start": 8, "end": 24}
    assert stats["nemotron:one"]["restoration"][0]["languages"] == ["zxx"]
    # Recalculation uses saved data and requires neither HTTP clients nor model instances.
    assert score_run(root) == report


def test_judge_error_makes_mean_null_without_becoming_target_failure(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    client, _ = simulated_services
    root = evaluation_config.evaluation.artifacts_dir / "judge-error"

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        report = await run(
            evaluation_config,
            ["nemotron"],
            "judge-error",
            client,
            StubJudge("3.0"),
            make_annotator(root),
        )
        await client.close()
        return report

    report = asyncio.run(scenario())
    mode = report["results"][0]["restoration"]["prepared"]
    assert report["status"] == "incomplete"
    assert mode["restoration_judge_mean"] is None
    assert mode["judge_errors"] == 1
    assert mode["processing_errors"] == 0


def test_target_failures_stay_in_denominators_and_skip_judge(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    preparation_client, _ = simulated_services
    client = EvaluationClient(
        10, transport=httpx.MockTransport(lambda request: httpx.Response(503, text="unavailable"))
    )
    judge = StubJudge()
    root = evaluation_config.evaluation.artifacts_dir / "target-error"

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            preparation_client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        report = await run(
            evaluation_config, ["nemotron"], "target-error", client, judge, make_annotator(root)
        )
        await client.close()
        await preparation_client.close()
        return report

    report = asyncio.run(scenario())
    total = report["results"][0]
    assert total["anonymization"]["fn_char"] == 16
    assert total["anonymization"]["processing_error_rate"] == 1
    assert total["restoration"]["prepared"]["restoration_judge_mean"] == 0
    assert total["restoration"]["prepared"]["processing_error_rate"] == 1
    assert not judge.calls


def test_prepared_files_cannot_change_after_preparation(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    client, _ = simulated_services

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        path = evaluation_config.evaluation.prepared_data_dir / "anonymization.jsonl"
        path.write_text("{}\n", encoding="utf-8")
        root = evaluation_config.evaluation.artifacts_dir / "tampered"
        with pytest.raises(ValueError, match="changed artifact"):
            await run(
                evaluation_config,
                ["nemotron"],
                "tampered",
                client,
                StubJudge(),
                make_annotator(root),
            )
        await client.close()

    asyncio.run(scenario())


def test_completed_preparation_is_reusable_with_an_updated_evaluator(
    evaluation_config,
    make_annotator,
    simulated_services,
    monkeypatch,
):
    client, calls = simulated_services
    root = evaluation_config.evaluation.artifacts_dir / "updated-evaluator"

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        manifest_path = evaluation_config.evaluation.prepared_data_dir / "manifest.json"
        original_manifest = manifest_path.read_bytes()
        transformation_calls = sum(call[0] == "transformer.test" for call in calls)
        monkeypatch.setattr("evaluation.runner.evaluator_hash", lambda: "updated-evaluator")
        monkeypatch.setattr("evaluation.scoring.evaluator_hash", lambda: "updated-evaluator")
        report = await run(
            evaluation_config,
            ["nemotron"],
            "updated-evaluator",
            client,
            StubJudge(),
            make_annotator(root),
        )
        assert report["status"] == "completed"
        assert manifest_path.read_bytes() == original_manifest
        assert sum(call[0] == "transformer.test" for call in calls) == transformation_calls
        assert json.loads((root / "run.json").read_text())["inputs"]["evaluator_sha256"] == (
            "updated-evaluator"
        )
        await client.close()

    asyncio.run(scenario())


def test_existing_run_rejects_evaluator_changes_without_repeating_requests(
    evaluation_config,
    make_annotator,
    simulated_services,
    monkeypatch,
):
    client, calls = simulated_services
    judge = StubJudge()
    root = evaluation_config.evaluation.artifacts_dir / "fixed-evaluator"

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        await run(
            evaluation_config,
            ["nemotron"],
            "fixed-evaluator",
            client,
            judge,
            make_annotator(root),
        )
        before = len(calls), len(judge.calls)
        monkeypatch.setattr("evaluation.runner.evaluator_hash", lambda: "updated-evaluator")
        monkeypatch.setattr("evaluation.scoring.evaluator_hash", lambda: "updated-evaluator")
        with pytest.raises(ValueError, match="Run inputs changed"):
            await run(
                evaluation_config,
                ["nemotron"],
                "fixed-evaluator",
                client,
                judge,
                make_annotator(root),
            )
        with pytest.raises(ValueError, match="evaluator recorded for this run"):
            score_run(root)
        assert (len(calls), len(judge.calls)) == before
        await client.close()

    asyncio.run(scenario())


def test_interrupted_run_resumes_without_repeating_target_requests(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    client, calls = simulated_services
    root = evaluation_config.evaluation.artifacts_dir / "resume"

    class InterruptedJudge(StubJudge):
        async def generate(self, prompt, payload):
            raise RuntimeError("Simulated process interruption")

    async def scenario():
        await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        with pytest.raises(RuntimeError, match="interruption"):
            await run(
                evaluation_config,
                ["nemotron"],
                "resume",
                client,
                InterruptedJudge(),
                make_annotator(root),
            )
        assert json.loads((root / "run.json").read_text())["status"] == "interrupted"
        before = len([call for call in calls if call[1] == "/custom/hide"])
        report = await run(
            evaluation_config, ["nemotron"], "resume", client, StubJudge(), make_annotator(root)
        )
        assert report["status"] == "completed"
        assert len([call for call in calls if call[1] == "/custom/hide"]) == before
        await client.close()

    asyncio.run(scenario())


def test_transformer_failure_does_not_become_a_restorer_zero(
    evaluation_config,
    make_annotator,
):
    client = EvaluationClient(
        10,
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"text": "Lost the marker."})
        ),
    )

    async def scenario():
        with pytest.raises(ValueError, match="Transformation failed"):
            await prepare(
                evaluation_config,
                ["nemotron"],
                client,
                make_annotator(evaluation_config.evaluation.prepared_data_dir),
            )
        await client.close()

    asyncio.run(scenario())
    manifest = json.loads(
        (evaluation_config.evaluation.prepared_data_dir / "manifest.json").read_text()
    )
    assert manifest["transformation_errors"][0]["id"] == "nemotron:one"


def test_preparation_persists_overlap_resolutions_in_manifest(
    evaluation_config,
    make_annotator,
    simulated_services,
):
    source = evaluation_config.datasets["nemotron"].path
    rows = json.loads(source.read_text(encoding="utf-8"))
    rows.append(
        {
            "uid": "address",
            "text": "Home: 12 Pine St, York.",
            "spans": [
                {"start": 6, "end": 22, "label": "street_address"},
                {"start": 18, "end": 22, "label": "city"},
            ],
        }
    )
    source.write_text(json.dumps(rows), encoding="utf-8")
    client, _ = simulated_services

    async def scenario():
        manifest = await prepare(
            evaluation_config,
            ["nemotron"],
            client,
            make_annotator(evaluation_config.evaluation.prepared_data_dir),
        )
        await client.close()
        return manifest

    manifest = asyncio.run(scenario())
    assert len(manifest["corrections"]) == 1
    assert manifest["corrections"][0]["id"] == "nemotron:address"
    assert manifest["corrections"][0]["remaining_regions"] == []
    assert manifest["excluded"] == []
