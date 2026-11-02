import json

import pytest
import yaml
from pydantic import ValidationError

from config import ModelSettings, load_config
from evaluation.judge import parse_score


def test_config_paths_are_relative_to_its_location(evaluation_config, tmp_path, monkeypatch):
    raw = evaluation_config.model_dump(mode="json")
    raw["datasets"]["nemotron"]["path"] = "local/source.json"
    raw["models"]["judge"]["name"] = "${TEST_MODEL}"
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    monkeypatch.setenv("TEST_MODEL", "shared-model")
    monkeypatch.setenv("LITELLM_BASE_URL", "http://gateway.test/v1")
    monkeypatch.chdir(tmp_path.parent)
    config = load_config(path)
    assert config.datasets["nemotron"].path == tmp_path / "local/source.json"
    assert config.models.judge.name == "shared-model"
    assert str(config.models.judge.base_url) == "http://gateway.test/v1"


def test_model_defaults_to_shared_gateway_and_key(monkeypatch):
    monkeypatch.setenv("LITELLM_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setenv("LITELLM_API_KEY", "test-key")
    assert ModelSettings(name="judge").connection() == ("http://gateway.test/v1", "test-key")


def test_seed_is_rejected_as_an_unused_setting(evaluation_config):
    from config import EvaluationConfig

    raw = evaluation_config.model_dump(mode="json")
    raw["seed"] = 42
    with pytest.raises(ValidationError):
        EvaluationConfig.model_validate(raw)


@pytest.mark.parametrize("value", ["3.0", '{"score": 3}', "Score: 3", "```3```", "", "4"])
def test_judge_does_not_repair_invalid_scores(value):
    with pytest.raises(ValueError):
        parse_score(value)


def test_judge_allows_only_outer_whitespace():
    assert parse_score("\n 3 \t") == 3


def test_snapshots_do_not_include_api_keys(evaluation_config):
    assert "api_key_env" in evaluation_config.models.judge.model_dump()
    assert "api_key" not in json.dumps(evaluation_config.model_dump(mode="json")).replace(
        "api_key_env", ""
    )
