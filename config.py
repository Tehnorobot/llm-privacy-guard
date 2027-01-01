"""Validated evaluation settings; paths are relative to the configuration file."""

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSettings(Settings):
    name: str = Field(min_length=1)
    base_url: HttpUrl | None = None
    api_key_env: str = "LITELLM_API_KEY"
    temperature: float = Field(default=0.0, ge=0, le=2)

    def connection(self) -> tuple[str, str]:
        address = self.base_url
        if address is None:
            address = os.environ.get("LITELLM_BASE_URL")
        key = os.environ.get(self.api_key_env)
        if not address or not key:
            raise ValueError("Set the LiteLLM address and the configured API key variable.")
        return str(address), key


class LanguageModelSettings(Settings):
    name: str = "nlpai-lab/MixLID"
    path: Path
    max_length: int = Field(default=8192, ge=16)
    stride: int = Field(default=64, ge=0)

    @model_validator(mode="after")
    def valid_window(self):
        if self.stride >= self.max_length - 2:
            raise ValueError("Language stride must be smaller than the token window.")
        return self


class Models(Settings):
    judge: ModelSettings | None = None
    language_detector: LanguageModelSettings


class Endpoints(Settings):
    anonymize: str = "/v1/anonymize"
    deanonymize: str = "/v1/deanonymize"

    @model_validator(mode="after")
    def relative_paths(self):
        for value in (self.anonymize, self.deanonymize):
            if not value.startswith("/") or value.startswith("//") or "?" in value or "#" in value:
                raise ValueError("Operation endpoints must be absolute paths without queries.")
        return self


class SystemSettings(Settings):
    name: str = Field(min_length=1)
    base_url: HttpUrl
    endpoints: Endpoints = Field(default_factory=Endpoints)


class TransformerSettings(Settings):
    url: HttpUrl


class DatasetSettings(Settings):
    processor: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    path: Path
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class LanguageProcessing(Settings):
    min_token_score: float = Field(default=0.8, ge=0, le=1)
    min_language_letters: int = Field(default=3, ge=1)
    technical_entities: list[str] = Field(
        default_factory=lambda: [
            "PHONE",
            "EMAIL",
            "PERSONAL_ID",
            "BANK_ACCOUNT",
            "CREDIT_CARD",
            "IP_ADDRESS",
            "TOKEN",
        ]
    )


class EvaluationSettings(Settings):
    restoration_modes: list[Literal["prepared", "service"]] = Field(
        default_factory=lambda: ["prepared", "service"]
    )
    language_processing: LanguageProcessing = Field(default_factory=LanguageProcessing)
    request_timeout_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    prepared_data_dir: Path
    prepared_cases: Path | None = None
    artifacts_dir: Path

    @model_validator(mode="after")
    def valid_modes(self):
        if len(set(self.restoration_modes)) != len(self.restoration_modes):
            raise ValueError("Restoration modes must be unique.")
        if self.restoration_modes == ["prepared"] and self.prepared_cases is None:
            raise ValueError("Prepared-only evaluation requires prepared_cases.")
        return self


class EvaluationConfig(Settings):
    models: Models
    system: SystemSettings
    transformer: TransformerSettings | None = None
    datasets: dict[str, DatasetSettings]
    evaluation: EvaluationSettings

    @model_validator(mode="after")
    def required_restoration_settings(self):
        if self.evaluation.restoration_modes and self.models.judge is None:
            raise ValueError("Restoration evaluation requires models.judge.")
        if "service" in self.evaluation.restoration_modes and self.transformer is None:
            raise ValueError("Service restoration mode requires transformer.url.")
        return self


def read_yaml(path: Path) -> dict:
    """Resolve explicit ${VARIABLE} values; never expand arbitrary shell expressions."""

    def expand(value):
        if isinstance(value, dict):
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, str) and re.fullmatch(r"\$\{[A-Z][A-Z0-9_]*\}", value):
            name = value[2:-1]
            result = os.environ.get(name)
            if result is None or not result.strip():
                raise ValueError(f"Environment variable {name} is not set.")
            return result
        return value

    with path.open(encoding="utf-8") as source:
        result = yaml.safe_load(source)
    if not isinstance(result, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    return expand(result)


def resolve_path(root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


def load_config(path: Path) -> EvaluationConfig:
    path = path.resolve()
    settings = EvaluationConfig.model_validate(read_yaml(path))
    for dataset in settings.datasets.values():
        dataset.path = resolve_path(path.parent, dataset.path)
    model = settings.models.language_detector
    model.path = resolve_path(path.parent, model.path)
    evaluation = settings.evaluation
    evaluation.prepared_data_dir = resolve_path(path.parent, evaluation.prepared_data_dir)
    evaluation.artifacts_dir = resolve_path(path.parent, evaluation.artifacts_dir)
    if evaluation.prepared_cases is not None:
        evaluation.prepared_cases = resolve_path(path.parent, evaluation.prepared_cases)
    judge = settings.models.judge
    if judge is not None and judge.base_url is None:
        address = os.environ.get("LITELLM_BASE_URL")
        if address:
            judge.base_url = HttpUrl(address)
    return settings
