import json
import re

import httpx
import pytest

from config import EvaluationConfig
from evaluation.alignment import gold_case
from evaluation.client import EvaluationClient
from evaluation.language import LanguageAnnotator
from evaluation.schemas import Entity, EvaluationDocument
from evaluation.storage import write_jsonl


class StubLanguageModel:
    fingerprint = "test-language-weights"

    def __init__(self):
        self.calls = []

    def predict(self, text):
        self.calls.append(text)
        return [
            {"start": match.start(), "end": match.end(), "label": "eng_Latn", "score": 0.99}
            for match in re.finditer(r"[A-Za-z]+", text)
        ]


class StubJudge:
    def __init__(self, answer="3"):
        self.answer = answer
        self.calls = []

    async def generate(self, prompt, payload):
        assert set(payload) == {"source_text", "anonymized_text", "restored_text", "metadata"}
        self.calls.append(payload)
        return self.answer


@pytest.fixture
def evaluation_config(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            [
                {
                    "uid": "one",
                    "text": "Email john@example.com.",
                    "spans": [
                        {"start": 6, "end": 22, "label": "email", "text": "john@example.com"}
                    ],
                },
                {"uid": "two", "text": "No private data.", "spans": []},
            ]
        ),
        encoding="utf-8",
    )
    fixture = tmp_path / "prepared.jsonl"
    write_jsonl(
        fixture,
        [
            {
                "id": "nemotron:one",
                "request": {
                    "text": "Contact <EMAIL_1>.",
                    "metadata": {
                        "mapping": {"<EMAIL_1>": {"original": "john@example.com", "type": "EMAIL"}}
                    },
                },
            }
        ],
    )
    return EvaluationConfig.model_validate(
        {
            "models": {
                "judge": {"name": "test-judge"},
                "language_detector": {"name": "test-language", "path": str(tmp_path / "weights")},
            },
            "system": {
                "name": "test-system",
                "base_url": "http://target.test",
                "endpoints": {"anonymize": "/custom/hide", "deanonymize": "/custom/restore"},
            },
            "transformer": {"url": "http://transformer.test/transform"},
            "datasets": {"nemotron": {"processor": "nemotron", "path": str(source)}},
            "evaluation": {
                "prepared_data_dir": str(tmp_path / "prepared"),
                "prepared_cases": str(fixture),
                "artifacts_dir": str(tmp_path / "runs"),
            },
        }
    )


@pytest.fixture
def language_backend():
    return StubLanguageModel()


@pytest.fixture
def make_annotator(evaluation_config, language_backend):
    def create(directory):
        return LanguageAnnotator(
            language_backend,
            evaluation_config.evaluation.language_processing,
            directory / "language.annotations.jsonl",
        )

    return create


@pytest.fixture
def simulated_services():
    calls = []

    def handle(request):
        payload = json.loads(request.content)
        calls.append((request.url.host, request.url.path, payload))
        if request.url.host == "transformer.test":
            assert set(payload) == {"text"}
            assert "john@example.com" not in payload["text"]
            return httpx.Response(
                200, json={"text": payload["text"].replace("Email", "Please email")}
            )
        if request.url.path == "/custom/hide":
            text = payload["text"]
            entities = []
            if "john@example.com" in text:
                entities = [Entity(start=6, end=22, type="EMAIL")]
            document = EvaluationDocument(
                id="unused", dataset="nemotron", text=text, entities=entities
            )
            return httpx.Response(200, json=gold_case(document).request.model_dump())
        if request.url.path == "/custom/restore":
            text = payload["text"]
            for key, entry in payload["metadata"]["mapping"].items():
                text = text.replace(key, entry["original"])
            return httpx.Response(200, json={"text": text})
        raise AssertionError(f"Unexpected URL: {request.url}")

    return EvaluationClient(30, transport=httpx.MockTransport(handle)), calls
