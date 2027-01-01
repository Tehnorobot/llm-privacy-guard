import pytest

from models import config
from models.rubert import RUBERT_CHECKPOINTS


@pytest.fixture
def ner_checkpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "HYBRID_NER_ROOT", str(tmp_path))
    monkeypatch.setattr(config, "HYBRID_NER_DEVICE", "cpu")
    monkeypatch.setattr(config, "HYBRID_LLM_TIMEOUT_SECONDS", None)
    for path, _, _ in RUBERT_CHECKPOINTS.values():
        checkpoint = tmp_path / path
        checkpoint.mkdir(parents=True)
        for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
            (checkpoint / name).touch()
    return tmp_path
