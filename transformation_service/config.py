from pathlib import Path

from pydantic import Field

from config import ModelSettings, Settings, read_yaml

CONFIG_PATH = Path(__file__).resolve().with_name("config.yaml")


class ServerSettings(Settings):
    host: str = "127.0.0.1"
    port: int = Field(default=9000, ge=1, le=65535)


class TransformationConfig(Settings):
    server: ServerSettings
    model: ModelSettings


def load_config(path: Path = CONFIG_PATH) -> TransformationConfig:
    return TransformationConfig.model_validate(read_yaml(path))
