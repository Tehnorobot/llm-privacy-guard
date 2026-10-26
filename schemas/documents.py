from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

MARKER_PATTERN = r"<[A-Z][A-Z0-9_]*_[0-9]+>"
Marker = Annotated[str, StringConstraints(pattern=f"^{MARKER_PATTERN}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MappingEntry(StrictModel):
    original: str = Field(min_length=1)
    type: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")


class Metadata(StrictModel):
    schema_version: int = Field(ge=1, le=1)
    mapping: dict[Marker, MappingEntry]


class TextDocument(StrictModel):
    text: str


class AnonymizedDocument(TextDocument):
    metadata: Metadata


class DetectedValue(StrictModel):
    original: str = Field(min_length=1)
    type: Literal[
        "PERSON",
        "PHONE",
        "EMAIL",
        "ADDRESS",
        "DATE_OF_BIRTH",
        "PERSONAL_ID",
        "BANK_ACCOUNT",
        "CREDIT_CARD",
        "IP_ADDRESS",
        "TOKEN",
    ]


class DetectionResult(StrictModel):
    values: list[DetectedValue]
