from typing import Literal

from pydantic import Field, model_validator

from schemas.documents import AnonymizedDocument, B2Fallback, StrictModel


class Span(StrictModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.start >= self.end:
            raise ValueError("A span must have positive length.")
        return self


class Entity(Span):
    type: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    languages: list[str] = Field(default_factory=list)
    context_languages: list[str] = Field(default_factory=list)


class EvaluationDocument(StrictModel):
    id: str = Field(min_length=1)
    dataset: str = Field(min_length=1)
    text: str
    languages: list[str] = Field(default_factory=list)
    language_source: Literal["dataset", "detector"] = "detector"
    entities: list[Entity]
    ignore_regions: list[Span] = Field(default_factory=list)

    @model_validator(mode="after")
    def valid_positions(self):
        for span in [*self.entities, *self.ignore_regions]:
            if span.end > len(self.text):
                raise ValueError("Annotation extends beyond the source text.")
        for entity in self.entities:
            if not self.text[entity.start : entity.end].strip():
                raise ValueError("An entity must contain non-whitespace characters.")
        self.entities = sorted(
            {(e.start, e.end, e.type): e for e in self.entities}.values(),
            key=lambda e: (e.start, e.end, e.type),
        )
        for entity in self.entities:
            if any(
                entity.start < span.end and span.start < entity.end for span in self.ignore_regions
            ):
                raise ValueError("Target entities overlap ignored regions; review the annotation.")
        return self


class RestorationCase(StrictModel):
    id: str = Field(min_length=1)
    request: AnonymizedDocument


class HTTPResult(StrictModel):
    id: str
    http_status: int | None
    response_body: str | None
    error: str | None
    b2_error: B2Fallback | None = None


class JudgeResult(StrictModel):
    id: str
    response: str | None
    error: str | None
