# LLM Privacy Guard

## Purpose

LLM Privacy Guard is a baseline service for reversible text anonymization.
A configured LLM detects protected values, replaces them with document-local
markers, and returns restoration metadata. A second operation restores known
values from that metadata, allowing grammatical adjustment to the sentence.

Each request contains one complete text document. Both operations use the same
model through LiteLLM, with separate English system instructions. The caller
retains metadata; the service does not keep document history or a mapping store.

## Project Knowledge

Start with the [knowledge base](docs/index.md).

- [Baseline](docs/BASELINE.md): purpose, operation semantics, and scope.
- [Domain model](docs/DOMAINS.md): protected values, mentions, markers, and metadata.
- [Architecture](docs/ARCHITECTURE.md): components, boundaries, and lifecycle.
- [Processing workflows](docs/WORKFLOWS.md): anonymization and restoration steps.
- [API](docs/API.md): exact JSON contracts and error responses.
- [Model configuration](docs/CONFIGURATION.md): gateway settings and generation protocol.
- [Correctness](docs/QUALITY.md): enforced checks and model-dependent limitations.

## Implementation Map

| Location | Responsibility |
|---|---|
| `main.py` | Application entry point |
| `api/` | HTTP boundary and application lifecycle |
| `services/` | Document processing and consistency checks |
| `models/` | Inference client and connection settings |
| `prompts/` | English operation instructions |
| `schemas/` | Shared text and metadata contracts |
| `tests/` | API and gateway regression coverage |

## Development Resources

- [Onboarding](contrib/ONBOARDING.md): installation and development environment.
- [Development guide](contrib/DEVELOPMENT_GUIDE.md): checks and implementation conventions.
- [Contributing](contrib/CONTRIBUTING.md): branch and review workflow.
- [Documentation guide](contrib/DOCUMENTATION_GUIDE.md): maintaining project knowledge.
- [Agent reading map](AGENTS.md): relevant project documentation for code changes.
