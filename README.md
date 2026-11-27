# LLM Privacy Guard

## Purpose

LLM Privacy Guard is a service for reversible text anonymization.
A configured LLM detects protected values, replaces them with document-local
markers, and returns restoration metadata; hybrid post-detection (strict regex
rules and local `PERSON` NER) hides missed values without altering LLM masks.
A second operation restores known values from that metadata, allowing
grammatical adjustment to the sentence.

Each request contains one complete text document. Both operations use the same
model through LiteLLM, with separate English system instructions. The caller
retains metadata; the service does not keep document history or a mapping store.

An independent evaluator compares implementations on fixed dataset inputs. A
separate transformation service changes masked text before restoration is scored.

## Project Knowledge

Start with the [knowledge base](docs/index.md).

- [Baseline](docs/BASELINE.md): purpose, operation semantics, and scope.
- [Domain model](docs/DOMAINS.md): protected values, mentions, markers, and metadata.
- [Architecture](docs/ARCHITECTURE.md): components, boundaries, and lifecycle.
- [Processing workflows](docs/WORKFLOWS.md): anonymization and restoration steps.
- [API](docs/API.md): exact JSON contracts and error responses.
- [Model configuration](docs/CONFIGURATION.md): gateway settings and generation protocol.
- [Correctness](docs/QUALITY.md): enforced checks and model-dependent limitations.
- [Evaluation](docs/EVALUATION.md): datasets, fixed inputs, metrics, language statistics, and judging.
- [Diagnostics](docs/DIAGNOSTICS.md): structured logs and request correlation.

## Implementation Map

| Location | Responsibility |
|---|---|
| `main.py` | Application entry point |
| `api/` | HTTP boundary and application lifecycle |
| `services/` | Document processing, hybrid detectors, local NER, and consistency checks |
| `models/` | Inference client and connection settings |
| `prompts/` | English operation instructions |
| `schemas/` | Shared text and metadata contracts |
| `tests/` | API and gateway regression coverage |
| `evaluation/` | Dataset processors, HTTP evaluation, language annotations, and metrics |
| `evaluate.py` | Prepare fixed data and run a complete evaluation |
| `config.yaml` | Evaluation settings, dataset paths, and target endpoints |
| `transformation_service/` | Independently configured service for changing masked text |

## Development Resources

- [Onboarding](contrib/ONBOARDING.md): installation and development environment.
- [Development guide](contrib/DEVELOPMENT_GUIDE.md): checks and implementation conventions.
- [Contributing](contrib/CONTRIBUTING.md): branch and review workflow.
- [Documentation guide](contrib/DOCUMENTATION_GUIDE.md): maintaining project knowledge.
- [Evaluation guide](contrib/EVALUATION_GUIDE.md): configuration and the two-command workflow.
- [Evaluate with shared data](contrib/EVALUATION_GUIDE.md#share-fixed-evaluation-inputs): files to receive, folder layout, configuration changes, startup commands, and results.
- [Smoke evaluation](contrib/EVALUATION_GUIDE.md#evaluate-a-small-subset): run the pipeline on a small document set.
- [Evaluation results](contrib/EVALUATION_GUIDE.md#reading-evaluation-results): saved responses, reports, and field reference.
- [Agent reading map](AGENTS.md): relevant project documentation for code changes.
