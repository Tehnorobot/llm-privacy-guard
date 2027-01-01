# LLM Privacy Guard

**English** · [Русский](README.ru.md)

## Purpose

LLM Privacy Guard is a service for reversible text anonymization.
`POST /v1/anonymize` combines three RuBERT detectors with a B2 language-model
detector, then replaces the selected spans with document-local markers.
`POST /v1/deanonymize` restores known values from the supplied metadata, allowing
grammatical adjustment to the sentence.

Each request contains one text document. A failed B2 request leaves the RuBERT
ensemble's mask available for anonymization. Keep restoration metadata with the
caller and pass the masked `text` to subsequent processing.

An independent evaluator compares implementations on fixed dataset inputs. A
separate transformation service changes masked text before restoration is scored.

## RuBERT Checkpoints

Download all three archives from the [shared model weights folder](https://drive.google.com/drive/folders/1IlkReYNxh2sfUepisBMSoE9plSHlIuE6?usp=sharing).
Extract them into one directory such as `models/weights/hybrid`, preserving the
`runs/` paths in the archives.

| Archive | Checkpoint path under the extraction directory |
|---|---|
| `redmadrobot-rubert-epoch-13.zip` | `runs/redmadrobot/rubert-v2-16epochs/checkpoints/epoch-13` |
| `russian_pii_66k-rubert-epoch-02.zip` | `runs/russian_pii_66k/rubert-v1/checkpoints/epoch-02` |
| `hard_data-rubert-epoch-04.zip` | `runs/hard_data/rubert-v1/checkpoints/epoch-04` |

Use each checkpoint with its included tokenizer. The
[selected model registry](https://github.com/Tehnorobot/llm-privacy-guard/blob/research/ner-bert/results/selected_models.json)
lists file checksums and the validation setup.

## Run the Service

Install Python 3.11+ and uv, then run from the repository root.

```bash
uv sync --frozen
cp -n .env.example .env
```

Set `LITELLM_BASE_URL`, `LITELLM_API_KEY`, `LITELLM_MODEL` and `HYBRID_NER_ROOT` in
`.env`. Point `HYBRID_NER_ROOT` at the directory containing `runs/`. RuBERT uses
the CPU by default. Use `HYBRID_NER_DEVICE=cuda` for a CUDA installation.

```bash
uv run --frozen python main.py
```

The API documentation is available at `http://127.0.0.1:8000/docs`. The
[API reference](docs/API.md) shows complete requests and responses.

## Project Knowledge

Start with the [knowledge base](docs/index.md).

- [Service overview](docs/BASELINE.md): purpose, operation semantics, and scope.
- [Domain model](docs/DOMAINS.md): protected values, mentions, markers, and metadata.
- [Architecture](docs/ARCHITECTURE.md): components, boundaries, and lifecycle.
- [Processing workflows](docs/WORKFLOWS.md): anonymization and restoration steps.
- [API](docs/API.md): exact JSON contracts and error responses.
- [Model configuration](docs/CONFIGURATION.md): gateway settings and generation protocol.
- [Correctness](docs/QUALITY.md): enforced checks and model-dependent limitations.
- [Evaluation](docs/EVALUATION.md): datasets, fixed inputs, metrics, language statistics, and judging.
- [Hybrid test evaluation](docs/HYBRID_EVALUATION.md): run the hybrid on the three frozen test sets.
- [Diagnostics](docs/DIAGNOSTICS.md): structured logs and request correlation.

## Implementation Map

| Location | Responsibility |
|---|---|
| `main.py` | Application entry point |
| `api/` | HTTP boundary and application lifecycle |
| `services/` | Document processing and consistency checks |
| `models/` | RuBERT inference, LiteLLM client, and runtime settings |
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
