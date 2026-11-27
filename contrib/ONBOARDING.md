# Onboarding

## Local Environment

Install Python 3.11+ and uv, then run from the repository root:

```bash
uv sync --frozen --extra dev
cp .env.example .env
```

Fill in the three LiteLLM connection settings in `.env`. Keep your real key out
of version control. See [Configuration](../docs/CONFIGURATION.md) for their meaning.

```bash
uv run --frozen python main.py
```

Open `http://127.0.0.1:8000/docs` and try the English examples in
[API](../docs/API.md). A working LiteLLM gateway is required to generate results.

## Dev Container

Prerequisites: Docker, VS Code, and its Dev Containers extension.

1. Open this repository in VS Code.
2. Run **Dev Containers: Reopen in Container**.
3. Wait for the image build and `uv sync --frozen --extra dev` to finish.
4. Create `.env` from `.env.example` if it does not already exist, then set your key,
   gateway address, and model name.
5. Run `uv run --frozen python main.py` in the container terminal.
6. Open the forwarded port `8000` and its `/docs` page.

The image provides Python 3.11 and uv 0.13.1. The editor runs as `vscode` and uses
the container-local virtual environment configured in
[devcontainer.json](../.devcontainer/devcontainer.json).
`UV_PROJECT_ENVIRONMENT` keeps this environment separate from a host-created
`.venv`. The Dev Container builds the development
image; it does not build or start a LiteLLM gateway and does not start the API
automatically. Rebuild the container after changing its Dockerfile.

Inside the container, `localhost` refers to that container. If LiteLLM runs on
your host or another machine, use an address reachable from the container.

Reference: [VS Code Dev Containers](https://code.visualstudio.com/docs/devcontainers/create-dev-container).

## First Verification

```bash
uv run --frozen --extra dev python -m pytest -q
uv run --frozen --extra dev ruff check .
uv run --frozen --extra dev ruff format --check .
```

These checks use simulated gateway responses and require no real credentials.

## Optional Local BERT NER Weights

Hybrid anonymization automatically enables local `PERSON` NER (`Gherman/bert-base-NER-Russian`,
`min_score=0.95`) when the `evaluation` extra (`torch`, `transformers`) is installed and
model weights exist in `models/weights/bert-base-ner-russian`. Without them, the service
logs `ner_disabled` and runs with LLM plus regex rules.

To install the optional dependencies and download the weights locally:

```bash
uv sync --frozen --extra evaluation --extra dev
uv run --frozen --extra evaluation python -c 'from huggingface_hub import snapshot_download; snapshot_download("Gherman/bert-base-NER-Russian", local_dir="models/weights/bert-base-ner-russian")'
```
