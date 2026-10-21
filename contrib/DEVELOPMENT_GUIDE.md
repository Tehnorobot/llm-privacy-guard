# Development and Testing Guide

## Implementation Conventions

- Follow the component responsibilities in [Architecture](../docs/ARCHITECTURE.md).
- Keep document schemas, prompts, model transport, and processing rules in their
  respective modules.
- Keep prompts, examples, tests, and documentation in English.
- Keep text values intact; do not strip documents or substitute reasoning output.
- Keep request data out of logs and public error diagnostics.

Changes to validation must preserve the public error format documented in
[API](../docs/API.md). Add behavioral tests for changes to request handling,
generated document checks, and gateway error handling.

## Check and Format

```bash
uv run --frozen --extra dev python -m pytest -q
uv run --frozen --extra dev ruff check .
uv run --frozen --extra dev ruff format --check .
```

Apply formatting when needed:

```bash
uv run --frozen --extra dev ruff format .
```

Tests use the actual SDK with a simulated gateway transport. Extend behavioral
regressions there rather than requiring a live model for ordinary development.
CI (continuous integration: automated checks triggered by repository changes)
is not configured. Run these checks locally and include their results in the PR.
Documentation-only changes require checking links and consistency with the code.

See [Correctness and limitations](../docs/QUALITY.md) for coverage limits and
[Documentation guide](DOCUMENTATION_GUIDE.md) for required doc updates.
