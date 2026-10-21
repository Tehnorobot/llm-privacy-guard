# Fundamental Rules for Working with the Repository

Before starting, familiarize yourself with:

- [Onboarding Process](ONBOARDING.md) - environment setup, service startup, and tests.
- [Development and Testing Guide](DEVELOPMENT_GUIDE.md) - coding and testing standards.

## Quick Start

1. Set up the local environment according to `ONBOARDING.md`.
2. Follow the coding and testing standards in `DEVELOPMENT_GUIDE.md`.
3. Submit all changes via a Pull Request (PR) according to this document.

## General Contribution Principles

- All changes must be submitted through a PR.
- Direct pushes to `main` are prohibited.
- Each PR must be atomic, logically consistent, and free of unrelated changes.
- Do not commit keys, `.env`, virtual environments, or generated private data.

A PR must include:

- a description of the task and the resulting behavior;
- references to relevant issues or tasks;
- a list of key modifications;
- testing instructions and results;
- configuration or migration steps when applicable.

Before submitting a PR:

- run the test suite;
- perform static analysis with Ruff;
- verify formatting with Ruff;
- update documentation affected by the change;
- ensure there are no unrelated modifications.

Code review:

- Reviewer comments must be addressed or justified.
- Review must be completed and all required checks must pass before merging.
- CI is not configured. Run checks locally and include their results in the PR.
- Distinguish simulated gateway tests from measurements on a real model.

See [Development guide](DEVELOPMENT_GUIDE.md#check-and-format) for verification commands.

## Branch Management

### Primary Branch

**`main`** is the primary branch and the single integration target. It contains
reviewed changes and is updated only through PRs from task branches.

### Task Branching

- **`feat/*`** - functional enhancements.
- **`fix/*`** - defect corrections.

Both categories are created from an up-to-date `main` branch. Once the work is
complete, reviewed, and checked, merge it back into `main` through a PR.

### Branching Rules

| Branch | Purpose | Created from | Merge target |
|---|---|---|---|
| `main` | Primary branch containing reviewed changes | - | Receives task branches through PRs |
| `feat/*` | Implementation of new functionality | `main` | `main` |
| `fix/*` | Bug fixes | `main` | `main` |
