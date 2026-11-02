# Documentation Guide

## Document Boundaries

- `docs/` describes the system: purpose, domain concepts, algorithms, data flow,
  contracts, runtime settings, and correctness boundaries.
- `README.md` introduces the project and points to its knowledge base.
- `contrib/` contains setup, commands, editor instructions, Git workflow,
  contribution conventions, and verification procedures.
- `AGENTS.md` is a short reading map for agents working with the implementation.

Use English and repository-relative source links. Describe implemented behavior
and distinguish model instructions from conditions actually checked by code.
Keep execution logs and dated verification reports with change/review records.
Document supported workflows and configuration independently of individual
development sessions. Use reproducible setup instructions and examples that
start from their stated prerequisites.

## What to Update

| Change | Documentation |
|---|---|
| Purpose or supported scope | `docs/BASELINE.md` |
| Public formats, validation, or error responses | `docs/API.md` |
| Domain concepts, marker or mapping semantics | `docs/DOMAINS.md` |
| Components or lifecycle | `docs/ARCHITECTURE.md` |
| Processing steps | `docs/WORKFLOWS.md` |
| Model protocol or runtime settings | `docs/CONFIGURATION.md` |
| Enforced checks or known limitations | `docs/QUALITY.md` |
| Setup, Git, commands, or editor workflow | Relevant document in `contrib/` |

Update links when moving or renaming a document. Keep examples consistent with
the schemas and keep descriptions usable without external local files.
