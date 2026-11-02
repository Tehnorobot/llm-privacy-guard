# Implementation Reading Map

Start with [docs/index.md](docs/index.md). Read the baseline, domain model,
architecture, processing workflows, and API pages before changing their behavior.
For model integration, also read configuration and correctness boundaries.

The baseline processes one document per request. An LLM generates both
anonymization and restoration; metadata stays with the caller. Unknown markers
remain ordinary text. Preserve these contracts and update the relevant project
knowledge when behavior changes.

Development setup, Git workflow, checks, and documentation conventions are in
[contrib](contrib/CONTRIBUTING.md), the
[development guide](contrib/DEVELOPMENT_GUIDE.md), and the
[documentation guide](contrib/DOCUMENTATION_GUIDE.md).

Before changing evaluation, dataset adapters, language detection, judging, or the
transformation service, read [docs/EVALUATION.md](docs/EVALUATION.md) and the
[evaluation guide](contrib/EVALUATION_GUIDE.md). Keep metrics independent of target
internals and preserve fixed prepared inputs across compared implementations.
