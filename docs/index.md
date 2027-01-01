# Project Knowledge Base

These pages describe the anonymization service, its independent evaluation
pipeline, and the masked-text transformation service.

## Reading Order

1. [Service overview](BASELINE.md): the problem, supported operations, and scope.
2. [Domain model](DOMAINS.md): documents, protected values, markers, and mappings.
3. [Architecture](ARCHITECTURE.md): components, dependencies, and lifecycle.
4. [Processing workflows](WORKFLOWS.md): how each operation transforms a document.
5. [API](API.md): exact input, output, and error formats.
6. [Model configuration](CONFIGURATION.md): the gateway protocol and model settings.
7. [Correctness and limitations](QUALITY.md): enforced checks and model-dependent behavior.
8. [Evaluation protocol](EVALUATION.md): dataset formats, restoration modes, language
   identification, metric formulas, and saved comparison artifacts.
9. [Diagnostic logs](DIAGNOSTICS.md): request correlation, timing, upstream errors,
   and log content boundaries.
10. [Hybrid test evaluation](HYBRID_EVALUATION.md) covers the checkpoints, fixed inputs,
    and NER fallback.

The descriptions refer to the implementation through relative source links.
They distinguish runtime validation from behavior requested in model prompts.
