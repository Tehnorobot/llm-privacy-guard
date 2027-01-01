# Architecture

## Components

| Component | Implementation | Responsibility |
|---|---|---|
| Application entry | [main.py](../main.py) | Expose the ASGI application |
| HTTP boundary | [api/app.py](../api/app.py) | Validate incoming models, dispatch operations, translate errors |
| Hybrid anonymization | [services/hybrid_guard.py](../services/hybrid_guard.py) | Run the RuBERT ensemble and B2 detector, select a mask, return NER on B2 failure |
| Span selection | [services/span_selection.py](../services/span_selection.py) | Combine model proposals using field evidence and compatible coverage |
| B2 and restoration | [services/privacy_guard.py](../services/privacy_guard.py) | Validate detected values, apply masks, restore markers |
| Local NER inference | [models/rubert.py](../models/rubert.py) | Load the three RuBERT checkpoints and infer spans over token windows |
| Shared inference client | [models/llms/litellm_model.py](../models/llms/litellm_model.py) | Send asynchronous generation requests for the service, judge, and transformer; validate completion structure |
| Runtime settings | [models/config.py](../models/config.py) | Read LiteLLM and local checkpoint settings |
| Instructions | [prompts](../prompts) | Define anonymization and restoration behavior |
| Shared contracts | [schemas/documents.py](../schemas/documents.py) | Define document, marker, and metadata formats |

## Request Path

```text
HTTP request
  /v1/anonymize -> TextDocument -> RuBERT ensemble + B2
                                -> span selection -> text + mapping
  /v1/deanonymize -> AnonymizedDocument -> marker restoration -> text
```

The HTTP layer does not replace document fragments. The service layer does not
know about HTTP requests, response status codes, or network-client construction.
The inference client receives an instruction string and a document dictionary;
it does not depend on the document schemas or choose protection categories.

## Lifecycle and Shared State

`create_app()` defines the application lifecycle. Startup creates one `LiteLLM`
client and its `PrivacyGuard`. With a configured checkpoint directory it also
creates a `HybridGuard` and checks the checkpoint files. The first anonymization
loads the three models, which are reused for later requests. RuBERT inference runs
in a worker thread and is serialized per process. The B2 request can progress
while the local models run. Shutdown closes the SDK client.

The model client is shared across requests, but input text and metadata are
local to each call. A generation contains two messages: one system instruction
and one user payload. The service does not append earlier documents or keep a
conversation history. Application state does not retain a document mapping.

Service environment settings are read once at module import and passed explicitly
to the inference client at startup. Missing required settings are reported when
the client is created. Importing the application does
not itself create a network connection. See [Model configuration](CONFIGURATION.md).

## Validation Boundaries

1. Strict document schemas reject invalid client input before generation.
2. The inference client validates the gateway's completion envelope and rejects
   unfinished or content-less results.
3. The guard validates the generated JSON against the operation's output schema.
4. The guard applies checks specific to anonymization or restoration.
5. HTTP handlers map known failures to fixed public error responses.

Anonymization makes one B2 generation request and falls back to the NER mask
on B2 failure. Contextual restoration makes one generation request. Exact
identifier restoration uses local substitutions.
Detailed algorithms are described in [Processing workflows](WORKFLOWS.md).

## Independent Evaluation and Transformation

[evaluation](../evaluation) calls any implementation using the configured
anonymization and restoration endpoint paths. It uses the public document schemas
but does not call the baseline's `PrivacyGuard` or reuse its generated restoration
as an anonymization reference. Dataset adapters, fixed gold mappings, language
annotations, judge calls, and offline metric calculation have separate modules.
All three components use the same `LiteLLM` transport client with independently
configured models. The evaluator still calls the target implementation through
HTTP rather than invoking its document-processing logic.

[transformation_service](../transformation_service) is an independent FastAPI
application with `POST /transform`. It paraphrases masked text through LiteLLM,
checks placeholder preservation, and returns one text document. Its model and
listen settings belong to its own YAML file. Neither original values nor mappings
are sent to this service by the evaluator.

The evaluator has two commands: prepare shared inputs, then run all assessments
for a target implementation. See [Evaluation protocol](EVALUATION.md) for component
responsibilities, persisted formats, and quality metrics. Runtime process commands
belong to the [evaluation guide](../contrib/EVALUATION_GUIDE.md).
