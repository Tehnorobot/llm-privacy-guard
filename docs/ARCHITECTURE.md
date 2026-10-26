# Architecture

## Components

| Component | Implementation | Responsibility |
|---|---|---|
| Application entry | [main.py](../main.py) | Expose the ASGI application |
| HTTP boundary | [api/app.py](../api/app.py) | Validate incoming models, dispatch operations, translate errors |
| Document operations | [services/privacy_guard.py](../services/privacy_guard.py) | Validate detections, replace source spans, restore mapped markers |
| Inference client | [models/llms/litellm_model.py](../models/llms/litellm_model.py) | Send asynchronous generation requests and validate completion structure |
| Runtime settings | [models/config.py](../models/config.py) | Read the gateway address, key, and model name |
| Instructions | [prompts](../prompts) | Define anonymization and restoration behavior |
| Shared contracts | [schemas/documents.py](../schemas/documents.py) | Define document, marker, and metadata formats |

## Request Path

```text
HTTP request
  -> TextDocument or AnonymizedDocument validation
  -> PrivacyGuard.anonymize(): detect values through LiteLLM, then replace locally
     or PrivacyGuard.deanonymize(): restore known markers locally
  -> JSON response
```

The HTTP layer does not replace document fragments. The service layer does not
know about HTTP requests, response status codes, or network-client construction.
The inference client receives an instruction string and a document dictionary;
it does not depend on the document schemas or choose protection categories.

## Lifecycle and Shared State

`create_app()` defines the application lifecycle. Startup creates one `LiteLLM`
instance and one `PrivacyGuard` using it. The guard is kept in application state;
shutdown closes the SDK client.

The model client is shared across requests, but input text and metadata are
local to each call. A generation contains two messages: one system instruction
and one user payload. The service does not append earlier documents or keep a
conversation history. Application state does not retain a document mapping.

Configuration is read once at module import. Missing required settings are
reported when the inference client is created. Importing the application does
not itself create a network connection. See [Model configuration](CONFIGURATION.md).

## Validation Boundaries

1. Strict document schemas reject invalid client input before generation.
2. The inference client validates the gateway's completion envelope and rejects
   unfinished or content-less results.
3. The guard validates generated detections against its internal output schema.
4. The guard validates source membership and conflicting types before replacement.
5. HTTP handlers map known failures to fixed public error responses.

There is no automatic retry, alternate-model selection, output repair, or
multi-call orchestration. Anonymization makes one generation request; restoration
makes none.
Detailed algorithms are described in [Processing workflows](WORKFLOWS.md).
