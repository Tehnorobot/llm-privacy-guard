from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIError, APITimeoutError

from diagnostics import configure_logging, error_details, install_request_logging, log_event
from models import config
from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from models.rubert import RUBERT_CHECKPOINTS
from schemas.documents import B2_FALLBACK_HEADER, AnonymizedDocument, TextDocument
from services.hybrid_guard import HybridGuard
from services.privacy_guard import PrivacyGuard, RestorationError


def error_response(status: int, code: str, message: str):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(llm: LiteLLM | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        configure_logging("privacy_guard")
        if llm is None:
            model = LiteLLM(
                model_name=config.LITELLM_MODEL,
                base_url=config.LITELLM_BASE_URL,
                api_key=config.LITELLM_API_KEY,
            )
        else:
            model = llm
        app.state.privacy_guard = PrivacyGuard(model)
        try:
            app.state.hybrid_guard = None
            if config.HYBRID_NER_ROOT:
                app.state.hybrid_guard = HybridGuard(
                    app.state.privacy_guard,
                    Path(config.HYBRID_NER_ROOT),
                    config.HYBRID_NER_DEVICE,
                    float(config.HYBRID_LLM_TIMEOUT_SECONDS),
                )
            yield
        finally:
            await model.close()

    app = FastAPI(title="LLM Privacy Guard", version="0.1.0", lifespan=lifespan)
    install_request_logging(app, "privacy_guard")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exception):
        return error_response(
            422, "INVALID_REQUEST", "Expected one JSON object in the documented format."
        )

    @app.exception_handler(InvalidLLMResponse)
    async def invalid_result(request, exception):
        log_event("privacy_guard", "invalid_llm_response", **error_details(exception))
        if isinstance(exception, RestorationError):
            message = str(exception)
        else:
            message = "The LLM returned an incomplete or invalid result."
        return error_response(502, "INVALID_LLM_RESPONSE", message)

    @app.exception_handler(APIError)
    async def upstream_error(request, exception):
        log_event("privacy_guard", "upstream_error", **error_details(exception))
        if isinstance(exception, APITimeoutError):
            return error_response(504, "LLM_TIMEOUT", "The LLM request timed out.")
        if isinstance(exception, APIConnectionError):
            return error_response(503, "LLM_UNAVAILABLE", "Could not connect to LiteLLM.")
        return error_response(502, "LLM_REQUEST_FAILED", "LiteLLM could not complete the request.")

    @app.post("/v1/anonymize", response_model=AnonymizedDocument)
    async def anonymize(document: TextDocument, request: Request):
        return await request.app.state.privacy_guard.anonymize(document)

    @app.post("/v1/hybrid/{dataset}/anonymize", response_model=AnonymizedDocument)
    async def hybrid_anonymize(
        dataset: str, document: TextDocument, request: Request, response: Response
    ):
        if dataset not in RUBERT_CHECKPOINTS:
            return error_response(404, "UNKNOWN_DATASET", "No RuBERT checkpoint for this dataset.")
        guard = request.app.state.hybrid_guard
        if guard is None:
            return error_response(503, "NER_UNCONFIGURED", "Set HYBRID_NER_ROOT to enable NER.")
        result, fallback = await guard.anonymize(dataset, document)
        if fallback is not None:
            response.headers[B2_FALLBACK_HEADER] = fallback
        return result

    @app.post("/v1/deanonymize", response_model=TextDocument)
    async def deanonymize(document: AnonymizedDocument, request: Request):
        return await request.app.state.privacy_guard.deanonymize(document)

    return app
