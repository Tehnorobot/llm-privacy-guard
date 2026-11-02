from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from openai import APIConnectionError, APIError, APITimeoutError

from api.app import error_response
from diagnostics import configure_logging, error_details, install_request_logging, log_event
from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from schemas.documents import TextDocument
from transformation_service.config import load_config
from transformation_service.service import TransformationService


def create_app(model=None, settings=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        configure_logging("transformation_service")
        configured = settings
        if model is None:
            if configured is None:
                configured = load_config()
            address, key = configured.model.connection()
            active_model = LiteLLM(
                model_name=configured.model.name,
                base_url=address,
                api_key=key,
                temperature=configured.model.temperature,
                timeout=600,
            )
        else:
            active_model = model
        app.state.transformer = TransformationService(active_model)
        try:
            yield
        finally:
            await active_model.close()

    app = FastAPI(title="Anonymized Text Transformation", lifespan=lifespan)
    install_request_logging(app, "transformation_service")

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exception):
        return error_response(422, "INVALID_REQUEST", "Expected one JSON object with text.")

    @app.exception_handler(InvalidLLMResponse)
    async def invalid_result(request, exception):
        reason = str(exception)
        if reason not in {
            "Invalid transformed document.",
            "Transformation changed placeholders.",
            "Incomplete completion.",
            "Missing completion text.",
        }:
            reason = "Invalid model response."
        log_event(
            "transformation_service",
            "invalid_llm_response",
            reason=reason,
            **error_details(exception),
        )
        return error_response(502, "INVALID_LLM_RESPONSE", "Invalid transformed document.")

    @app.exception_handler(APIError)
    async def upstream_error(request, exception):
        log_event("transformation_service", "upstream_error", **error_details(exception))
        if isinstance(exception, APITimeoutError):
            return error_response(504, "LLM_TIMEOUT", "The LLM request timed out.")
        if isinstance(exception, APIConnectionError):
            return error_response(503, "LLM_UNAVAILABLE", "Could not connect to LiteLLM.")
        return error_response(502, "LLM_REQUEST_FAILED", "LiteLLM could not complete the request.")

    @app.post("/transform", response_model=TextDocument)
    async def transform(document: TextDocument, request: Request):
        return await request.app.state.transformer.transform(document)

    return app


def main():
    settings = load_config()
    uvicorn.run(create_app(settings=settings), host=settings.server.host, port=settings.server.port)


if __name__ == "__main__":
    main()
