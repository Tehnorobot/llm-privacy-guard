from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from openai import APIConnectionError, APIError, APITimeoutError

from models.llms.litellm_model import InvalidLLMResponse, LiteLLM
from schemas.documents import AnonymizedDocument, TextDocument
from services.privacy_guard import PrivacyGuard


def error_response(status: int, code: str, message: str):
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_app(llm: LiteLLM | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if llm is None:
            model = LiteLLM()
        else:
            model = llm
        app.state.privacy_guard = PrivacyGuard(model)
        try:
            yield
        finally:
            await model.close()

    app = FastAPI(title="LLM Privacy Guard", version="0.1.0", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exception):
        return error_response(
            422, "INVALID_REQUEST", "Expected one JSON object in the documented format."
        )

    @app.exception_handler(InvalidLLMResponse)
    async def invalid_result(request, exception):
        return error_response(
            502, "INVALID_LLM_RESPONSE", "The LLM returned an incomplete or invalid result."
        )

    @app.exception_handler(APIError)
    async def upstream_error(request, exception):
        if isinstance(exception, APITimeoutError):
            return error_response(504, "LLM_TIMEOUT", "The LLM request timed out.")
        if isinstance(exception, APIConnectionError):
            return error_response(503, "LLM_UNAVAILABLE", "Could not connect to LiteLLM.")
        return error_response(502, "LLM_REQUEST_FAILED", "LiteLLM could not complete the request.")

    @app.post("/v1/anonymize", response_model=AnonymizedDocument)
    async def anonymize(document: TextDocument, request: Request):
        return await request.app.state.privacy_guard.anonymize(document)

    @app.post("/v1/deanonymize", response_model=TextDocument)
    async def deanonymize(document: AnonymizedDocument, request: Request):
        return await request.app.state.privacy_guard.deanonymize(document)

    return app
